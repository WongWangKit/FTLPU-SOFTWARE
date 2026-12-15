import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import lifecycle as lc


class Lifecycle(unittest.TestCase):
    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), *args], check=True, stdout=subprocess.DEVNULL)

    def put(self, name, value=b"data"):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(value)
        return p

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.git("init", "-q")
        self.book = self.put("model_status/workbook.json", b'{"sheets":[{"group":"g","import_ids":["x"]}]}')
        self.record = self.put("model_status/cases/g/x.json",
                               b'{"tracking":{},"meta":{},"data":{"link":"?csv=%2Fresults%2Ftrace-debug%2Fa.csv"}}')
        self.kept = self.put("tmp/tracked/CMakeFiles/example.obj")
        self.git("add", "tmp/tracked", "model_status")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "commit", "-qm", "local fixture")
        self.obj = self.put("tmp/old/build/CMakeFiles/a.dir/old.obj")
        self.ir = self.put("tmp/old/plan.mlir", b"0123456789abcdef" * 70000)
        self.bin = self.put("tmp/old/CMakeFiles/weights.bin")
        self.script = self.put("tmp/old/CMakeFiles/task.py")
        self.evidence = self.put("results/trace-debug/cache/CMakeFiles/a.obj")
        self.put("results/perf/comparison.json")
        self.put("results/cert/acceptance.json")
        self.put("tmp/debug-a/runtime_icu_programs/index.csv")
        self.put("tmp/fixture/golden.bf16.bin")
        self.put("tmp/debug-a/CMakeFiles/task.obj")
        self.put("tmp/debug-b/.lpu-keep")
        self.put("tmp/debug-b/CMakeFiles/task.obj")
        self.put("tmp/logs/readme.obj")
        self.put("tmp/models/model.bin")
        self.put("results/unknown/CMakeFiles/a.obj")
        self.put("tmp/active/.lpu-active")
        self.put("tmp/active/CMakeFiles/test.obj")
        self.age(40)

    def age(self, days):
        t = time.time()-lc.DAY*days
        for root in ["results", "tmp"]:
            for p in (self.root/root).rglob("*"):
                os.utime(p, (t,t))

    def plan(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return lc.save_plan(self.root, lc.scan(self.root))

    def test_classification(self):
        p = lc.scan(self.root)
        roles = {r["run"]: r["role"] for r in p["runs"]}
        self.assertEqual(roles["tmp/tracked"], "tracked")
        self.assertEqual(roles["results/trace-debug"], "referenced")
        self.assertEqual(roles["results/perf"], "baseline")
        self.assertEqual(roles["results/cert"], "acceptance")
        self.assertEqual(roles["results/unknown"], "review")
        self.assertEqual(roles["tmp/active"], "active")
        self.assertEqual(roles["tmp/debug-a"], "evidence")
        self.assertEqual(roles["tmp/fixture"], "evidence")
        self.assertEqual(roles["tmp/debug-b"], "keep")
        self.assertNotIn("tmp/models", roles)
        self.assertEqual([a["path"] for a in p["actions"] if a["action"] == "clean"],
                         ["tmp/old/build/CMakeFiles/a.dir/old.obj"])
        self.assertTrue(self.obj.exists())

    def test_clean_scope(self):
        lc.apply_plan(self.root, self.plan().name, "clean")
        self.assertFalse(self.obj.exists())
        for p in [self.ir,self.kept,self.bin,self.script,self.evidence,self.root/"tmp/logs/readme.obj"]:
            self.assertTrue(p.is_file())

    def test_recent_and_new_file(self):
        self.age(15)
        p = lc.scan(self.root)
        self.assertFalse(any(a["action"]=="clean" for a in p["actions"]))
        self.put("tmp/old/new.log")
        self.assertFalse(lc.scan(self.root)["actions"])

    def test_new_pin_blocks_apply(self):
        p = self.plan()
        self.put("tmp/old/.lpu-baseline")
        with self.assertRaises(ValueError):
            lc.apply_plan(self.root, p.name, "clean")
        self.assertTrue(self.obj.is_file())

    def test_status_changed(self):
        p = self.plan()
        self.record.write_text('{"tracking":{"icu":"tmp/old/icu"},"data":{},"meta":{}}')
        with self.assertRaises(ValueError):
            lc.apply_plan(self.root,p.name,"clean")
        self.record.unlink()
        with self.assertRaises(ValueError):
            lc.scan(self.root)

    def test_tamper_and_expiry(self):
        p = self.plan()
        data = json.loads(p.read_text(encoding="utf8"))
        for action in data["actions"]:
            if action["action"] == "clean":
                action["path"] = "tmp/old/../../model_status/workbook.json"
        p.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaises(ValueError):
            lc.apply_plan(self.root,p.name,"clean")
        data["created"] -= 2*lc.DAY
        p.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError,"过期"):
            lc.apply_plan(self.root,p.name,"clean")
        self.assertTrue(self.book.is_file())
        for path in ("../other", "results", "tmp/..", "tmp/foo/../../bad", "tmp/a\\b"):
            with self.assertRaises(ValueError):
                lc.run_name(path)

    def test_newly_tracked(self):
        p = self.plan()
        self.git("add", "tmp/old")
        with self.assertRaises(ValueError):
            lc.apply_plan(self.root, p.name, "clean")
        self.assertTrue(self.obj.is_file())

    def test_hardlink(self):
        os.link(self.obj, self.root/"second.obj")
        self.assertFalse(any(a["action"]=="clean" for a in lc.scan(self.root)["actions"]))

    @unittest.skipUnless(os.name == "nt", "requires Windows with NTFS")
    def test_lossless(self):
        before = lc.file_sha(self.ir)
        lc.apply_plan(self.root, self.plan().name, "compress")
        self.assertTrue(self.ir.stat().st_file_attributes & 2048)
        self.assertEqual(before, lc.file_sha(self.ir))
        self.assertTrue(self.obj.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
