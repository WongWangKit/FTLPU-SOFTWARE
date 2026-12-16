import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import local_checks


class LocalChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"out/model-regression"
        self.out.mkdir(parents=True)
        folder = self.root/"results"
        folder.mkdir()
        self.evidence = folder/"summary.json"
        self.evidence.write_bytes(b"{}")
        self.trace = folder/"runtime.pipeline.csv"
        self.trace.write_bytes(b"start,end\n0,1")
        (folder/"icu.csv").write_bytes(b"queue,pc\n0,0")
        self.row = dict(id="probe", profile="LPU32", state="ok", evidence="results/summary.json",
                        sha256=hashlib.sha256(b"{}").hexdigest(), trace="results/runtime.pipeline.csv",
                        icu="results/icu.csv", name="probe")
        self.plan = dict(core=[dict(id="probe",profile="LPU32",result="unrun",readiness="gap")])

    def attach(self, contract="plan"):
        (self.out/"local_checks.json").write_text(json.dumps(
            dict(schema=1,label="batch",plan_hash=contract,checks=[self.row])))
        local_checks.attach(self.plan,self.root,self.out,"plan",lambda p:p.as_uri())
        row = self.plan["core"][0]
        self.assertEqual((row["result"],row["readiness"]),("unrun","gap"))
        return row.get("local", [])

    def test_isolated_from_gate(self):
        self.assertEqual(self.attach()[0]["state"], "ok")
        self.assertIn("pipeline", self.attach()[0])
        self.trace.unlink()
        self.assertEqual(self.attach()[0]["state"],"pending")
        self.assertNotIn("pipeline", self.attach()[0])

    def test_reject_mismatches(self):
        self.assertEqual(self.attach("obsolete"), [])
        self.row.update(profile="LPU-MAX")
        self.assertEqual(self.attach(), [])
        self.row.update(profile="LPU32")
        self.evidence.write_bytes(b"changed")
        self.assertEqual(self.attach()[0]["state"],"pending")

    def test_restrict_paths(self):
        self.row.update(trace="results/../outside.csv",icu="https://invalid.example/a.csv")
        (self.root/"outside.csv").write_bytes(b"outside")
        self.assertNotIn("pipeline", self.attach()[0])
        self.assertNotIn("icu", self.attach()[0])
