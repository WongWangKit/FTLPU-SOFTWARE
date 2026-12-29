"""Test the complete-call boundary shared by both row-program drivers."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import row_checkpoint as checkpoint


class Checkpoints(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.old, self.new = self.root/"old", self.root/"new"
        self.old.mkdir()
        self.new.mkdir()
        for name in ("model.kernel.mlir", "row_program.json", "device", "target"):
            (self.root/name).write_text(name)
        self.work = [dict(call=i, package_sha256="a"*64, physical_sha256=["b"*64],
                          request_sha256=hashlib.sha256(("a"*64 + "b"*64).encode()).hexdigest(),
                          identity="logical-program", output_bytes=2) for i in (3, 4)]

    def begin(self, out, previous=None, selection=None):
        return checkpoint.begin(out, previous, self.root, self.root/"target",
                                {"package": self.root/"device"}, [(3, len(self.work))], selection)

    def stage(self, out):
        stage = out/"launch-3"
        stage.mkdir()
        if len(self.work) > 1:
            (stage/"row_session.json").write_text("both tasks")
        return stage

    def seal(self):
        run = self.begin(self.old)
        stage = self.stage(self.old)
        for name in ("runtime.pipeline.csv", "package.log"):
            (stage/name).write_text(name)
        self.children = []
        for j, call in enumerate(self.work):
            request = self.old/"results"/str(call["call"])
            request.mkdir(parents=True)
            (request/"output0.bin").write_bytes(bytes([j, j]))
            self.children.append(request)
            if len(self.work) > 1:
                (request/"binding.json").write_text(str(j))
            part = stage/f"task{j}"
            pre = part/"actual.pre_execution"
            pre.mkdir(parents=True)
            (pre/"pre_execution_0.ftlpu").write_bytes(b"load")
            (part/"actual.runtime.ftlpu").write_bytes(b"execute")
        sign = checkpoint.signature(run, stage, self.children, self.work)
        checkpoint.finish(stage, self.old/"results", self.work, sign, {"cycles": 9}, None)
        return stage, sign

    def round_trip(self):
        prior, sign = self.seal()
        stage = self.stage(self.new)
        active = self.begin(self.new, self.old)
        for call in self.work:
            call["package"] = "fresh/location"
            call["inputs"] = "fresh/list"
        rebound = checkpoint.signature(active, stage, self.children, self.work)
        self.assertEqual(sign, rebound)
        found = checkpoint.restore(self.old, stage, self.work, rebound)
        self.assertEqual(found["summary"], {"cycles": 9})
        for j, src in enumerate(self.children):
            self.assertEqual((stage/f"output{j}.bin").read_bytes(), (src/"output0.bin").read_bytes())
        with self.assertRaisesRegex(ValueError, "timing"):
            checkpoint.finish(stage, self.old/"results", self.work, sign, {"cycles": 10}, found)
        self.assertFalse((stage/"row_checkpoint.json").exists())
        checkpoint.finish(stage, self.old/"results", self.work, sign, {"cycles": 9}, found)
        self.assertEqual((stage/"row_checkpoint.json").read_bytes(), (prior/"row_checkpoint.json").read_bytes())

    def test_resident_session(self):
        self.round_trip()

    def test_independent_stripe(self):
        self.work = self.work[:1]
        self.round_trip()

    def test_changed_selection_or_runner(self):
        self.seal()
        with self.assertRaisesRegex(ValueError, "run changed"):
            self.begin(self.new, self.old, "0")
        (self.root/"device").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "run changed"):
            self.begin(self.new, self.old)

    def test_interrupted_launch_and_changed_input(self):
        old, sign = self.seal()
        stage = self.stage(self.new)
        with self.assertRaisesRegex(ValueError, "changed row binding"):
            checkpoint.restore(self.old, stage, self.work, dict(sign, session="other"))
        (old/"row_checkpoint.json").rename(old/"row_checkpoint.partial")
        self.assertIsNone(checkpoint.restore(self.old, stage, self.work, sign))
        self.work[0]["physical_sha256"] = ["c"*64]
        with self.assertRaisesRegex(ValueError, "request digest"):
            checkpoint.signature(sign["run"], stage, self.children, self.work)

    def test_partial_result_and_edited_trace(self):
        old, sign = self.seal()
        for i, path in enumerate((old/"runtime.pipeline.csv", self.children[1]/"output0.bin",
                                  old/"task0/actual.runtime.ftlpu",
                                  old/"task0/actual.pre_execution/pre_execution_0.ftlpu")):
            target = self.new/str(i)
            target.mkdir()
            stage = self.stage(target)
            original = path.read_bytes()
            path.write_bytes(original + b"!")
            with self.assertRaisesRegex(ValueError, "execution changed"):
                checkpoint.restore(self.old, stage, self.work, sign)
            path.write_bytes(original)
            self.assertFalse((stage/"row_checkpoint.json").exists())


if __name__ == "__main__":
    unittest.main()
