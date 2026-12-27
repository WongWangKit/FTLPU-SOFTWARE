"""Offline checks for the architecture contract of the FX device runner."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load_runner():
    # No graph capture, PyTorch installation or device binary is needed here.
    script = Path(__file__).resolve().parents[1] / "run_fx_device.py"
    spec = importlib.util.spec_from_file_location("fx_device_targets", script)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(script.parent), *sys.path]), patch.dict(
        sys.modules, torch=SimpleNamespace(nn=SimpleNamespace(Module=object)),
        ftlpu_frontend=SimpleNamespace(export_model=None),
    ):
        spec.loader.exec_module(module)
    return module


fx = load_runner()


class FxDeviceTargets(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.target = self.root / "target.json"
        self.build = self.root / "build"
        self.out = self.root / "out"
        for name, result in (("executable", Path(__file__)), ("check_runtime_target", [])):
            mock = patch.object(fx.runner, name, return_value=result)
            self.addCleanup(mock.stop)
            setattr(self, name, mock.start())

    def configure(self, arch):
        self.target.write_text(json.dumps({"sxm": {"transpose_architecture": arch}}))

    def test_standalone_follows_target_and_checks_runtime(self):
        for arch in ("fifo", "mem-buffered"):
            with self.subTest(arch=arch):
                self.configure(arch)
                _, env, selected = fx._runtime(self.build, self.target, self.out / arch,
                                                ("stage", "export"), arch)
                self.assertEqual(selected, arch)
                self.assertEqual(env["FTLPU_FILE_RUNNER_SXM_ARCHITECTURE"], arch)
                self.assertEqual(env["FTLPU_FILE_RUNNER_MODEL_SESSION"], "1")
                self.assertEqual(self.check_runtime_target.call_args.args[0].target_config, self.target)
        self.assertEqual(self.check_runtime_target.call_count, 2)

    def test_default_probe_and_handoff_still_require_fifo(self):
        self.configure("mem-buffered")
        kwargs = dict(build=self.build, target=self.target, out=self.out)
        with self.assertRaisesRegex(fx.proof.MissingEvidence, "expected SXM fifo"):
            fx.run_device(None, (), **kwargs)
        with self.assertRaisesRegex(fx.proof.MissingEvidence, "expected SXM fifo"):
            fx.verify_state_handoff(self.root / "a", self.root / "b", **kwargs)
        self.executable.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_contradictory_unknown_or_stale_target_is_rejected(self):
        for arch, error in (("fifo", fx.proof.MissingEvidence), ("unknown", ValueError)):
            self.configure(arch)
            with self.assertRaises(error):
                fx._runtime(self.build, self.target, self.out, ("stage",), "mem-buffered")
        self.configure("mem-buffered")
        self.check_runtime_target.return_value = ["hardware header mismatch"]
        with self.assertRaisesRegex(fx.proof.MissingEvidence, "hardware header mismatch"):
            fx._runtime(self.build, self.target, self.out, ("stage",), "mem-buffered")
        self.assertFalse(self.out.exists())

    def test_handoff_rejects_a_mixed_architecture_before_replay(self):
        self.configure("mem-buffered")
        (self.root / "execution.json").write_text(json.dumps({"sxm_architecture": "fifo"}))
        with self.assertRaisesRegex(fx.proof.MissingEvidence, "state replay SXM mismatch"):
            fx.verify_state_handoff(self.root, self.root / "next", build=self.build,
                                    target=self.target, out=self.out, expected_sxm="mem-buffered")


if __name__ == "__main__":
    unittest.main()
