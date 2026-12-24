"""Fast offline checks of the regression contract. Never run model binaries."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import regression as reg
import status


class Regression(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.target = self.base/"target.json"
        self.target.write_text('{"sxm":{"transpose_architecture":"fifo"}}')
        self.repo = {name:dict(head=name,dirty=False,conflicts=0) for name in ("cmodel","software")}
        self.cases = [{"key":r["key"]} for r in reg.catalog()["core"]]
        self.folder = self.base/"20261213T000000000001Z"
        self.data = self.folder/"R05"/"data"
        self.data.mkdir(parents=True)
        self.trace = self.data/"runtime.pipeline.csv"
        self.trace.write_text(
            "resource,start,end,inner_count,inner_interval,outer_count,outer_interval,skip_first,detail\n"
            "C2C.HostInput,2,4,1,0,1,0,0,\n"
            "Session.Invocation,4,10,1,0,1,0,0,\n"
            "Session.Invocation,9,12,1,0,1,0,0,\n"
            "ICU.PageReadyWait,4,8,1,0,1,0,0,\n"
            "MXM.E0.Compute,6,10,1,0,1,0,0,\n"
            "VXM.C0,4,6,1,0,1,0,0,bypass chain_depth=1\n"
            "VXM.C0,8,10,1,0,1,0,0,add chain_depth=1\n"
            "C2C.HostOutput,12,13,1,0,1,0,0,\n")
        self.row = dict(id="R05", status="passed", checks=dict(numeric="passed",state="passed",
                        pipeline="passed",icu="passed"), attempted=True, issues=[], results=str(self.data),
                        target=str(self.target),target_hash=reg.runner.digest(self.target),
                        trace_sha256=reg.runner.digest(self.trace))
        self.snapshot = dict(mode="run", profile="LPU32", created=self.folder.name, repositories=deepcopy(self.repo),
                             plan_hash=reg.runner.digest(reg.PLAN), issues=[], core=[self.row], lower=[],
                             build=str(self.base))
        self.save()
        self.meta = dict(mxm_per_side=1,vxm_slots=1,mac_per_mxm_cycle=2,ready_exclusive=12,
                         logical_macs=6,readback_cycles=1,inputs_sha256="a"*64,source="test fixture")
        for mock in (patch.object(reg,"OUT",self.base),patch.object(reg,"versions",return_value=self.repo)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_l14_reuses_inputs_only_for_fifo_with_identical_other_fields(self):
        base=self.base/"mem.json"
        base.write_text('{}')
        self.assertTrue(reg.compatible_l14(base,self.target))
        self.assertFalse(reg.compatible_l14(self.target,base))
        base.write_text('{"sxm":{"ports":3}}')
        self.assertFalse(reg.compatible_l14(base,self.target))

    def test_mem_pass_stays_historical(self):
        self.target.write_text('{}')
        self.row["target_hash"]=reg.runner.digest(self.target)
        self.save()
        row=self.row_on_board()
        self.assertEqual(row["result"],"historical")
        self.assertEqual(row["readiness"],"stale")

    def save(self):
        (self.folder/"snapshot.json").write_text(json.dumps(self.snapshot),encoding="utf8")

    def row_on_board(self):
        return next(r for r in reg.dashboard(self.cases)["core"] if r["id"]=="R05")

    def test_complete_plan(self):
        _,cases=status.load()
        plan=reg.catalog(cases)
        self.assertIn("R07",{r["id"] for r in plan["core"]})
        self.assertIn("gap",plan["core"][-1])
        l14 = next(r for r in plan["core"] if r["id"] == "R06")
        self.assertIn("gap", l14)
        self.assertNotIn("script", l14)
        with self.assertRaisesRegex(reg.proof.MissingEvidence,"引用丢失"):
            reg.catalog([c for c in cases if c["key"]!="extra/qwen4/Q4-QK-32"])

    def test_config_scope_and_hardware_isolation(self):
        plan=reg.catalog()
        for spec in plan["matrix"]:
            expected={"LPU-MAX"} if spec["family"]=="H3" else set(reg.PROFILES)
            self.assertEqual(set(spec["keys"]),expected)
            self.assertEqual(len(set(spec["keys"].values())),len(expected))
        self.snapshot["profile"]="LPU-MAX"
        self.save()
        self.assertEqual(self.row_on_board()["result"],"unrun")
        self.snapshot["profile"]="LPU32"
        self.save()
        other = dict(self.snapshot, profile="LPU-MAX", build="other-build", core=[])
        path = self.base/"20261213T000000000002Z"
        path.mkdir()
        (path/"snapshot.json").write_text(json.dumps(other))
        self.assertEqual(self.row_on_board()["result"],"passed")

    def test_missing_duplicate_and_mismatched_target(self):
        _,cases=status.load()
        c=next(x for x in cases if x["key"]=="extra/qwen4/Q4-QK-32")
        c["data"]["target"]="LPU-MAX"
        with self.assertRaisesRegex(reg.proof.MissingEvidence,"硬件"):
            reg.catalog(cases)
        for wrong in ({"LPU32":"extra/qwen4/one"},dict.fromkeys(reg.PROFILES,"extra/qwen4/one")):
            plan=reg.read(reg.PLAN)
            plan["matrix"][0]["keys"]=wrong
            with patch.object(reg,"read",return_value=plan), self.assertRaises(reg.proof.MissingEvidence):
                reg.catalog()

    def test_separate_readiness_and_acceptance(self):
        self.assertEqual(self.row_on_board()["result"],"passed")
        self.assertEqual(reg.dashboard(self.cases)["core"][0]["result"],"unrun")
        self.assertEqual(reg.dashboard(self.cases)["core"][-1]["readiness"],"gap")
        self.repo["software"]["dirty"]=True
        self.assertEqual(self.row_on_board()["result"],"historical")
        self.repo["software"]["dirty"]=False
        self.target.write_text('{"profile":"changed"}')
        self.assertEqual(self.row_on_board()["readiness"],"stale")
        self.assertEqual(self.row_on_board()["result"],"historical")

    def test_preflight_does_not_turn_into_pass(self):
        self.snapshot["mode"]="check"
        self.row.update(status="ready",attempted=False)
        self.save()
        self.assertEqual(self.row_on_board()["readiness"],"ready")
        self.assertEqual(self.row_on_board()["result"],"unrun")

    def test_profile_results_stay_separate(self):
        self.row.update(status="failed")
        self.save()
        (self.folder/"R05/execution.log").write_text("only FIFO transpose supports packed SXM macros")
        other = self.base/"20261213T000000000002Z"
        (other/"R05").mkdir(parents=True)
        (other/"R05/execution.log").write_text("ftlpu-compile failed: native MXM requires NMX2 images")
        self.snapshot.update(created=other.name)
        self.row.update(target_hash="b"*64)
        (other/"snapshot.json").write_text(json.dumps(self.snapshot))
        row=self.row_on_board()
        self.assertEqual(row["result"],"failed")
        self.assertEqual(len(row["profiles"]),2)
        self.assertIn("NMX2",row["profiles"][0]["reason"])
        self.assertIn("FIFO",row["profiles"][1]["reason"])

    def test_ctest_registry_is_not_a_binary(self):
        runtime = self.base/"runtime"
        runtime.mkdir()
        exe = runtime/"runner.exe"
        (runtime/"CTestTestfile.cmake").write_text(
            f'add_test([=[sample]=] "{exe.as_posix()}" "--subtest")\n', encoding="utf8")
        spec = dict(id="L1", checks=["sample"])
        check = lambda: reg.check_small(self.base, spec, False, self.folder, [])
        self.assertEqual(check()["status"], "blocked")
        header = self.base/"generated/include/ftlpu/core/hardware_config.hpp"
        header.parent.mkdir(parents=True)
        header.touch()
        exe.touch()
        self.assertEqual(check()["status"], "ready")
        completed = reg.subprocess.CompletedProcess([],0,b"1/1 Test #1: sample .... Passed\n",b"")
        with patch.object(reg.subprocess,"run",return_value=completed) as fake:
            self.assertEqual(reg.check_small(self.base,spec,True,self.folder,["conflict"])["status"],"blocked")
            fake.assert_not_called()
            self.assertEqual(reg.check_small(self.base,spec,True,self.folder,[])["status"],"passed")
            completed.stdout=b"0 tests"
            self.assertEqual(reg.check_small(self.base,spec,True,self.folder,[])["status"],"failed")

    def test_special_rejects_partial_layer_and_moe_without_state(self):
        for ident, detail in [
            ("R04",dict(metrics=[dict(output="hidden",nrmse=.001)],includes_ffn=True,layer=3,
                        seq_len=32,synthetic_weights=False)),
            ("R05",dict(metrics=dict(moe_input=dict(cosine=1)),raw_macro=True,layer=0,sequence=32))]:
            (self.data/"summary.json").write_text(json.dumps(dict(status="passed",**detail)))
            with self.assertRaisesRegex(reg.proof.MissingEvidence,"KV"):
                reg.verify_special(ident,self.data)

    def test_special_does_not_trust_passed_or_self_reported_limits(self):
        icu = self.data / "runtime_icu_programs"
        icu.mkdir(exist_ok=True)
        (icu / "index.csv").write_text("active,file\n1,queue.csv\n")
        (icu / "queue.csv").write_text("opcode\nMEM_READ_MACRO\n")
        (self.data / "actual.runtime.ftlpu").write_bytes(b"validator fixture")
        frontend = self.data/"frontend"
        frontend.mkdir()
        for name in ("capture.pt2", "capture_signature.json", "model.kernel.mlir"):
            (frontend/name).write_bytes(b"validator fixture")
        for ident in ("R05", "DS-P-L0-MAX"):
            for issue in ("control", "moe_input", "kv_state", "host", "capture"):
                count = 17 if issue == "capture" else 18
                (frontend/"bindings.json").write_text(json.dumps(dict(boundary="forward", outputs=[{}]*count)))
                with self.subTest(case=ident, issue=issue):
                    metrics = {name: dict(relative_l2=0., cosine=1.)
                               for name in ("moe_input", "kv_state")}
                    if issue in metrics:
                        metrics[issue].update(relative_l2=10., cosine=-1.)
                    result = dict(status="passed", raw_macro=True, layer=0, sequence=32,
                                  metrics=metrics, limits=dict(relative_l2=20., cosine=-2.),
                                  runtime=dict(host_operations=int(issue=="host")))
                    (self.data/"summary.json").write_text(json.dumps(result))
                    if issue == "control":
                        self.assertEqual(reg.verify_special(ident, self.data)["status"], "passed")
                    else:
                        with self.assertRaisesRegex(reg.proof.MissingEvidence,
                                                    {"host":"host_operations", "capture":"18 captured"}.get(issue, issue)):
                            reg.verify_special(ident, self.data)

    def test_invalid_late_events_and_instructions(self):
        self.trace.write_text("resource,start,end\nMXM.0,1,8\nMXM.0,10,2\n")
        with self.assertRaisesRegex(reg.proof.MissingEvidence, "invalid runtime event"):
            reg.proof.trace(self.trace)
        index = self.data / "index.csv"
        index.write_text("active,file\n1,queue.csv\n")
        (self.data / "queue.csv").write_text('opcode\nMEM_READ_MACRO\n""\n')
        with self.assertRaisesRegex(reg.proof.MissingEvidence, "invalid ICU instruction"):
            reg.proof.icu(index)

    def test_binding_identity_includes_content_and_order(self):
        (self.data/"x").write_bytes(b"input")
        (self.data/"s").write_bytes(b"state")
        manifest = self.data/"inputs.txt"
        manifest.write_text("x\ns\n")
        expected = reg.proof.device_bindings(self.data, reg.runner.digest)
        manifest.write_text("s\nx\n")
        self.assertNotEqual(expected, reg.proof.device_bindings(self.data, reg.runner.digest))
        manifest.write_text("x\ns\n")
        (self.data/"s").write_bytes(b"stale")
        self.assertNotEqual(expected, reg.proof.device_bindings(self.data, reg.runner.digest))

    def test_icu_target_and_count(self):
        index = self.data / "index.csv"
        index.write_text("active,file,coarse_instructions\n1,queue.csv,1\n")
        program = self.data / "queue.csv"
        program.write_text("# target=fifo\nopcode\nMEM_READ_MACRO\n")
        self.assertEqual(reg.proof.icu(index, target="fifo"), 1)
        with self.assertRaisesRegex(reg.proof.MissingEvidence, "wrong ICU target"):
            reg.proof.icu(index, target="other")
        program.write_text("# target=fifo\nopcode\nMEM_READ_MACRO\nMEM_WRITE_MACRO\n")
        with self.assertRaisesRegex(reg.proof.MissingEvidence, "wrong instruction count"):
            reg.proof.icu(index, target="fifo")

    def test_conflict_blocks_execution(self):
        self.repo["software"]["conflicts"]=1
        self.assertTrue(reg.blockers(self.repo))
        self.assertFalse(reg.clean(self.repo))
        self.assertEqual(self.row_on_board()["result"],"historical")

    def test_real_window_math(self):
        p=reg.measured_run(self.folder,"R05",self.meta)
        self.assertEqual(p["total"]["cycles"],10)
        self.assertEqual(p["net"]["cycles"],6)
        self.assertEqual(p["net"]["idle_page_wait_cycles"],2)
        self.assertAlmostEqual(p["total"]["mxm"],.2)
        self.assertAlmostEqual(p["net"]["vxm"],1/3)
        self.assertAlmostEqual(p["net"]["mac"],.25)
        self.assertEqual(reg.compare(p,p)["cycles"],0)
        with self.assertRaisesRegex(reg.proof.MissingEvidence,"inputs_sha256"):
            reg.compare(p,dict(p,meta=dict(self.meta,inputs_sha256="b"*64)))

    def test_changed_trace_and_missing_metadata(self):
        with self.assertRaisesRegex(reg.proof.MissingEvidence,"logical_macs"):
            reg.measured_run(self.folder,"R05",dict(self.meta,logical_macs=0))
        self.trace.write_text("modified")
        with self.assertRaisesRegex(reg.proof.MissingEvidence,"发生变化"):
            reg.measured_run(self.folder,"R05",self.meta)

    def test_invalid_report(self):
        with self.assertRaises(reg.proof.MissingEvidence):
            reg.proof.validate_numbers({"finite":False,"cosine":.99})
        with self.assertRaises(reg.proof.MissingEvidence):
            reg.proof.validate_numbers([{"max_abs":float("nan")}])
        self.row.update(status="incomplete")
        self.save()
        with self.assertRaises(reg.proof.MissingEvidence):
            reg.measured_run(self.folder,"R05",self.meta)


if __name__ == "__main__":
    unittest.main()
