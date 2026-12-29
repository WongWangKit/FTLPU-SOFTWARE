"""Replay resident H3 vector stages through the independent public IR tools."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import json

from connected_tensor_handoff_test import check_disk_replay
from h3_block_link import load, require, sha

VECTORS = ["msa", "res1", "mlp", "res2"]


def ops(path):
    return [ln.strip() for ln in path.read_text(encoding="utf8").splitlines() if "ftlpu.schedule." in ln]


def run(a):
    a.out.mkdir(parents=True)
    result = {"opt": sha(a.opt), "config": sha(a.config), "stages": {}, "rejected": {}}
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    for name in a.stages:
        root = a.programs / name
        device = root / "device"
        work = a.out / name
        work.mkdir()
        spec = root / "residency.json"
        shutil.copyfile((a.kernels or a.programs) / name / "bundle" / "bound.kernel.mlir", work / "kernel.mlir")
        plan = device / "plan.mlir"
        meta = check_disk_replay(a.opt, a.config, plan, work, env, None, None, resident_interface=spec)
        wanted = ops(device / "decoder_layer.schedule.mlir")
        require(wanted and ops(work / "replay.mlir") == wanted, f"{name} replay differs from production schedule")
        stream = (work / "stream.mlir").read_text(encoding="utf8")
        for ir in (stream, (device / "decoder_layer.schedule.mlir").read_text(encoding="utf8")):
            require("ftlpu.resident_interface" not in ir and "residency.json" not in ir, "peer dependency")
        result["stages"][name] = {k: v for k, v in meta.items() if k != "commands"}
        (work / "commands.json").write_text(json.dumps(meta["commands"], indent=2) + "\n")
        print(name, len(wanted), "schedule records", flush=True)

        def reject(label, diagnostic, change_spec=None, change_plan=None):
            base = name + "_" + label
            fname = work / (label + ".json")
            obj = load(spec)
            for item in obj.get("sources", []) + [obj.get(k) for k in ["destination", "preserve_across"]]:
                if item:
                    item["directory"] = str((spec.parent / item["directory"]).resolve())
            if change_spec:
                change_spec(obj)
            fname.write_text(json.dumps(obj), encoding="utf8")
            provided = plan
            if change_plan:
                text = plan.read_text(encoding="utf8")
                altered = change_plan(text)
                require(text != altered, "unchanged negative case")
                provided = work / (label + ".plan.mlir")
                provided.write_text(altered, encoding="utf8")
            output = work / (label + ".unexpected.mlir")
            cmd = [str(a.opt), "--target-config", str(a.config), "--sxm-architecture", "fifo",
                   "--mxm-execution", "ws", "--icu-compression", "raw-macro", "--pipeline", "ftlpu-plan-to-tensor",
                   "--kernel-input", "kernel.mlir", "--input", str(provided), "--resident-interface", str(fname),
                   "--output", str(output)]
            sub = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log = work / (label + ".log")
            log.write_bytes(sub.stdout)
            require(sub.returncode == 1 and diagnostic.encode() in sub.stdout and not output.exists(),
                    f"expected a clean {base} rejection, see {log}")
            result["rejected"][base] = dict(exit=sub.returncode, message=diagnostic, log=sha(log))

        reject("period", "invalid broadcast repetition", lambda j: j["broadcast"][0].update(repeat=3))
        reject("unknown", "unknown resident interface field", lambda j: j.update(single_slot=True))
        if "tail_start" in json.loads(spec.read_bytes())["broadcast"][0]:
            reject("partial_segment", "invalid terminal broadcast segment",
                   lambda j: j["broadcast"][0].update(tail_start=63))
            reject("missing_segment", "invalid terminal broadcast segment",
                   lambda j: j["broadcast"][0].update(tail_start=320))
            reject("different_modalities", "non-uniform affine broadcast",
                   lambda j: j["broadcast"][0].update(repeat=64))
        reject("unused", "unused resident broadcast argument",
               lambda j: j["broadcast"].append(dict(argument=9999, repeat=16)))
        if name == "msa":
            if "retain_input" in load(spec):
                reject("skip_no_destination", "missing skip input interval", lambda j: j.pop("destination"))
                reject("skip_broadcast", "incompatible skip input allocation",
                       lambda j: j["retain_input"].update(argument=j["broadcast"][0]["argument"]))
                reject("skip_malformed", "invalid retained column input", lambda j: j.update(retain_input=True))
            reject("destination", "resident destination does not cover the logical matrix",
                   lambda j: j["destination"].update(argument=9999))
            reject("bad_order", "invalid ordered FP32 column additions",
                   change_plan=lambda t: t.replace("ftlpu.plan.ordered_column_adds",
                                                   "ftlpu.plan.ordered_column_adds = false", 1))
            reject("non_unit", "invalid paired normalization strategy",
                   change_plan=lambda t: t.replace("ftlpu.plan.paired_norm_inputs",
                                                   "ftlpu.plan.paired_norm_inputs = false", 1))
        else:
            if name == "res1" and any("input_argument" in s for s in load(spec)["sources"]):
                reject("skip_argument", "incomplete skip input",
                       lambda j: next(s for s in j["sources"] if "input_argument" in s).update(input_argument=9999))
                reject("skip_duplicate", "invalid resident input reuse",
                       lambda j: j["sources"].append(next(s for s in j["sources"] if "input_argument" in s)))
            reject("ambiguous", "resident source cannot be broadcast",
                   lambda j: j["sources"][0].update(argument=j["broadcast"][0]["argument"]))
    (a.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("opt", "config", "programs", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--kernels", type=Path, help="optional unchanged input Kernel bundles")
    parser.add_argument("--stages", nargs="+", choices=VECTORS, default=VECTORS)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    run(args)
