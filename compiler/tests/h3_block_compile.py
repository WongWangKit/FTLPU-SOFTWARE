"""Export six connected S320 device programs through the stock frontend.

All operands use torch.export and the common Kernel importer. A zero file
supplies only the type and geometry of each dynamic edge during compilation.
At launch an edge uses the producer's retained planar rows in resident mode.
The control run transfers the same data through the device DDR interface.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch
from frontend_h3_attention_test import fixture
from frontend_h3_ffn_test import load_ffn_module
from frontend_stage_replay_test import digest
from ftlpu_frontend import export_model
from h3_block_inputs import CONFIG, REVISION, SHAPE, SHARD, open_shard, require, verify_shard
from h3_block_link import STAGES

B = "tensor<320x5376xbf16>"


def rounded(op, x, y):
    return op(x.float(), y.float()).bfloat16()


class PreNorm(torch.nn.Module):
    def forward(self, residual, gain, one_plus_scale, shift):
        if gain.dtype == torch.bfloat16:
            gain = gain.float()
        norm = torch.nn.functional.rms_norm(residual.float(), (residual.shape[-1],), gain, 1e-5)
        product = rounded(torch.mul, norm.bfloat16(), one_plus_scale)
        return rounded(torch.add, product, shift)


class GatedResidual(torch.nn.Module):
    def forward(self, residual, update, gate):
        if update.dtype == torch.float32:
            update = update.bfloat16()
        return rounded(torch.add, residual, rounded(torch.mul, gate, update))


def vector_example(name, base, checkpoint_gain=False):
    def read(key, shape=SHAPE, dtype=torch.bfloat16):
        path = base / (key + (".bf16" if dtype == torch.bfloat16 else ".f32"))
        return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).reshape(shape)

    first = name in ("msa", "res1")
    branch = "msa" if first else "mlp"
    residual = read("hidden" if first else "dynamic")
    edges = {} if first else {0: "res1"}
    if name in ("msa", "mlp"):
        gain = read("norm1" if first else "norm2", (SHAPE[-1],), torch.float32)
        if checkpoint_gain:
            # Recover the checkpoint bytes and make the exact widening part
            # of the captured graph. Never round an arbitrary FP32 weight.
            narrow = gain.bfloat16()
            require(torch.equal(narrow.float().view(torch.int32), gain.view(torch.int32)),
                    "RMSNorm gain is not an exact BF16 expansion")
            key = "transformer_blocks.0." + ("norm1" if first else "norm2") + ".weight"
            expected = json.loads((base / "manifest.json").read_bytes())["checkpoint"][key]
            require(hashlib.sha256(narrow.view(torch.uint8).numpy().tobytes()).hexdigest() == expected,
                    "RMSNorm gain differs from checkpoint")
            gain = narrow
        return PreNorm(), (residual, gain, read("one_plus_scale_" + branch), read("shift_" + branch)), edges
    update = read("dynamic", dtype=torch.float32 if first else torch.bfloat16)
    edges[1] = "attention" if first else "ffn"
    return GatedResidual(), (residual, update, read("gate_" + branch)), edges


def resident_peers(root, name, retain_hidden=False, segment_conditions=False):
    # Coordinate only the graph edges and the period of the conditioning
    # tensors. The compiler reads physical placements from its own output.
    def peer(stage, arg):
        directory = os.path.relpath(root / stage / "device", root / name)
        spec = dict(directory=Path(directory).as_posix())
        if arg is not None:
            spec["argument"] = arg
        return spec

    spec = {
        "broadcast": [
            # Conditioner rows correspond to the text, audio and video spans.
            # The compiler verifies every row and builds the hardware domains.
            (dict(argument=i, repeat=32, tail_start=64) if segment_conditions
             else dict(argument=i, repeat=16 if name == "res2" else 32))
            for i in ([2, 3] if name in ("msa", "mlp") else [2])
        ]
    }
    if name == "msa":
        spec.update(destination=peer("attention", 3))
        if retain_hidden:
            spec["retain_input"] = dict(argument=0)
    elif name == "res1":
        spec.update(preserve_across=peer("ffn", None), sources=[peer("attention", 1)])
        if retain_hidden:
            spec["sources"].append(dict(peer("msa", 0), input_argument=0))
    elif name == "mlp":
        spec.update(sources=[peer("res1", 0)], destination=peer("ffn", 0))
    elif name == "res2":
        spec.update(sources=[peer("res1", 0), peer("ffn", 1)])
    else:
        raise ValueError(name)
    return spec


def compile_part(a, name):
    folder = a.out / name
    device = folder / "device"
    # A failed or stale export may never be reused as a successful stage.
    require(not folder.exists(), f"new output directory required for {name}: {folder}")
    device.mkdir(parents=True)
    base = a.fixture
    suffix = ".exe" if os.name == "nt" else ""
    compiler = a.build / "compiler" / ("ftlpu-compile" + suffix)
    opt = compiler.with_name("ftlpu_opt" + suffix)
    settings = dict(
        target_config=a.target, icu_compression="raw-macro", sxm_architecture="fifo", mxm_execution="ws"
    )
    bundle = folder / "bundle"
    kernel = bundle / "bound.kernel.mlir"
    origin = dict(
        repo="MiniMaxAI/MiniMax-H3",
        revision=REVISION,
        layer=0,
        rows=320,
        external="runtime resident edges" if a.resident else "runtime DDR edges",
        example="shape-only zero placeholders for dynamic edges",
    )
    projection = name in ("attention", "ffn")
    if not projection:
        model, example, edges = vector_example(name, base, a.checkpoint_gain)
        if a.checkpoint_gain and name in ("msa", "mlp"):
            origin["gain"] = "BF16 checkpoint expanded to FP32 before arithmetic"
    if projection:
        zero = torch.zeros(SHAPE, dtype=torch.bfloat16)
        if name == "attention":
            model, (pos, _) = fixture(a.weights, base, open_file=open_shard)
            example = (pos, zero)
        else:
            model, width = load_ffn_module(
                a.weights / SHARD,
                SHAPE[1],
                14336,
                crop=False,
                block=320,
                independent_gate=True,
                open_file=open_shard,
            )
            require(width == SHAPE[1], "wrong FFN input width")
            origin["ffn"] = dict(independent_gate=True, silu_algorithm="direct_sigmoid", block=320)
            example = (zero,)
    export_model(
        model,
        bundle,
        example_inputs=example,
        **({"attention_precision": "bf16_qkp"} if name == "attention" else {}),
        backend_pipeline="ftlpu-kernel-to-plan",
        backend_tool=opt,
        backend_options=settings,
        input_provenance=origin,
        verify_numerics=True,
        atol=0,
        rtol=0,
    )
    abi = json.loads((bundle / "bindings.json").read_bytes())
    operands = abi["operands"]
    users = [
        i
        for i, x in enumerate(operands)
        if x["kind"] == "USER_INPUT" and x["index"] == i and x["transform"] == "identity"
    ]
    require("distributed16" not in kernel.read_text(), name + " layout")
    if projection:
        match = [i for i in users if operands[i]["type"] == B]
        require(len(match) == 1, name + " ABI")
        edges = {match[0]: STAGES[STAGES.index(name) - 1]}
    else:
        require(users == list(range(len(example))) and len(operands) == len(example), name + " ABI")
        for i, tensor in enumerate(example):
            data = (bundle / f"runtime_arg{i}.bin").read_bytes()
            require(data == tensor.contiguous().view(torch.uint8).numpy().tobytes(), name + " bound input")
    refs = {i: dict(package=STAGES.index(earlier), output=0) for i, earlier in edges.items()}

    cmd = [
        str(compiler),
        "--input-stage",
        "kernel",
        "--input",
        str(kernel),
        "--target-config",
        str(a.target),
        "--icu-compression",
        "raw-macro",
        "--sxm-architecture",
        "fifo",
        "--mxm-execution",
        "ws",
        "--projection-paging",
        "bandwidth",
        "--require-resolved-handoffs",
    ]
    (folder / "edges.json").write_text(json.dumps(refs, indent=2) + "\n")
    print("Compiling", name, kernel, refs, flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    for what, flags in (
        ("plan", ["--emit-plan", "--output", "plan.mlir"]),
        (
            "package",
            [
                "--input-plan",
                "plan.mlir",
                "--emit-device-tasks",
                "--verify-icu-issues",
                "--device-task-inputs",
                "inputs.txt",
                "--output",
                "tasks.json",
            ],
        ),
    ):
        if a.resident and not projection:
            if what == "plan" and name == "res2":
                flags.append("--split-affine-rows")
            if what == "package":
                interface = folder / "residency.json"
                interface.write_text(json.dumps(resident_peers(a.out, name, a.retain_hidden, a.segment_conditions), indent=2) + "\n")
                flags.extend(["--resident-interface", str(interface)])
        with (folder / "commands.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(cwd=str(device), argv=cmd + flags)), file=f)
        with (folder / (what + ".log")).open("wb") as log:
            subprocess.run(cmd + flags, env=env, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=device)
    graph = json.loads((device / "graph_plan.json").read_bytes())
    report = dict(
        package=digest(device / "model.ftlpum"),
        compiler=digest(compiler),
        target=digest(a.target),
        kernel=digest(kernel),
        plan=digest(device / "plan.mlir"),
        nodes=len(graph["nodes"]),
        sources=len(graph["input_sources"]),
        edges=refs,
    )
    (folder / "compile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "fixture", "target", "out", "build"):
        cli.add_argument("--" + k, type=lambda p: Path(p).resolve(), required=True)
    cli.add_argument("--parts", nargs="+", choices=STAGES, default=STAGES)
    cli.add_argument("--resident", action="store_true", help="Match column endpoints across raw device images")
    cli.add_argument("--retain-hidden", action="store_true", help="Keep the block input across attention")
    cli.add_argument("--segment-conditions", action="store_true",
                     help="Share immutable modulation rows over the three S320 modality spans")
    cli.add_argument("--checkpoint-gain", action="store_true",
                     help="Keep the verified BF16 representation of each RMSNorm scale")
    args = cli.parse_args()
    require(not args.checkpoint_gain or args.resident, "checkpoint gains require resident columns")
    require(not args.segment_conditions or args.resident, "segmented conditions require resident edges")
    require(not args.retain_hidden or args.resident, "retained inputs require resident edges")
    require(not any(k.startswith("FTLPU_") for k in os.environ), "run with a clean FTLPU environment")
    require(len(set(args.parts)) == len(args.parts), "duplicate stage")
    require(all(not (args.out / stage).exists() for stage in args.parts), "use an unused output location")
    torch.set_num_threads(3)
    inputs = json.loads((args.fixture / "manifest.json").read_bytes())
    require(
        inputs["revision"] == REVISION
        and digest(args.weights / "config.json") == CONFIG
        and inputs["checkpoint"] == verify_shard(args.weights / SHARD),
        "wrong layer or condition weights",
    )
    require(
        all(digest(args.fixture / name) == item["sha256"] for name, item in inputs["files"].items()),
        "fixture changed",
    )
    for kind in ("bf16", "f32"):
        path = args.fixture / ("dynamic." + kind)
        size = SHAPE[0] * SHAPE[1] * (2 if kind == "bf16" else 4)
        if not path.exists():
            path.write_bytes(bytes(size))
        require(path.read_bytes() == bytes(size), "offline placeholders must be zero")
    failed = []
    order = ("attention", "ffn", "res1", "msa", "mlp", "res2") if args.resident else args.parts
    if args.retain_hidden:
        order = ("attention", "ffn", "msa", "res1", "mlp", "res2")
    for stage in order:
        if stage not in args.parts:
            continue
        try:
            compile_part(args, stage)
        except Exception:
            import traceback

            traceback.print_exc()
            failed.append(stage)
    require(not failed, f"compile failed for {failed}")
