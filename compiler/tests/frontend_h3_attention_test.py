"""H3 block-0 attention regression using the public PyTorch exporter and device compiler."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend import export_model
from frontend_projected_attention import ProjectedAttention
from ftlpu_frontend.block_linear import BlockLinear
from frontend_stage_replay_test import artifacts, compile_tasks, digest


# Pin only the six tensors used. Partial local mirrors need not store unrelated layers.
WEIGHTS = {
    "to_q": "196f9120ad018784bcefd4224f0e08fae88ba1adf079ecdca18410a414a6a2a4",
    "to_k": "8e9171f3b8cf894904d1ddbd96510739d7291d2992310de6a52e1d733ec895cd",
    "to_v": "275bbc993b1ba738831e04d86f290c9988108d96fe8c97c3b576a043c7ff3fe1",
    "to_out.0": "822cb426aaebe57d3d219b3c4f6855ca5c13821cb84ebe0a7474fe3a87869fd6",
    "norm_q": "34a3f13557a2c0a9af260e48d431041e381779a0f61616cfe9800ec839693519",
    "norm_k": "8991949ddea3bc2136a0fcf0b980fa63bd0df760207e3116f7ce96df4e6ca058",
}
INPUTS = {
    "positions.f32": "c880a680c82396a7a3b8fd4bbf8f3571e84947d23eeddd724a93be70ab50520a",
    "hidden.bf16": "b4a3541681d8d03eb378b02ab341e2050b85c03c55c75785fe53b42765e9d063",
}


def load_attention(weights, *, open_file=safe_open):
    cfg = weights / "config.json"
    if digest(cfg) != "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae":
        raise ValueError("unexpected DiT config")
    config = json.loads(cfg.read_bytes())
    with open_file(str(weights / "diffusion_pytorch_model-00001-of-00014.safetensors"),
                   framework="pt") as store:
        def load(key):
            value = store.get_tensor(f"transformer_blocks.0.attn.{key}.weight")
            if (value.dtype != torch.bfloat16 or
                    hashlib.sha256(value.view(torch.uint8).numpy()).hexdigest() != WEIGHTS[key]):
                raise ValueError(f"invalid attention parameter {key}")
            return value

        projections = [BlockLinear.from_weight(load(k), 320) for k in ("to_q", "to_k", "to_v", "to_out.0")]
        model = ProjectedAttention(
            projections, [load("norm_q").float(), load("norm_k").float()],
            heads=config["num_attention_heads"], width=config["attention_head_dim"],
            epsilon=config["qk_norm_eps"], frequencies=config["rope_freq_dim"], theta=config["rope_theta"])
    return model.eval(), config


def fixture(weights, inputs, *, open_file=safe_open):
    model, config = load_attention(weights, open_file=open_file)
    if any(digest(inputs / k) != v for k, v in INPUTS.items()):
        raise ValueError("expected S320 seeded hidden and original three-axis positions")
    pos = torch.from_numpy(np.fromfile(inputs / "positions.f32", "<f4")).reshape(320, 3)
    x = torch.from_numpy(np.fromfile(inputs / "hidden.bf16", "<u2")).view(torch.bfloat16)
    return model.eval(), (pos, x.reshape(320, config["hidden_size"]))


def compare_static(reference, device):
    """Compare a renamed export at the physical boundary, without using it as compiler input."""
    old, new = artifacts(reference), artifacts(device)
    for key in ("tasks", "physical"):
        if old[key] != new[key]:
            raise ValueError(f"changed {key}")

    def images(folder):
        return {p.name: digest(p) for p in (folder / "icu").glob("*.bin")}

    icu = images(reference)
    if not icu or images(device) != icu:
        raise ValueError("missing or different ICU instruction memory")
    left, right = [json.loads((folder / "graph_plan.json").read_bytes()) for folder in (reference, device)]
    # torch.export lists lifted buffers before user inputs. Preserve physical
    # order and require a one-to-one rename of logical identifiers only.
    names, args = {}, {}
    for x, y in zip(left["nodes"], right["nodes"], strict=True):
        names.setdefault(x["name"].partition(".")[0], y["name"].partition(".")[0])
    for x, y in zip(left["input_sources"], right["input_sources"], strict=True):
        if "logical_argument" in x:
            key = x["logical_argument"]
            x["logical_argument"] = args.setdefault(key, y["logical_argument"])
    for mapping in (names, args):
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("aliased logical names")
    for table, fields in (("nodes", ("name",)), ("linker_mem_transports", ("phase",)),
                          ("planar_handoffs", ("producer", "consumer")), ("strategy_selections", ("node",))):
        for entry in left[table]:
            for field in fields:
                if field in entry and isinstance(entry[field], str):
                    first, dot, tail = entry[field].partition(".")
                    entry[field] = names.get(first, first) + dot + tail
    if left != right:
        raise ValueError(f"physical plan changed in {[k for k in left.keys() | right.keys() if left.get(k) != right.get(k)]}")
    return dict(physical_inputs=len(old["physical"]), icu_images=len(icu), nodes=len(left["nodes"]),
                package_byte_identical=old["package"] == new["package"],
                baseline_package=old["package"], logical_names=names)


def compile_attention(args):
    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model, inputs = fixture(args.weights, args.inputs)
    suffix = ".exe" if os.name == "nt" else ""
    tools = args.build_dir.resolve() / "compiler"
    opt, compiler = (tools / (n + suffix) for n in ("ftlpu_opt", "ftlpu-compile"))
    exporter = tools.parent / "runtime" / ("ftlpu_icu_program_export" + suffix)
    if not exporter.is_file():
        exporter = tools / exporter.name
    settings = dict(target_config=args.target_config.resolve(), icu_compression="raw-macro",
                    sxm_architecture="fifo", mxm_execution="ws")
    if getattr(args, "projection_paging", None):
        settings["projection_paging"] = args.projection_paging
    origin = dict(repo="MiniMaxAI/MiniMax-H3", layer=0, revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
                  tensors=WEIGHTS, boundary="seeded BF16 hidden, packed positions", inputs=INPUTS)
    bundle = out / "bundle"
    export_model(model, bundle, example_inputs=inputs, attention_precision="bf16_qkp",
                 backend_pipeline="ftlpu-kernel-to-plan", backend_tool=opt, backend_options=settings,
                 input_provenance=origin, verify_numerics=True, rtol=0, atol=0)
    kernel = bundle / "bound.kernel.mlir"
    source = kernel.read_text(encoding="utf8")
    if any(key in source for key in ("experimental_vxm_", "ftlpu.plan.", "ftlpu.projection_consumer_overlap")):
        raise ValueError("the frontend may not set column scheduling policy")
    abi = json.loads((bundle / "bindings.json").read_bytes())
    kinds = [item["kind"] for item in abi["patterns"]]
    if (kinds != ["block_linear", "rms_norm", "multi_axis_rope"] * 2 +
            ["block_linear", "attention_bshd", "block_linear"] or
            abi["outputs"][0]["kernel_type"] != "tensor<320x5376xf32>"):
        raise ValueError(f"unexpected attention ABI {kinds}")
    device = out / "device"
    evidence = compile_tasks(compiler, settings, kernel, device)
    plan = (device / "plan.mlir").read_text(encoding="utf8")
    for option in ("column_qk", "column_flash", "vxm_split_results", "vxm_qk_products",
                   "vxm_qkv_overlap", "grouped_output_pipeline", "score_lookahead"):
        if "ftlpu.plan." + option not in plan:
            raise ValueError(f"expected automatic attention policy {option}")
    evidence.update(target=digest(args.target_config), compiler=digest(compiler), opt=digest(opt),
                    exporter=digest(exporter), scope="static", persistent_state=[])
    subprocess.run([str(exporter), "task0.ftlpu", "icu"], cwd=device, check=True)
    if args.baseline:
        evidence["comparison"] = compare_static(args.baseline.resolve(), device)
    (out / "compile.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
    print(evidence["tasks"], evidence["images"], len(evidence["physical"]), "physical inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "inputs", "target-config", "build-dir", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--projection-paging", help="optional C++ planner policy")
    parser.add_argument("--baseline", type=Path, help="optional comparison only, after compilation")
    compile_attention(parser.parse_args())
