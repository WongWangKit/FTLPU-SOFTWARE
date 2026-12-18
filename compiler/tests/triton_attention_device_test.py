"""Cold causal attention and Qwen decoders through TTIR selection and native execution."""
from pathlib import Path
import argparse
import csv
import json
import re
import sys
import numpy as np

COMPILER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER / "tools"))
from import_hf_decoder_layer import bf16, bf16_bits
from triton_native_device_test import run


def attention_prefix(source):
    """Cut at the first residual and keep exactly the used function arguments."""
    body = source.split(") ->", 1)[1]
    match = re.search(r'^\s*%[\w.]+ = ftlpu.kernel.elementwise .*kind = "add"', body, re.M)
    prefix = body[:match.start()].rstrip()
    result = re.search(r'^\s*(%[\w.]+) = .* -> (tensor<[^>]+>)$', prefix.splitlines()[-1])
    header, args = source.split(") ->", 1)[0].split("(", 1)
    used = set(re.findall(r"%[\w.]+", prefix))
    args = [arg.strip() for arg in args.split(",") if arg.strip().split(":")[0] in used]
    return header + "(" + ", ".join(args) + ") ->" + prefix + (
        f"\n    return {result[1]} : {result[2]}\n  }}\n}}\n")


def fixture(folder, q3, decoder, full=False, multi=False):
    model = "qwen3_0_6b" if q3 else "qwen2_5_1_5b"
    source = (COMPILER / f"examples/{model}_decoder_layer/decoder_layer_seq32.kernel.mlir").read_text()
    if multi:
        source = (COMPILER / "examples/smollm2_135m_attention/attention_seq128.kernel.mlir").read_text()
    elif not decoder:
        source = attention_prefix(source)
    if not full and not multi:
        # Preserve the original graph and the 128-wide RoPE head. Shrink
        # head counts, hidden and FFN widths, including flattened QK Norm.
        dims = ({1024: 128, 2048: 256, 3072: 256, 512: 64, 256: 32, 16: 2, 8: 1} if q3
                else {1536: 256, 8960: 256, 256: 128, 12: 2, 2: 1})
        source = re.sub(r"(?:(?<=<)|(?<=x)|(?<== ))\d+(?=x| : i64)",
                        lambda m: str(dims.get(int(m[0]), int(m[0]))), source)
    (folder / "kernel.mlir").write_text(source)
    rng = np.random.default_rng(161020)
    arrays, paths = [], []
    shapes = re.findall(r"tensor<([\dx]+)x(bf16|i8)>", source.split(") ->")[0])
    for i, (dims, dtype) in enumerate(shapes):
        shape = tuple(map(int, dims.split("x")))
        if dtype == "i8":
            data = np.zeros(shape, np.int8)
            for col in range(shape[1]):
                rows = rng.choice(shape[0], 16, replace=False)
                data[rows, col] = rng.choice([-1, 1], 16)
            arrays.append(data.astype(np.float32))
        else:
            mean, std = ((0, .3) if i == 0 else (0, .02) if not q3 and i in (6, 7, 8)
                         else (.125, .005))
            data = bf16_bits(rng.normal(mean, std, shape))
            arrays.append((data.astype(np.uint32) << 16).view(np.float32))
        path = folder / f"input-{i}.bin"
        data.tofile(path)
        # Scales are embedded F32Splat bindings, with no runtime relocations.
        paths.append(str(path))
    (folder / "inputs.txt").write_text("\n".join(paths) + "\n")
    return arrays


def reference(args, q3, decoder, multi=False):
    def rms(x, gamma):
        return bf16(x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) * gamma)

    if multi:
        x, wq, wk, wv, wo = args
        z, dim, base = x, 64, 1e5
    else:
        x, gamma, wq, wk, wv, wo, *tail = args
        z, dim, base = rms(x, gamma), 128, 1e6
    m = len(x)
    q, k, v = [bf16(z @ w).reshape(m, -1, dim) for w in (wq, wk, wv)]
    if q3:
        q, k = rms(q, tail[0]), rms(k, tail[1])
        tail = tail[2:]
    elif not multi:
        q, k, v = [bf16(t + b.reshape(1, -1, 128)) for t, b in zip((q, k, v), tail)]
        tail = tail[3:]
    theta = np.arange(m, dtype=np.float32)[:, None, None] / (
        np.float32(base)**(np.arange(0, dim, 2, dtype=np.float32)/dim))
    cos, sin = bf16(np.cos(theta)), bf16(np.sin(theta))

    def rope(t):
        a, b = np.split(t, 2, axis=-1)
        return bf16(np.concatenate((a*cos - b*sin, b*cos + a*sin), axis=-1))

    def gqa(t):
        return t.repeat(q.shape[1]//t.shape[1], axis=1).transpose(1, 0, 2)

    logits = bf16(rope(q).transpose(1, 0, 2) @ gqa(rope(k)).transpose(0, 2, 1)) / np.sqrt(np.float32(dim))
    logits[:, np.triu(np.ones((m, m), dtype=bool), 1)] = -np.inf
    prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
    prob = bf16(prob / prob.sum(axis=-1, keepdims=True))
    context = bf16(prob @ gqa(v)).transpose(1, 0, 2).reshape(m, -1)
    result = bf16(context @ wo)
    if decoder:
        residual = bf16(x + result)
        post, gate, up, down = tail
        z = rms(residual, post)
        g = z @ gate
        hidden = bf16((g/(1+np.exp(-g))) * (z @ up))
        result = bf16(residual + bf16(hidden @ down))
    return result


def prepare(folder):
    from triton_w8a16_kernel import export_ttir
    from import_triton_w8a16 import import_projection, write_manifest
    folder.mkdir(parents=True, exist_ok=True)
    candidates = []
    for k, n in [(256, 256), (256, 128), (128, 256), (128, 128),
                 (1536, 1536), (1536, 256), (1024, 2048), (1024, 1024)]:
        path = folder / f"{k}_{n}.ttir"
        export_ttir(path, 32, n, k, 64, 32, 1.)
        candidates.append(import_projection(path, n // 64))
    for n in (576, 192):
        path = folder / f"128_576_{n}.ttir"
        export_ttir(path, 128, n, 576, 64, 32, 1.)
        candidates.append(import_projection(path, n // 64))
    write_manifest(folder / "triton_attention_w8a16.json", candidates)


def measure(folder, arrays, expected):
    sys.path.insert(0, str(COMPILER.parent / "tools"))
    from lpu32_trace_utilization import measure_trace

    bits = np.fromfile(folder / "result.0.bin", "<u2").reshape(expected.shape)
    actual = (bits.astype(np.uint32) << 16).view(np.float32)
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert np.isfinite(actual).all() and error < .03, (folder, error)
    m = len(arrays[0])
    # Each logical projection plus the two head products QK and PV.
    projections = [w for w in arrays[1:] if w.ndim == 2]
    macs = m * sum(w.size for w in projections) + 2*m*m*projections[0].shape[1]
    u = measure_trace(folder, None, vxm_slots=16, trace_name="pipeline.csv")
    for key in ("input_to_output_ready", "compute_window"):
        u[key]["logical_mac"] = macs / (2 * 32 * 32 * u[key]["cycles"])
    with (folder / "pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        readback = sum(int(row["end"]) - int(row["start"]) for row in csv.DictReader(stream)
                       if row["resource"] == "C2C.HostOutput")
    u.update(macs=macs, mxm_units=2, vxm_slots=16, readback=readback, nrmse=float(error),
             max_abs=float(np.max(np.abs(actual - expected))))
    (folder / "summary.json").write_text(json.dumps(u, indent=2))
    print(folder.name, "NRMSE", error, "max_abs", u["max_abs"], flush=True)
    return bits


def test(args, root, name):
    q3 = name == "qwen3"
    multi = name == "prefix128"
    decoder = name in ("qwen25", "qwen3")
    work = root / name
    work.mkdir(parents=True, exist_ok=True)
    arrays = fixture(work, q3, decoder, args.full, multi)
    expected = reference(arrays, q3, decoder, multi)
    common = [args.compile, "--input", work / "kernel.mlir", "--target-config", args.target_config,
              "--weight-bank", "1", "--mxm-execution", "ws"]
    select = ["--triton-kernels", args.manifest, "--triton-block-n", "64",
              "--triton-attention-projections", "qkv"]
    plan, image = work / "plan.mlir", work / "device.ftlpu"
    hit = "attention_qkv BLOCK_N=64 BLOCK_K=32"
    run(work, "plan", [*common, *select, "--emit-plan", "--output", plan], hit)
    assert "ftlpu.plan.nmx2_attention" in plan.read_text()
    assert plan.read_text().count("triton_tile =") == 3
    run(work, "compile", [*common, *select, "--verify-icu-issues", "--output", image], hit)
    binary = image.read_bytes()
    assert b"NMX2" in binary and b"NVX1" in binary
    replay = work / "replay.ftlpu"
    run(work, "replay", [*common, *select, "--input-plan", plan, "--output", replay])
    assert binary == replay.read_bytes()
    logical = work / "logical/device.ftlpu"
    run(work, "logical", [*common, *select, "--logical-inputs", work / "inputs.txt", "--output", logical])
    assert logical.read_bytes() == binary
    assert (logical.parent / "inputs.txt").read_text() == (work / "inputs.txt").read_text()

    def execute(label, path):
        folder = path.parent
        run(work, label, [args.runner, path, work / "inputs.txt", folder / "result",
                          folder / "pipeline.csv"], "host_operations=0")
        log = (work / (label + ".log")).read_text()
        if args.full:
            assert re.search(r"weight_page_prefetches=[1-9]", log)
        return measure(folder, arrays, expected)

    result = execute("run", image)
    if not args.full and name == "attention":
        default, miss = work / "default.ftlpu", work / "miss/device.ftlpu"
        miss.parent.mkdir(exist_ok=True)
        run(work, "default", [*common, "--output", default])
        unmatched = Path(__file__).parent / "Inputs/triton_native_w8a16.json"
        run(work, "miss", [*common, "--triton-kernels", unmatched, "--output", miss])
        assert miss.read_bytes() == default.read_bytes() != binary
        assert np.array_equal(result, execute("run_miss", miss))
        run(work, "stale", [*common, "--input-plan", plan, "--output", work / "stale.ftlpu"],
            "require replanning", True)


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    for key in ("compile", "runner", "target-config", "output-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).parent / "Inputs/triton_attention_w8a16.json")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--case", choices=("attention", "qwen25", "qwen3", "prefix128"))
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        config = json.loads(args.target_config.read_bytes())
        topology = config["topology"]
        if topology["tiles_per_slice"] * topology["lanes_per_tile"] != 32:
            sys.exit(77)
        with tempfile.TemporaryDirectory() as temp:
            for case in ([args.case] if args.case else ("attention", "qwen25", "qwen3")):
                test(args, (args.output_dir or Path(temp)).resolve(), case)
