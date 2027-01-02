"""Independent arithmetic checks for stateless, projected, global BF16 Attention.

Input tensors and declared precision come from the PyTorch fixture. Never use
a compiler template or device output to construct a golden tensor. Hashes of
logical row stripes allow validation of different query groups and sessions.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from native_attention_reference import native_context
from native_mxm_reference import ordered_native_gemm
from minimax_h3_joint_attention_test import bf16, rotate
from resident_multi_axis_norm_test import native_norm


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def bits(a):
    return torch.as_tensor(a).bfloat16().view(torch.uint16).numpy()


def widen(a):
    return (a.astype("<u4") << 16).view("<f4")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def blocks(n, size):
    return (slice(i, min(i + size, n)) for i in range(0, n, size))


def gemm(a, layer, word, lanes):
    """Dequantize logical [N,K] strips. Preserve the complete MXM K reduction."""
    require(layer.codes.dtype == torch.int8 and not layer.independent_halves
            and layer.groups == 1, "expected a single W8 grid")
    n, k = layer.codes.shape
    require(a.shape[1] == k, "projection input extent")
    block = layer.block
    codes = layer.codes.cpu().numpy()
    scales = bf16(layer.scales.cpu().numpy())
    out = np.empty((len(a), n), dtype="<f4")
    # Bound reference scratch space in N. No matrix is partitioned in K.
    for dst in blocks(n, 4 * block):
        start = dst.start // block
        grid = scales[start:start+4].repeat(block, 0).repeat(block, 1)
        w = bf16(codes[dst].astype("<f4") * grid[:dst.stop-dst.start, :k])
        right = w.T.copy()
        for b in blocks(len(a), word):
            out[b, dst] = ordered_native_gemm(a[b], right, word, lanes)
    require(np.isfinite(out).all(), "non-finite projection result")
    return out


@torch.inference_mode()
def reference(model, inputs, target):
    """Global keys even for tail queries. Never allocate an [H,T,T] tensor."""
    pos, source = inputs
    n, hidden = source.shape
    h, d = model.heads, model.width
    lanes = target["topology"]["lanes_per_tile"]
    word = lanes * target["topology"]["tiles_per_slice"]
    require(word > 0 and n > 0 and pos.shape == (n, 3)
            and source.dtype == torch.bfloat16 and pos.dtype == torch.float32,
            "expected BF16 hidden states and three FP32 position coordinates")
    enabled = (model.q, model.k, model.v, model.out)
    require(all(m.codes.shape == (h*d, hidden) for m in enabled[:3])
            and model.out.codes.shape == (hidden, h*d), "inconsistent projection weights")

    def stripes(a):
        return [digest(a[b]) for b in blocks(n, word)]

    qkv = []
    projections = {}
    x = source.cpu().view(torch.uint16).numpy()
    positions = pos.cpu().numpy()
    for name, layer, gain in zip("qkv", enabled[:3], (model.q_gain, model.k_gain, None)):
        data = np.empty((n, h, d), dtype="<u2")
        # Dequantize once per projection for this CPU reference. The rounding
        # before RMSNorm and again at the model's rotary boundary is required.
        wide = gemm(widen(x), layer, word, lanes).reshape(n, h, d)
        for b in blocks(n, word):
            y = bf16(wide[b])
            if gain is not None:
                normalized = native_norm(y, gain.cpu().numpy(), model.epsilon, word)
                y = rotate(normalized, positions[b], model.freq, model.theta, True)
            require(np.isfinite(y).all(), "invalid projection or rotary result")
            data[b] = bits(y)
        del wide
        projections[name] = stripes(data)
        qkv.append(data)
        print("checked reference projection", name, flush=True)
    q, k, v = qkv
    context = np.empty_like(q)
    for head in range(h):
        key = widen(k[:, head:head+1])
        value = widen(v[:, head:head+1])
        for b in blocks(n, word):
            y = native_context(widen(q[b, head:head+1]), key, value, word, lanes)
            require(np.isfinite(y).all(), "non-finite global context")
            context[b, head:head+1] = bits(y)
        print("checked reference head", head, flush=True)
    del q, k, v, qkv, data
    out = gemm(widen(context).reshape(n, h*d), model.out, word, lanes)
    projections["out"] = stripes(out)
    return dict(format="projected-native-reference-v1", device_execution=False, state=[],
                shape=[n, hidden, h, d], stripe=word, lanes=lanes, keys=n,
                input_sha256=digest(x), positions_sha256=digest(positions),
                projections=projections, context=digest(context),
                context_stripes=[stripes(context[:, i]) for i in range(h)],
                context_heads=[digest(context[:, i]) for i in range(h)],
                output=digest(out))


def verify_boundaries(native, graph, assembly, results, output):
    """Check the actual selected dependency closure, even for partial Q sets."""
    n, hidden, heads, width = native["shape"]
    word = native["stripe"]
    require(native["format"] == "projected-native-reference-v1" and not native["device_execution"]
            and native["keys"] == graph["rows"] == n and graph["heads"] == heads
            and graph["width"] == width and graph["stripe"] == word
            and assembly["dtype"] == "f32", "wrong oracle or graph extent")
    seen = set()
    published = []
    records = assembly["calls"]
    full = assembly["format"] == "logical-row-results-v1"
    require(full or assembly["format"] == "selected-row-results-v1", "unknown assembly")
    results = Path(results)
    checked = 0
    prior = -1
    for row in records:
        i = row["call"]
        require(prior < i < len(graph["calls"]), "duplicate, reordered or invalid call")
        op = graph["calls"][i]
        name, head = op["kind"], op["head"]
        first, size = op["row"], op["live"]
        require(all(link[0] in seen for link in op["links"]), (i, "missing producer"))
        require(name in ("q", "k", "v", "context", "out") and 0 <= first < n
                and first % word == 0 and 0 < size <= n-first
                and (size % word == 0 or first+size == n), (i, "partial reference stripe"))
        if name == "context":
            require(0 <= head < heads, "invalid context head")
            gold = native["context_stripes"][head]
            count = width
        else:
            gold = native["projections"][name]
            count = hidden if name == "out" else heads * width
        item = 4 if name == "out" else 2
        path = results / str(i) / "output0.bin"
        require(row["bytes"] == path.stat().st_size == item*size*count, (i, "size"))
        buf = np.memmap(path, mode="r", dtype=np.uint8, shape=(size, item*count))
        require(digest(buf) == row["output_sha256"], (i, "result was replaced"))
        for segment in blocks(size, word):
            require(digest(buf[segment]) == gold[(first+segment.start)//word],
                    (i, name, head, first+segment.start, "native bit mismatch"))
        if name == "out":
            published.append((first, size))
        checked += size*count
        seen.add(i)
        prior = i
    require(len(published) == assembly["output_stripes"] and
            sum(s for _, s in published) == assembly["rows"] > 0 and
            output.stat().st_size == assembly["rows"] * hidden * 4, "incomplete public result")
    require(all(a+b <= c for (a, b), (c, _) in zip(published, published[1:])), "overlapping outputs")
    if full:
        require(len(seen) == len(graph["calls"]) and assembly["rows"] == n
                and assembly["output_sha256"] == native["output"], "full coverage")
    data = np.memmap(output, mode="r", dtype="<f4", shape=(assembly["rows"], hidden))
    require(digest(data) == assembly["output_sha256"], "bad final output digest")
    start = 0
    for first, size in published:
        for segment in blocks(size, word):
            require(digest(data[start+segment.start:start+segment.stop]) ==
                    native["projections"]["out"][(first+segment.start)//word], "stripe order")
        start += size
    return dict(rows=start, full=full, calls=len(seen), checked_including_intermediates=checked,
                checked_output=int(data.size), native_mismatches=0, output=assembly["output_sha256"])


def check_saved_run(native, bundle, device):
    """Verify archived raw outputs. Never launch a runner or modify old data."""
    def read(path):
        return json.loads(path.read_bytes())

    top = bundle / "row_program.json"
    manifest = read(top)
    plan = bundle / "row_program.json.d/program/program.json"
    record = read(device / "execution.json")
    assembly = read(device / "assembled/assembly.json")
    name = "output0.bin" if record["full_output"] else "selected.bin"
    kernel = hashlib.sha256((bundle/"model.kernel.mlir").read_bytes()).hexdigest()
    graph = hashlib.sha256(plan.read_bytes()).hexdigest()
    prefix = kernel + native["target_sha256"] + graph
    identity = manifest["identity"]
    operands = [identity[i:i+64] for i in range(len(prefix), len(identity), 64)]
    require(identity == record["identity"] == assembly["identity"] and identity.startswith(prefix)
            and native["target_sha256"] == manifest["target_sha256"]
            and all(native[k] in operands for k in ("input_sha256", "positions_sha256"))
            and kernel == manifest["kernel_sha256"] and graph == manifest["program_sha256"]
            and record["output_sha256"] == assembly["output_sha256"]
            and record["rows"] == assembly["rows"], "run provenance")
    checked = verify_boundaries(native, read(plan), assembly, device / "results", device / "assembled" / name)
    require(checked["full"] == record["full_output"], "full and partial runs cannot be exchanged")
    return checked


def compare_pytorch(archive, assembly, graph, output):
    """Secondary comparison with the existing H3 W8 tolerance. Never replace the native check."""
    manifest = json.loads((archive/"pytorch.json").read_bytes())
    n, hidden = manifest["shape"]
    eager = archive/"pytorch.f32"
    require(n == graph["rows"] == manifest["key_length"] and graph["heads"] == manifest["heads"]
            and manifest["dtype"] == "f32" and eager.stat().st_size == n*hidden*4
            and output.stat().st_size == assembly["rows"]*hidden*4, "eager shape")
    x = np.memmap(output, mode="r", dtype="<f4", shape=(assembly["rows"], hidden))
    y = np.memmap(eager, mode="r", dtype="<f4", shape=(n, hidden))
    require(digest(x) == assembly["output_sha256"] and digest(y) == manifest["sha256"],
            "eager or assembled data changed")
    cursor = different = outside = 0
    error = norm = peak = 0.
    first = None
    for record in assembly["calls"]:
        op = graph["calls"][record["call"]]
        if op["kind"] != "out":
            continue
        start, size = op["row"], op["live"]
        actual = x[cursor:cursor+size]
        ref = y[start:start+size]
        require(actual.shape == ref.shape == (size, hidden)
                and np.isfinite(ref).all() and np.isfinite(actual).all(), "invalid public output")
        different += int(np.count_nonzero(actual.view("<u4") != ref.view("<u4")))
        bad = np.abs(actual-ref) > 2e-5 + .008*np.abs(ref)
        outside += int(np.count_nonzero(bad))
        if first is None and bad.any():
            row, col = np.argwhere(bad)[0]
            first = dict(query=int(start+row), column=int(col),
                         actual=float(actual[row, col]), expected=float(ref[row, col]))
        target = ref.astype("<f8")
        delta = np.abs(actual-target)
        error += float(np.sum(delta*delta))
        norm += float(np.sum(target*target))
        peak = max(peak, float(delta.max()))
        cursor += size
    require(cursor == len(x) and norm > 0, "unexpected eager result")
    l2 = float(np.sqrt(error/norm))
    return dict(elements=int(x.size), different_bits=different, max_abs=peak, relative_l2=l2,
                outside_tolerance=outside, first_mismatch=first, atol=2e-5, rtol=.008,
                relative_l2_limit=.001, passed=(outside == 0 and l2 <= .001))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--pytorch", type=Path, help="also enforce the H3 W8 PyTorch tolerance")
    options = parser.parse_args()
    result = check_saved_run(json.loads(options.native.read_bytes()), options.bundle, options.device)
    if options.pytorch:
        base = options.device / "assembled"
        plan = options.bundle / "row_program.json.d/program/program.json"
        result["pytorch_w8"] = compare_pytorch(
            options.pytorch, json.loads((base/"assembly.json").read_bytes()), json.loads(plan.read_bytes()),
            base/("output0.bin" if result["full"] else "selected.bin"))
    print(json.dumps(result, indent=2))
    if options.pytorch and not result["pytorch_w8"]["passed"]:
        raise SystemExit(1)
