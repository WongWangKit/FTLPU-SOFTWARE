"""CPU references and offline scoring for archived H3 projection and head-normalization tests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F

from wan_pre_ffn_test import (ROOT, SafeTensorFile, bf16_bits, compare,
                              ordered_projection, projection_k_page_width, recorded_metrics)
from wan_weight_quantization import dequantized_nk, quantize, scale_attributes
from wan_hardware_reference import normalized
sys.path.insert(0, str(ROOT / "tools"))
from lpu32_trace_utilization import measure_model_compute, vxm_bypass
from run_model_tests import write_json


def record_h3_utilization(out, target, runtime, nodes):
    """Count dense MACs from logical tensor shapes, before compiler padding or K paging."""
    work = {}
    for node in nodes:
        if '"ftlpu.kernel.matmul"' in node["kernel"]:
            m, k = node["inputs"][0]["shape"]
            rhs_k, n = node["inputs"][1]["shape"]
            if k != rhs_k or node["outputs"][0]["shape"] != [m, n]:
                raise ValueError("inconsistent projection shape: " + node["name"])
            work[node["name"]] = m * k * n
        elif '"ftlpu.kernel.flash_attention"' in node["kernel"]:
            batch, queries, heads, width = node["inputs"][0]["shape"]
            keys = node["inputs"][1]["shape"][1]
            value_width = node["inputs"][2]["shape"][-1]
            if "causal=true" in node["kernel"]:
                position = int(re.search(r"query_position=(\d+):i64", node["kernel"])[1])
                pairs = batch * heads * sum(min(keys, position + row + 1) for row in range(queries))
            elif "causal=false" in node["kernel"]:
                pairs = batch * heads * queries * keys
            else:
                raise ValueError("missing attention mask for MAC accounting")
            work[node["name"] + ".qk"] = pairs * width
            work[node["name"] + ".pv"] = pairs * value_width
    topo, throughput = target["topology"], target["throughput"]
    word = topo["tiles_per_slice"] * topo["lanes_per_tile"] * target["mem"]["bytes_per_lane"]
    macs_per_cycle = throughput.get("mxm_rows", word) * throughput.get("mxm_columns", word)
    usage = measure_model_compute(out, runtime["output_ready_cycle"], throughput["mxms_per_hemisphere"],
                                  macs_per_cycle, work, vxm_slots=target["vxm"]["alus"])
    for name in ("input_to_output_ready", "compute_window"):
        window = usage[name]
        if window["cycles"]:
            window["useful_mac"] = sum(work.values()) / (window["cycles"] * usage["mxm_count"] * macs_per_cycle)
    (out / "fu_utilization.json").write_text(json.dumps(usage, indent=2) + "\n")
    return usage


def projection_port_activity(out):
    """Measure concurrent IW/Compute and same-hemisphere FP32 drains on the actual issue timeline."""
    activity = {}
    vector_cycles = set()
    first_compute = None
    def bursts(row):
        start, end = int(row["start"]), int(row["end"])
        for wave in range(int(row["outer_count"])):
            skip = int(bool(int(row["skip_first"])) and wave == 0)
            for item in range(skip, int(row["inner_count"])):
                delta = wave * int(row["outer_interval"]) + item * int(row["inner_interval"])
                yield range(start + delta, end + delta)
    with (out / "runtime.pipeline.csv").open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if re.fullmatch(r"VXM\.C\d+", row["resource"]) and not vxm_bypass(row["detail"]):
                for cycles in bursts(row):
                    vector_cycles.update(cycles)
            match = re.fullmatch(r"MXM\.([EW])(\d+)\.(Load|Compute)", row["resource"])
            if not match:
                continue
            side, local, op = match.groups()
            name = f"{side}{local}"
            masks = activity.setdefault(name, {"Load": set(), "Compute": set(), "drain": set()})
            for cycles in bursts(row):
                masks[op].update(cycles)
                if op == "Compute" and "destination=stream" in row["detail"]:
                    masks["drain"].update(cycles)
                if name == "E0" and op == "Compute" and (first_compute is None or cycles.start < first_compute.start):
                    first_compute = cycles
    if first_compute is None:
        raise ValueError("no E0 projection Compute in the actual trace")
    computing = set().union(*(m["Compute"] for m in activity.values()))
    loading = set().union(*(m["Load"] for m in activity.values()))
    def intervals(cycles):
        runs = []
        for cycle in sorted(cycles):
            if runs and cycle == runs[-1][1]:
                runs[-1][1] += 1
            else:
                runs.append([cycle, cycle + 1])
        return runs
    arithmetic = intervals(computing | vector_cycles)
    idle = [[prev[1], nxt[0]] for prev, nxt in zip(arithmetic, arithmetic[1:])]
    return dict(
        first_compute_start=first_compute.start, first_compute_end=first_compute.stop,
        first_compute_iw_overlap=len(activity["E0"]["Load"].intersection(first_compute)),
        iw_compute_overlap={key: len(m["Load"] & m["Compute"]) for key, m in activity.items()},
        mxm_vxm_compute_overlap=len(vector_cycles & computing),
        vxm_during_mxm_load_or_compute=len(vector_cycles & (loading | computing)),
        load_cycles={key: len(m["Load"]) for key, m in activity.items()},
        compute_cycles={key: len(m["Compute"]) for key, m in activity.items()},
        compute_runs=intervals(computing),
        arithmetic_window=[arithmetic[0][0], arithmetic[-1][1]],
        internal_idle_intervals=idle, internal_idle_cycles=sum(b-a for a,b in idle),
        paired_drains={side: dict(second_unit_cycles=len(activity[side+"1"]["drain"]),
                                  simultaneous_cycles=len(activity[side+"0"]["drain"] & activity[side+"1"]["drain"]))
                       for side in ("E", "W") if side+"1" in activity},
    )


def file_hash(path):
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def native_lanes(out, target):
    """Select the reference from the executed ICU images, including when rescoring."""
    directory = out / "runtime_icu_programs"
    manifest = directory / "native_images.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            native = any(row["format"] == "NMX2" for row in csv.DictReader(stream))
    else:
        # The run-only exporter writes this file exclusively for decoded
        # NMX2 images. Require an actual compute run, not just a CSV header.
        runs = directory / "native_mxm_runs.csv"
        if not runs.is_file():
            return None
        with runs.open(encoding="utf-8-sig", newline="") as stream:
            native = any(row["stream"] == "compute" and int(row["count"]) > 0
                         for row in csv.DictReader(stream))
    return target["topology"]["lanes_per_tile"] if native else None


def projection_reference_order(x, weights, tile, page_width, lanes):
    return ordered_projection(x, weights, tile, page_width, native_lanes=lanes)


DIT_SHARD_SHA256 = "2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028"


def fixture(directory, dit_shard=None):
    """Use the original layer-0 shard or a previously verified per-layer subset."""
    cfg = json.loads((directory / "config.json").read_text())
    if dit_shard is None:
        prov = json.loads((directory / "provenance.json").read_text())
        store = SafeTensorFile(directory / "model.safetensors")
    else:
        prov = dict(repo="MiniMaxAI/MiniMax-H3", layer=0,
                    revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
                    config_sha256="74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae",
                    subset_sha256=DIT_SHARD_SHA256)
        store = SafeTensorFile(dit_shard)
    if (prov["repo"] != "MiniMaxAI/MiniMax-H3"
            or cfg["_class_name"] != "MiniMaxH3Transformer3DModel"
            or file_hash(store.path) != prov["subset_sha256"]
            or file_hash(directory / "config.json") != prov["config_sha256"]):
        raise ValueError("H3 checkpoint provenance or content hash mismatch")
    prefix = f'transformer_blocks.{prov["layer"]}.attn.'
    heads, width = cfg["num_attention_heads"], cfg["attention_head_dim"]
    for name in ("norm_q", "norm_k", "to_q", "to_k", "to_v"):
        key = prefix + name + ".weight"
        shape = [width] if name.startswith("norm") else [heads * width, cfg["hidden_size"]]
        if (store.header[key]["shape"] != shape or store.header[key]["dtype"] != "BF16"
                or (dit_shard is None and not prov["tensors"][key]["file"].startswith("transformer/"))):
            raise ValueError("unexpected FL2VA source or geometry for " + key)
    if dit_shard is not None:
        meta = store.header[prefix + "to_out.0.weight"]
        if meta["shape"] != [cfg["hidden_size"], heads * width] or meta["dtype"] != "BF16":
            raise ValueError("unexpected FL2VA output weight")
    return cfg, prov, lambda name: store.read(prefix + name + ".weight")


def projection_values(x, codes, scales, tile, page_width, lanes, dtype):
    """Score independent output columns with bounded CPU scratch storage."""
    if dtype == "f32":
        rhs = dequantized_nk(codes, scales, tile)
        return (projection_reference_order(x, rhs.T.numpy(), tile, page_width, lanes),
                F.linear(torch.from_numpy(x), rhs).numpy())
    expected = np.empty((len(x), codes.shape[1]), dtype="<f4")
    reference = np.empty_like(expected)
    for first in range(0, codes.shape[1], tile):
        cols = slice(first, first + tile)
        block = first // tile
        rhs = dequantized_nk(codes[:, cols], scales[block:block+1], tile)
        expected[:, cols] = projection_reference_order(x, rhs.T.numpy(), tile, page_width, lanes)
        reference[:, cols] = F.linear(torch.from_numpy(x), rhs).numpy()
    # The accumulator remains FP32 across the full K reduction. The only
    # output conversion is the logical cast that consumes that accumulator.
    return (torch.from_numpy(expected).bfloat16().float().numpy(),
            torch.from_numpy(reference).bfloat16().float().numpy())


def projection_reference(out, directory, seed, tokens, dit_shard=None):
    cfg, prov, weight = fixture(directory, dit_shard)
    rng = np.random.default_rng(seed)
    shape = (tokens, cfg["hidden_size"])
    x = torch.from_numpy(rng.standard_normal(shape, dtype="float32")).bfloat16().float()
    values = {}
    for tag in ("q", "k", "v"):
        w = weight("to_" + tag)
        codes, scales = quantize(w, 320)
        exact = F.linear(x, torch.from_numpy(w)).numpy().ravel()
        approximate = F.linear(x, dequantized_nk(codes, scales, 320)).numpy().ravel()
        values[tag] = {"relative_l2": float(np.linalg.norm(approximate-exact)/np.linalg.norm(exact)),
                       "elements": exact.size}
    record = dict(scope="CPU quantization comparison on seeded boundary input", seed=seed, tokens=tokens,
                  block_size=320, revision=prov["revision"], checkpoint_sha256=prov["subset_sha256"],
                  pytorch_w8_vs_checkpoint_fp32=values)
    temp = out / "cpu_reference.tmp"
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(out / "cpu_reference.json")


def connected_binding_fingerprint(out, program):
    """Include the MEM bindings, weight pages and ordered input images in the replay check."""
    physical = json.loads((out / "graph_plan.json").read_bytes())
    bindings = {key: physical[key] for key in ("nodes", "weight_page_placements", "strategy_selections")}
    manifest = (out / "inputs.txt").read_text().splitlines()
    return dict(program_sha256=file_hash(out / program),
                bindings_sha256=hashlib.sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest(),
                input_sha256=[file_hash(out / path) for path in manifest if path.strip()])


def verify_connected_replay(out, plan):
    if plan and "automatic_binding" in plan:
        actual = connected_binding_fingerprint(out, "test.ftlpu")
        for key, expected in plan["automatic_binding"].items():
            if actual[key] != expected:
                raise ValueError(f"saved Plan replay differs from automatic compilation in {key}")
        plan["replay_binding_verified"] = True


class RecordedAttention:
    """Read-only validator for legacy logical graphs. No new graph or MLIR is emitted."""

    def __init__(self, source, out):
        self.source = source
        self.sha256 = file_hash(source / "graph.json")
        if source != out and file_hash(out / "graph.json") != self.sha256:
            raise ValueError("recorded graph differs from the selected fixture")
        graph = json.loads((source / "graph.json").read_bytes())
        if (set(graph) != {"format", "nodes", "constants", "outputs"} or
                graph["format"] != "ftlpu.logical-kernel-graph.v1"):
            raise ValueError("expected archived logical graph")
        self.nodes = graph["nodes"]
        self.constants = graph["constants"]
        self.outputs = graph["outputs"]
        self.checked = set()
        self.node_names = [node["name"] for node in self.nodes]
        self.files = [Path(c["file"]).name for c in self.constants]
        if len(set(self.node_names + self.files)) != len(self.node_names) + len(self.files):
            raise ValueError("ambiguous recorded attention operands")

    def verify_input(self, filename, expected):
        desc = self.constants[self.files.index(filename)]
        data = np.ascontiguousarray(expected)
        if (set(desc) != {"file", "shape", "dtype"} or Path(desc["file"]).resolve() != self.source / filename or
                filename != Path(desc["file"]).stem + "." + desc["dtype"] or
                list(data.shape) != desc["shape"] or
                hashlib.sha256(data).hexdigest() != file_hash(self.source / filename)):
            raise ValueError("recorded constant differs from official input: " + filename)
        self.checked.add(filename)

    def _source(self, operand, end):
        if set(operand) == {"dtype", "shape", "constant"} and 0 <= operand["constant"] < len(self.files):
            index = operand["constant"]
            name, desc = self.files[index], self.constants[index]
        elif (set(operand) == {"dtype", "shape", "node", "output"} and
              0 <= operand["node"] < end and operand["output"] == 0):
            index = operand["node"]
            name, desc = self.node_names[index], self.nodes[index]["outputs"][0]
        else:
            raise ValueError("invalid forward edge in recorded graph")
        if any(operand[k] != desc[k] for k in ("dtype", "shape")):
            raise ValueError("recorded input shape or dtype mismatch: " + name)
        return name

    def verify_node(self, name, operation, inputs, shape, dtype, attributes=""):
        idx = self.node_names.index(name)
        node = self.nodes[idx]
        edges = tuple(self._source(arg, idx) for arg in node["inputs"])
        # Only parse the one-operation envelope written by historical exports.
        match = re.fullmatch(
            r'module \{func\.func @stage\(([^)]*)\) -> (tensor<[^>]+>) \{ %y = '
            r'"ftlpu\.kernel\.(\w+)"\(([^)]*)\) \{(.*)\} : \(([^)]*)\) -> \2 return %y : \2 \} \}',
            node["kernel"])
        def tensor(desc):
            return "tensor<" + "x".join(map(str, [*desc["shape"], desc["dtype"]])) + ">"
        args = [f"%x{i}" for i in range(len(inputs))]
        types = [tensor(desc) for desc in node["inputs"]]
        output = dict(shape=list(shape), dtype=dtype)
        if (set(node) != {"name", "inputs", "outputs", "kernel"} or edges != inputs or
                node["outputs"] != [output] or not match or match.groups() != (
                    ", ".join(f"{a}: {t}" for a, t in zip(args, types)), tensor(output),
                    operation, ", ".join(args), attributes, ", ".join(types))):
            raise ValueError("recorded operation or operands differ for " + name)
        self.checked.add(name)

    def verify_projection(self, name, source, filename, codes, scales, tokens):
        self.verify_input(filename, codes)
        k, n = codes.shape
        self.verify_node(name, "matmul", (source, filename), (tokens, n), "f32",
                         f'm={tokens}:i64,k={k}:i64,n={n}:i64,unit="MXM",'+scale_attributes(scales))

    def verify_cast(self, name, source, shape):
        self.verify_node(name, "vector_alu", (source, source), shape, "bf16",
                         'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false')

    def verify_outputs(self, names):
        if (self.checked != set(self.files + self.node_names) or
                [self._source(v, len(self.nodes)) for v in self.outputs] != names):
            raise ValueError("recorded operands or public outputs differ")



def require_direct_page_sums(out, allocation=None, plan_path=None):
    """Check the selected Plan and the MEM transfers realized by the linker."""
    ir = (plan_path or out / "plan.mlir").read_text(encoding="utf-8")
    sums = set()
    edges = 0
    for line in ir.splitlines():
        if '"ftlpu.plan.handoff"' not in line:
            continue
        consumer = re.search(r'\bconsumer = "([^"]+)"', line)
        if not consumer or not re.search(r'\.kpage\d+\.(paired_sum|sum\d+)', consumer[1]):
            continue
        if 'kind = "direct_read"' not in line or 'kind = "fp32_page_sum_pair"' not in line:
            raise ValueError(f"projection partial sum still needs staging: {consumer[1]}")
        sums.add(consumer[1])
        edges += 1
    if not sums:
        raise ValueError("projection did not exercise a K-page reduction")
    audit = dict(consumers=len(sums), direct_operand_pairs=edges)
    if allocation is not None:
        copies = [transfer for transfer in allocation["linker_mem_transports"] if transfer["phase"] in sums]
        if copies:
            raise ValueError(f"planned local sum emitted a MEM transfer: {copies[0]}")
        audit["realized_sum_transports"] = len(copies)
        node_index = {node["name"]: node["node"] for node in allocation["nodes"]}
        for choice in allocation["strategy_selections"]:
            if choice.get("selected") != "page_sum_after_shared_weight_group":
                continue
            last = node_index[choice["last_weight_consumer"]]
            first = last - choice["weight_consumers"] + 1
            if not any(page["consumer_node"] <= first and last <= page["last_consumer_node"]
                       for page in allocation["weight_page_placements"]):
                raise ValueError(f"partial-sum overlap split a resident weight page at {choice['node']}")
    return audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, choices=("head_norm", "q", "qkv"))
    cli.add_argument("--tokens", type=int, default=8)
    cli.add_argument("--q-columns", type=int, help="test complete leading output tiles of the official Q matrix")
    cli.add_argument("--output-dtype", choices=("f32", "bf16"), default="f32",
                     help="--case q only: optionally return the BF16 cast instead of the FP32 accumulator")
    cli.add_argument("--seed", type=int, default=20261126)
    cli.add_argument("--require-direct-page-sums", action="store_true",
                     help="require K-page sums to read both operands locally and check the realized MEM transfers")
    cli.add_argument("--require-projection-overlap", action="store_true",
                     help="check actual IW overlap on the first Compute and concurrent final writes from both local MXMs")
    cli.add_argument("--require-resident-stripes", action="store_true",
                     help="require one physical column IW per K tile shared across all full token stripes")
    cli.add_argument("--input-plan", type=Path, help="verify the recorded Plan digest before scoring")
    cli.add_argument("--graph-fixture", type=Path,
                     help="verify and reuse a recorded graph.json and its exact official input files")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference-only", action="store_true", help="prepare Q or compare Q/K/V on CPU without CModel")
    mode.add_argument("--score-existing", action="store_true", help="verify the fixture and rescore recorded CModel outputs")
    cli.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/minimax_h3_fl2va/block0_qkv")
    cli.add_argument("--dit-shard", type=Path, help="official H3 DiT shard 1; --weights supplies config.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    args = cli.parse_args()
    if args.output_dtype != "f32" and args.case != "q":
        cli.error("BF16 output is only available for --case q")
    if args.reference_only and args.case == "head_norm":
        cli.error("--reference-only requires --case q or qkv")
    if args.require_resident_stripes:
        args.require_projection_overlap = True
    if args.reference_only and (args.graph_fixture or args.input_plan):
        cli.error("recorded graphs and Plans require --score-existing")
    if args.require_direct_page_sums and (args.reference_only or args.case == "head_norm"):
        cli.error("--require-direct-page-sums requires a compiled projection")
    if args.require_projection_overlap and (args.reference_only or args.case == "head_norm"):
        cli.error("--require-projection-overlap requires an executed projection with two MXMs per hemisphere")
    if args.tokens <= 0:
        cli.error("--tokens must be positive")
    if args.q_columns is not None and (args.case != "q" or args.q_columns <= 0):
        cli.error("--q-columns requires --case q and a positive output width")
    out = args.out.resolve()
    if args.score_existing:
        if not (out / "graph.json").is_file():
            cli.error("--score-existing requires a recorded graph and device artifacts in --out")
    else:
        if out.exists() and any(out.iterdir()):
            cli.error("CPU references require an empty output directory")
        out.mkdir(exist_ok=True, parents=True)
    if args.input_plan and args.score_existing:
        previous = json.loads((out/"summary.json").read_bytes())
        if previous.get("input_plan_sha256") != file_hash(args.input_plan):
            raise ValueError("recorded lowering did not use the supplied Plan")
    if args.reference_only and args.case == "qkv":
        projection_reference(out, args.weights, args.seed, args.tokens, args.dit_shard)
        return
    report = dict(status="running", case=args.case, tokens=args.tokens, seed=args.seed,
                  compiler_entry="cpu_reference" if args.reference_only else "recorded_execution",
                  command=sys.argv, output_dtype=args.output_dtype,
                  inputs="seeded BF16 operator boundary", persistent_state=[], checks={},
                  rtol=.008, atol=2e-5, relative_l2_limit=.001)
    def save():
        write_json(out / ("rescore.json" if args.score_existing else "summary.json"), report)
    save()
    try:
        if args.input_plan:
            report["input_plan_sha256"] = file_hash(args.input_plan)
        cfg, prov, weight = fixture(args.weights, args.dit_shard)
        heads, width, dim = cfg["num_attention_heads"], cfg["attention_head_dim"], cfg["hidden_size"]
        target = json.loads(args.target.read_text(encoding="utf-8-sig"))
        tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
        if tile != 320 or target["throughput"]["mxms_per_hemisphere"] != 2:
            raise ValueError("this acceptance profile requires LPU-MAX with 320 lanes and four MXMs")
        columns = args.q_columns or heads * width
        if columns != heads * width and (columns > heads * width or columns % tile):
            raise ValueError("a Q prefix must end on an official W8 scale block boundary")
        report.update(repository=prov["repo"], revision=prov["revision"], checkpoint_sha256=prov["subset_sha256"],
                      config_sha256=prov["config_sha256"], target_sha256=file_hash(args.target),
                      layer=prov["layer"], heads=heads, head_dim=width, hidden=dim)
        source = args.graph_fixture.resolve() if args.graph_fixture else out
        archive = RecordedAttention(source, out) if args.score_existing else None
        rng = np.random.default_rng(args.seed)
        def random_bf16(shape):
            arr = torch.from_numpy(rng.standard_normal(shape, dtype="float32")).bfloat16().float().numpy()
            return arr
        outputs = []
        fields = {}
        if args.case == "head_norm":
            eps = cfg["qk_norm_eps"]
            for tag in ("q", "k"):
                # Each contiguous row is one head of one token.
                x = random_bf16((args.tokens * heads, width))
                gamma = weight("norm_" + tag)
                archive.verify_input(tag + ".bf16", bf16_bits(x))
                archive.verify_input(tag + "_gamma.f32", gamma)
                archive.verify_node(tag + "_per_head", "rms_norm", (tag + ".bf16", tag + "_gamma.f32"),
                                    x.shape, "f32", f"axis=-1:i64,epsilon={eps:.9e}:f32")
                outputs.append(tag + "_per_head")
                fields[tag] = (x, gamma)
        else:
            report["projection_output_columns"] = columns
            x = random_bf16((args.tokens, dim))
            if archive:
                archive.verify_input("hidden.bf16", bf16_bits(x))
            else:
                bf16_bits(x).tofile(out / "hidden.bf16")
            for tag in (("q",) if args.case == "q" else ("q", "k", "v")):
                codes, scales = quantize(weight("to_" + tag)[:columns], tile)
                if archive:
                    archive.verify_projection("to_" + tag, "hidden.bf16", tag + ".i8", codes, scales, args.tokens)
                    if args.output_dtype == "bf16":
                        archive.verify_cast("q_bf16", "to_q", (args.tokens, columns))
                    outputs.append("q_bf16" if args.output_dtype == "bf16" else "to_" + tag)
                else:
                    codes.tofile(out / (tag + ".i8"))
                fields[tag] = scales
        if archive:
            archive.verify_outputs(outputs)
            report["graph_sha256"] = archive.sha256
        if args.case == "q":
            report.update(scope="Single DiT Q projection only; no Q/K normalization, RoPE or attention",
                          input_sha256=file_hash(source / "hidden.bf16"),
                          weight_sha256=file_hash(source / "q.i8"),
                          scales_sha256=hashlib.sha256(scales.astype("<f4", copy=False).tobytes()).hexdigest(),
                          tensor=f'transformer_blocks.{prov["layer"]}.attn.to_q.weight')
        save()
        if args.reference_only:
            lanes = target["topology"]["lanes_per_tile"]
            expected, _ = projection_values(x, codes, scales, tile, None, lanes, args.output_dtype)
            path = out / ("expected." + args.output_dtype)
            (bf16_bits(expected) if args.output_dtype == "bf16" else expected).tofile(path)
            raw = weight("to_q")[:columns]
            full = x @ raw.T
            report.update(status="reference_only",
                          reference_order="NMX2 supercell dot, FP32 lane sums, FP32 K-tile accumulation",
                          native_mxm_lanes=lanes, reference_elements=expected.size,
                          expected_sha256=file_hash(path),
                          checkpoint_bf16_sha256=hashlib.sha256(bf16_bits(raw).tobytes()).hexdigest(),
                          reference_vs_checkpoint_fp32=compare(expected.ravel(), full.ravel(),
                                                               report["rtol"], report["atol"]))
            return
        title = "MiniMax H3 " + args.case
        report["runtime"] = recorded_metrics(args.target, out, title)
        plan = json.loads((out/"graph_plan.json").read_bytes())
        if args.require_direct_page_sums:
            report["page_sums"] = require_direct_page_sums(out, plan, plan_path=args.input_plan)
        report["compute_utilization"] = record_h3_utilization(out, target, report["runtime"], archive.nodes)
        if args.require_projection_overlap:
            ports = projection_port_activity(out)
            report["projection_ports"] = ports
            if args.require_resident_stripes:
                groups = [entry for entry in plan["strategy_selections"]
                          if entry["selected"] == "reuse_ws_across_token_stripes"]
                stripes = args.tokens // tile
                if (stripes < 2 or not groups or any(g["token_stripes"] != stripes for g in groups)
                        or len(ports["compute_runs"]) > len(groups)
                        or any(ports["load_cycles"][unit] * stripes != cycles
                               for unit, cycles in ports["compute_cycles"].items())):
                    raise ValueError(f"WS stripe reuse or continuous Compute missing in actual FU issues: {ports}")
                switches = [entry for entry in plan["strategy_selections"]
                            if entry["selected"] == "install_ws_during_previous_final_compute"]
                if switches and len(switches) + 1 == len(groups):
                    runs = ports["compute_runs"]
                    stops = [(prev[1], nxt[0]) for prev, nxt in zip(runs, runs[1:])]
                    unexplained = [(a, b) for a, b in ports["internal_idle_intervals"]
                                   if not any(left <= a and b <= right for left, right in stops)]
                    if len(stops) > len(switches) or unexplained:
                        raise ValueError(f"arithmetic stalled outside the resident page transitions: {unexplained}")
            if (not ports["first_compute_iw_overlap"] or len(ports["paired_drains"]) != 2
                    or any(not v["second_unit_cycles"] or v["second_unit_cycles"] != v["simultaneous_cycles"]
                           for v in ports["paired_drains"].values())):
                raise ValueError(f"projection overlap missing in actual FU issues: {ports}")
        lanes = native_lanes(out, target)
        report["native_mxm_lanes"] = lanes
        for i, (tag, field) in enumerate(fields.items()):
            path = out / f"actual.{i}.bin"
            if args.output_dtype == "bf16":
                if path.stat().st_size != args.tokens * columns * 2 or lanes is None:
                    raise ValueError("expected a BF16 Q output and an executed NMX2 image")
                device = (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4")
            else:
                device = np.fromfile(path, "<f4")
            if args.case == "head_norm":
                x, gamma = field
                expected = normalized(x, gamma, eps, tile)
                reference = F.rms_norm(torch.from_numpy(x), (width,), torch.from_numpy(gamma), eps).numpy()
                checkpoint_reference = reference
            else:
                w = weight("to_" + tag)[:columns]
                if args.case == "q":
                    report["checkpoint_bf16_sha256"] = hashlib.sha256(bf16_bits(w).tobytes()).hexdigest()
                codes = np.fromfile(source / (tag + ".i8"), "i1").reshape(dim, columns)
                expected, reference = projection_values(x, codes, field, tile,
                                                        projection_k_page_width(plan, "to_"+tag),
                                                        lanes, args.output_dtype)
                checkpoint_reference = F.linear(torch.from_numpy(x), torch.from_numpy(w)).numpy()
                if args.output_dtype == "bf16":
                    report.update(expected_sha256=hashlib.sha256(bf16_bits(expected).tobytes()).hexdigest(),
                                  actual_sha256=file_hash(path))
            def score(ref):
                return compare(device, ref.ravel(), report["rtol"], report["atol"])
            result = dict(name=tag, elements=device.size, hardware=score(expected),
                          pytorch_same_precision=score(reference), checkpoint_fp32=score(checkpoint_reference))
            result["bit_differences"] = int(np.count_nonzero(device.view("<u4") != expected.ravel().view("<u4")))
            report["checks"][tag] = result
        if any(c["hardware"]["relative_l2"] > report["relative_l2_limit"] or
               (args.output_dtype == "bf16" and c["bit_differences"]) or
               c["hardware"]["outside_tolerance"] for c in report["checks"].values()):
            raise ValueError("output exceeds predeclared tolerance against the hardware-order reference")
        report["status"] = "passed"
    except Exception as err:
        report.update(status="failed", error=str(err))
        raise
    finally:
        save()


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
