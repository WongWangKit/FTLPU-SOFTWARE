"""Verify a compiled H3 visual block for 17 or 1029 tokens, MAX FIFO, W8 and BF16.

Pass the output directory of the Kernel to Plan and device-tasks commands.
Optional replay checks use the original Kernel and target_config.json there.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess


MARKER = "ftlpu.plan.short_biased_attention"


STRIPED = "ftlpu.plan.striped_biased_attention"


def check_striped(case, plan):
    header = plan.partition("\n")[0]
    assert MARKER not in header
    for flag in (STRIPED, "ftlpu.plan.shared_stripe_gains", "ftlpu.plan.tiled_projection_bias"):
        assert header.count(flag + ",") == 1
    graph = json.loads((case / "graph_plan.json").read_bytes())
    tasks = json.loads((case / "tasks.json").read_bytes())
    assert [t["weight_page_uses"] for t in tasks] == [8, 16, 0, 84]
    assert all(0 < t["vxm_commands"] <= 4096 for t in tasks)
    nodes = graph["nodes"]
    index = {node["name"]: i for i, node in enumerate(nodes)}
    bands = (0, 320, 640, 960)
    for head in range(32):
        for query in range(4):
            prefix = f"visual.attention.b0.h{head}.q{query}."
            for key in range(4):
                prob = prefix + f"softmax.q0.prob{key}"
                assert index[prefix + f"qk{key}"] < index[prob + ".fp32"] < index[prob]
                assert index[prob] < index[prob + ".token_major"] < index[prefix + "pv"]
    # Each bias stripe has to read the correct portions of the 292-row
    # producers. In particular the last 69 rows start at 960 - 876.
    for page in range(9):
        last_projection = index[f"ffn.w1.row876.page{page}"]
        for row in bands:
            bias = f"ffn.w1.bias.block{6 * page}.t{row}"
            assert last_projection < index[bias]
            if page < 8:
                assert index[bias] < index[f"ffn.w1.row0.page{page + 1}"]
    tail, = (line for line in plan.splitlines()
             if 'consumer = "ffn.w1.bias.block0.t960", input = 0' in line)
    assert "0, 161280, 132480, 1" in tail
    for col in (0, 1280):
        for k in range(0, 8192, 1920):
            for row in bands[:-1]:
                name = f"ffn.w2.columns{col}.kpage{k}.row{row}.page0"
                assert any(use["strategy"] == "captured_fifo_words" and
                           use["operand"] == 0 and use["copied_vectors"] == 0
                           for use in nodes[index[name]]["access_plans"])
    for row in bands:
        for col in range(0, 2048, 320):
            bias = f"ffn.w2.bias.t{row}.c{col}"
            assert index[bias + ".fp32"] < index[bias]
    output, = graph["final_output_sources"]
    assert output["dtype"] == "bf16" and len(output["segments"]) == 1029 * 7
    for i, part in enumerate(output["segments"]):
        row, block = divmod(i, 7)
        width = min(320, 2048 - 320 * block)
        assert part["logical_offset"] == row * 2048 + 320 * block
        assert part["elements"] == width and part["live_until"] == "graph_output"
        assert part["source_shape"] == [min(320, 1029 - 320 * (row // 320)), width]
        assert part["source_offset"] == (row % 320) * width and part["source_stride"] == 1


def check_plan(plan):
    assert plan.count(MARKER) == 1 and MARKER + "," in plan.splitlines()[0]
    edges = defaultdict(list)
    owners = {}
    for line in plan.splitlines():
        if '"ftlpu.plan.buffer"(' in line:
            owners[line.split()[0]] = line
        elif '"ftlpu.plan.handoff"(' in line:
            match = re.search(r'consumer = "([^"]+)", input = (\d+) : i64', line)
            if match:
                edges[match[1], int(match[2])].append(line)

    def edge(name, index=0):
        entry, = edges[name, index]
        return entry

    def source(entry):
        return owners[re.search(r'handoff"\((%\d+)\)', entry)[1]]

    def rounded(name, width):
        entry = edge(name)
        assert f'producer = "{name}.fp32"' in source(entry)
        assert f"tensor<17x{width}xf32>" in entry
        result, = [line for line in owners.values() if f'producer = "{name}"' in line]
        assert f"tensor<17x{width}xbf16>" in result

    for head in range(32):
        prefix = f"visual.attention.b0.h{head}.q0.softmax.q0."
        for part in ("k0.max", "block0.sum"):
            item = edge(prefix + part)
            assert "tensor<17x17xf32>" in item
            assert 'contract = "gather_fp32_reduction_rows"' in item
        rounded(prefix + "prob0", 17)

    for col in range(0, 2048, 320):
        rounded(f"ffn.w2.bias.c{col}", min(320, 2048 - col))
        if col + 320 <= 2048:
            fifo = edge(f"visual.norm1.c{col}.features")
            skip = edge(f"visual.residual1.r0.c{col}.fp32")
            assert 'contract = "read_fifo_east_words"' in fifo
            assert 'contract = "gather_serial_vector_operand"' in skip
            assert source(fifo) == source(skip)
            assert 'hemisphere = "both", layout = "fp16_pair_planar"' in source(fifo)

    for col in range(0, 8192, 320):
        name = f"ffn.product.r0.c{col}"
        rounded(name, min(320, 8192 - col))
        assert 'kind = "direct_read"' in edge(name + ".fp32")
        assert 'contract = "gather_serial_vector_operand"' in edge(name + ".fp32", 1)
    return edge("visual.attention.b0.value.t0.c320"), edge("visual.attention.b0.h0.q0.softmax.q0.k0.max")


def check_schedule(case):
    graph = json.loads((case / "graph_plan.json").read_bytes())
    output, = graph["final_output_sources"]
    segments = output["segments"]
    assert len(segments) == 17 * 7 and output["dtype"] == "bf16"
    for i, piece in enumerate(segments):
        row, col = divmod(i, 7)
        n = min(320, 2048 - col * 320)
        assert piece["logical_offset"] == row * 2048 + col * 320
        assert piece["elements"] == n and piece["live_until"] == "graph_output"
        assert piece["source_offset"] == row * n and piece["source_stride"] == 1
    count = 0
    with (case / "decoder_layer.schedule.mlir").open(encoding="utf-8") as stream:
        for line in stream:
            if "schedule.native_vxm_frames" in line and "global_word = 353 :" in line:
                assert "active_mask = 3 :" in line and "output_each" in line
                assert "local_words = array<i32: 32, 0, 0, 0, 0, 0, 0, 0>" in line
                count += 1
    assert count == 215


def reject(args, plan, side, maximum):
    case = args.case
    kernel = (case / "kernel.mlir").read_text(encoding="utf-8")
    flipped = side.replace("read_fifo_west_words", "read_fifo_east_words")
    direct = maximum.replace('kind = "copy"', 'kind = "direct_read"').replace(
        "gather_fp32_reduction_rows", "read_serial_identity")
    for name, bad, diagnostic in (
        ("type", plan.replace(MARKER, MARKER + " = false"), "invalid short biased attention plan"),
        ("striped", plan.replace(MARKER, STRIPED), "invalid striped biased attention plan"),
        ("both", plan.replace(MARKER, MARKER + ", " + STRIPED), "invalid striped biased attention plan"),
        ("gain", plan.replace(MARKER, "ftlpu.plan.shared_stripe_gains"), "invalid shared stripe gains"),
        ("tiles", plan.replace(MARKER, "ftlpu.plan.tiled_projection_bias"), "invalid tiled projection bias"),
        ("side", plan.replace(side, flipped), "FIFO capture requires BF16 source lanes"),
        ("reduction", plan.replace(maximum, direct), "invalid saved tile operand at visual.attention.b0.h0"),
    ):
        assert bad != plan
        dest = (args.out / name).resolve()
        dest.mkdir(parents=True, exist_ok=False)
        body, n = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                          f'ftlpu.artifact_directory = "{dest.as_posix()}"', kernel)
        assert n == 1
        (dest / "kernel.mlir").write_bytes(body.encode())
        (dest / "plan.mlir").write_bytes(bad.encode())
        result = subprocess.run([
            str(args.compile.resolve()), "--input-stage", "kernel", "--input", "kernel.mlir",
            "--target-config", str((case / "target_config.json").resolve()),
            "--icu-compression", "raw-macro", "--sxm-architecture", "fifo", "--mxm-execution", "ws",
            "--require-resolved-handoffs", "--input-plan", "plan.mlir", "--emit-device-tasks",
            "--device-task-inputs", "inputs.txt", "--verify-icu-issues", "--output", "tasks.json",
        ], cwd=dest, stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
        (dest / "replay.log").write_bytes(result.stdout)
        assert result.returncode == 1 and diagnostic.encode() in result.stdout, name
        assert not any((dest / f).exists() for f in ("tasks.json", "task0.ftlpu", "model.ftlpum"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--compile", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.compile) != bool(args.out):
        parser.error("--compile and --out must be supplied together")
    plan = (args.case / "plan.mlir").read_text(encoding="utf-8")
    if STRIPED in plan.partition("\n")[0]:
        if args.compile:
            parser.error("Use S17 for rejection tests and S1029 for striped package checks")
        check_striped(args.case, plan)
        return
    side, maximum = check_plan(plan)
    check_schedule(args.case)
    if args.compile:
        reject(args, plan, side, maximum)


if __name__ == "__main__":
    main()
