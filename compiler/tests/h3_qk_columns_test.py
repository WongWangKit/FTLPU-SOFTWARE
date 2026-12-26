"""Inspect historical standalone S320 Q/K or QKV archives or compute a Q/K CPU reference.

New attention graphs go through ftlpu_frontend.export_model. This helper
never creates or edits Kernel IR, selects a strategy, or invokes the compiler.
"""
import argparse
import json
from pathlib import Path
import re
import sys

from h3_flash_attention_evidence import check, digest


def reference(kernel, output):
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from minimax_h3_joint_attention_test import bf16, bf16_bits, dequantized_nk, ordered_native_gemm, rotate
    from resident_multi_axis_norm_test import native_norm

    torch.set_num_threads(1)
    paths = json.loads(re.search(r'logical_inputs = (\[.*?\])', kernel)[1])
    check(len(paths) == 6, "expected positions, hidden, Q codes/gain and K codes/gain")
    pos = np.fromfile(paths[0], "<f4").reshape(320, 3)
    hidden = (np.fromfile(paths[1], "<u2").astype("<u4") << 16).view("<f4").reshape(320, 5376)
    tables = re.findall(r'rhs_block_scales = array<f32: (.*?)>', kernel)
    check(len(tables) == 2, "expected two W8 projections")
    result = {}
    for i, table in enumerate(tables):
        codes = np.fromfile(paths[2+2*i], np.int8).reshape(5376, 7168)
        gain = np.fromfile(paths[3+2*i], "<f4").reshape(128)
        scales = np.fromstring(table, dtype=np.float32, sep=",").reshape(23, 17)
        blocks = []
        for j in range(0, 7168, 1280):
            w = dequantized_nk(codes[:, j:j+1280].copy(), scales[j//320:j//320+4], 320).numpy().T
            x = bf16(ordered_native_gemm(hidden, w, 320, 16).reshape(320, -1, 128))
            blocks.append(bf16_bits(rotate(native_norm(x, gain, 1e-5, 320), pos, 16, 10000., True)))
        dest = output / f"output{i}.bin"
        np.concatenate(blocks, axis=1).tofile(dest)
        result[dest.name] = digest(dest)
    return result


def check_archive(path):
    """Check archived projection, FIFO and product contracts read-only."""
    plan = (path / "plan.mlir").read_text(encoding="utf8")
    order = plan.splitlines()[0]
    graph = json.loads((path / "graph_plan.json").read_bytes())
    outputs = graph["final_output_sources"]
    check(len(outputs) in (2, 3), "expected a standalone Q/K or QKV archive")
    for out in outputs:
        check(sum(x["elements"] for x in out["segments"]) == 320*56*128,
              "invalid Q/K logical size")
    project_v = len(outputs) == 3
    nvx2 = "ftlpu.plan.column_qk," in order
    split = "ftlpu.plan.vxm_split_results," in order
    products = "ftlpu.plan.vxm_qk_products," in order
    overlap = "ftlpu.plan.vxm_qkv_overlap," in order
    check(not (split and not nvx2 or products and not split or overlap and not project_v),
          "inconsistent Q/K policies")
    check(not project_v or products, "missing QKV product fusion")
    schedule = (path / "decoder_layer.schedule.mlir").read_text(encoding="utf8")
    commands = schedule.count("ftlpu.column_program =")
    check(commands == (2*56*(4 if products else 7) if nvx2 else 0), "column program count")
    if split:
        pages = 54 if project_v else 36
        check(order.count("paired_w8_stripes = true") == pages and
              order.count("split_mxm_results = true") == pages, "missing tail pairing")
        if overlap:
            tiles = re.findall(r'groups = array<i64: ([^>]+)>, opens_window = (true|false).*?tile = "([^"]+)"', order)
            anchors = {i for i, (_, opens, _) in enumerate(tiles) if opens == "true"}
            check(len(anchors) == 51, "missing QKV page windows")
            captures = [(i, int(group.split(",")[-1])) for i, (group, _, name) in enumerate(tiles)
                        if ".features" in name or (".columns" in name and ".kpage" not in name)]
            check(len(captures) == 92 and all(a in anchors and a < i for i, a in captures),
                  "FIFO capture outside its projected epoch")
        else:
            check(order.count("opens_window = true") == 30, "missing K page windows")
        if products:
            check(plan.count("group_stride = -48 : i64, offset = 48 : i64") == 112,
                  "one half-swap per head expected")
    return dict(image=digest(path / "task0.ftlpu"), outputs=len(outputs), columns=commands,
                split_results=split, fused_products=products, qkv_overlap=overlap)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="archive directory, or a six-input Kernel with --reference-only")
    cli.add_argument("output", type=Path, nargs="?", help="new CPU reference directory")
    cli.add_argument("--reference-only", action="store_true")
    args = cli.parse_args()
    if args.reference_only != (args.output is not None):
        cli.error("the output directory is only for --reference-only")
    if args.reference_only:
        kernel = args.source.read_text(encoding="utf8")
        check(kernel.count("ftlpu.kernel.multi_axis_rope") == 2
              and "tensor<320x56x128xbf16>" in kernel and "flash_attention" not in kernel,
              "expected the standalone S320 Q/K reference fixture")
        args.output.mkdir(parents=True, exist_ok=False)
        result = reference(kernel, args.output)
    else:
        result = check_archive(args.source)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
