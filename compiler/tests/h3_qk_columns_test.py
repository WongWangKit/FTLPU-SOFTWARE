"""Recompile a standalone H3 hidden -> Q,K fixture and test saved window validation.

The input is the six-input S320 kernel in the Q/K baseline, before opt-in.
Only the compiler produces the Plan, physical layouts and device program.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kernel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--compiler", type=Path)
    cli.add_argument("--target", type=Path)
    cli.add_argument("--reference-only", action="store_true")
    cli.add_argument("--split-results", action="store_true",
                     help="use dual MXM returns and schedule Q/K heads across K pages")
    cli.add_argument("--fuse-products", action="store_true",
                     help="use two multiply columns in both RMS scaling and rotation")
    cli.add_argument("--project-v", type=Path,
                     help="extract the matching V from the original joint Kernel and compare QKV orders")
    args = cli.parse_args()
    if args.project_v and (not args.fuse_products or args.reference_only):
        cli.error("--project-v requires a compiler test with --fuse-products")
    if args.fuse_products and not args.split_results:
        cli.error("--fuse-products requires --split-results")
    kernel = args.kernel.read_text(encoding="utf8")
    marker = "ftlpu.experimental_vxm_qk"
    check(marker not in kernel and kernel.count("ftlpu.kernel.multi_axis_rope") == 2
          and "tensor<320x56x128xbf16>" in kernel and "flash_attention" not in kernel,
          "expected the unmarked S320 Q/K fixture")
    if args.project_v:
        # Import the original W8 V, BF16 cast and logical row view only.
        src = args.project_v.read_text(encoding="utf8").splitlines()
        q = kernel.splitlines()
        def inputs(lines):
            return json.loads(re.search(r'logical_inputs = (\[.*?\])', lines[1])[1])
        check(src[2:14] == q[2:14] and inputs(src)[:6] == inputs(q) and len(inputs(src)) == 8,
              "shared Q/K source differs")
        check('matmul"(%arg1, %arg6)' in src[14] and 'logical_name = "to_v"' in src[14]
              and "rhs_block_scales" in src[14] and 'kind = "cast"' in src[15]
              and "reshape %13" in src[16], "missing original V")
        q[1] = q[1].replace("%arg5: tensor<128xf32>)",
                            "%arg5: tensor<128xf32>, %arg6: tensor<5376x7168xi8>)")
        q[1] = q[1].replace("xbf16>) attributes", "xbf16>, tensor<17920x128xbf16>) attributes")
        q[1] = q[1].replace(json.dumps(inputs(q)), json.dumps(inputs(src)[:7]))
        check(len(inputs(q)) == 7 and "return %5, %11 :" in q[14], "wrong interface")
        q[14] = q[14].replace("%11 :", "%11, %14 :") + ", tensor<17920x128xbf16>"
        kernel = "\n".join(q[:14]+src[14:17]+q[14:])+"\n"
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if args.reference_only:
        print(json.dumps(reference(kernel, root), indent=2))
        return
    if not args.compiler or not args.target:
        cli.error("provide --compiler and --target for the raw-macro test")
    cmd = [str(args.compiler.resolve()), "--input-stage", "kernel", "--input", "kernel.mlir",
           "--target-config", str(args.target.resolve()), "--icu-compression", "raw-macro",
           "--sxm-architecture", "fifo", "--mxm-execution", "ws", "--require-resolved-handoffs"]
    bind = cmd + ["--input-plan", "plan.mlir", "--emit-device-tasks", "--verify-icu-issues",
                  "--device-task-inputs", "inputs.txt", "--output", "tasks.json"]

    def directory(name, opt_in):
        path = root / name
        path.mkdir()
        flags = marker + ", "
        if args.split_results:
            flags += "ftlpu.experimental_vxm_split_results, "
        if args.fuse_products:
            flags += "ftlpu.experimental_vxm_qk_products, "
        if args.project_v and opt_in:
            flags += "ftlpu.experimental_vxm_qkv_overlap, "
        attr = (flags if opt_in or args.project_v else "") + f'ftlpu.artifact_directory = "{path.as_posix()}"'
        text, count = re.subn(r'ftlpu.artifact_directory = "[^"]+"', lambda _: attr, kernel)
        check(count == 1, "expected a unique archive path")
        (path / "kernel.mlir").write_text(text, encoding="utf8")
        return path

    for opt_in in (False, True):
        path = directory("candidate" if opt_in else "baseline", opt_in)
        for name, command in (("plan", cmd + ["--emit-plan", "--output", "plan.mlir"]), ("bind", bind)):
            with (path / (name+".log")).open("wb") as log:
                subprocess.run(command, cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
        plan = (path / "plan.mlir").read_text(encoding="utf8")
        nvx2 = opt_in or bool(args.project_v)
        check(("ftlpu.plan.vxm_qkv_overlap" in plan) == bool(args.project_v and opt_in), "QKV policy")
        check(("ftlpu.plan.column_qk" in plan) == nvx2, "plan policy lost")
        schedule = (path / "decoder_layer.schedule.mlir").read_text(encoding="utf8")
        check(schedule.count("ftlpu.column_program =") == (2*56*(4 if args.fuse_products else 7) if nvx2 else 0), "column program count")
        if nvx2 and args.split_results:
            order = plan.splitlines()[0]
            check("ftlpu.plan.vxm_split_results," in order, "lost split policy")
            pages = 54 if args.project_v else 36
            check(order.count("paired_w8_stripes = true") == pages and
                  order.count("split_mxm_results = true") == pages, "missing tail pairing")
            check(order.count("opens_window = true") == (34 if args.project_v and opt_in else 30), "missing K page windows")
            check(("ftlpu.plan.vxm_qk_products," in order) == args.fuse_products, "product policy")
            if args.fuse_products:
                check(plan.count("group_stride = -48 : i64, offset = 48 : i64") == 112,
                      "one half-swap per head expected")
            graph = json.loads((path / "graph_plan.json").read_bytes())
            check(len(graph["final_output_sources"]) == (3 if args.project_v else 2), "missing Q or K")
            for out in graph["final_output_sources"]:
                check(sum(x["elements"] for x in out["segments"]) == 320*56*128,
                      "invalid Q/K logical size")
        print(path.name, digest(path / "task0.ftlpu"))

    policy = "NVX2 Q/K plan mismatch"
    window = "invalid projected rotary column window"
    cases = [
        ("bool", "ftlpu.plan.column_qk,", "ftlpu.plan.column_qk = false,", policy),
        ("missing", "ftlpu.plan.column_qk,", "", policy),
        ("unpaired", "opens_window = true", "opens_window = false",
         "non-contiguous MXM accumulator handoff" if args.split_results else window),
        ("early", "opens_window = false", "opens_window = true", window),
    ]
    if args.split_results:
        cases.append(("missing-return", "ftlpu.plan.vxm_split_results,", "",
                      "incompatible saved MXM result policy"))
    if args.fuse_products:
        cases += [
            ("missing-products", "ftlpu.plan.vxm_qk_products,", "",
             "incompatible saved Q/K product policy"),
            ("bad-swap", "group_stride = -48 : i64, offset = 48 : i64",
             "group_stride = -48 : i64, offset = 0 : i64", "invalid saved tile operand"),
        ]
    if args.project_v:
        cases.append(("missing-overlap", "ftlpu.plan.vxm_qkv_overlap,", "",
                      "incompatible saved QKV overlap policy"))
    for tag, left, right, expected in cases:
        path = directory(tag, True)
        check(left in plan, "missing mutation site")
        (path / "plan.mlir").write_text(plan.replace(left, right, 1), encoding="utf8")
        result = subprocess.run(bind, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (path / "replay.log").write_bytes(result.stdout)
        check(result.returncode != 0 and expected.encode() in result.stdout, tag)
        check(not any((path / name).exists() for name in ("tasks.json", "task0.ftlpu", "model.ftlpum")), tag)


if __name__ == "__main__":
    main()
