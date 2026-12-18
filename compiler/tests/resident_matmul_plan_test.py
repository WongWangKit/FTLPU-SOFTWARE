"""Check unbound resident ABI planning, independent replay, and stale-plan rejection."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from native_projection_device_test import module, run_case
from native_ffn_device_test import kernel


def test_case(args, root, name, source, stage="kernel", flags=()):
    work = root / name
    work.mkdir(exist_ok=True)
    graph = work / "graph.mlir"
    graph.write_text(source, encoding="utf-8")
    command = [args.compile, "--input", graph, "--input-stage", stage,
               "--target-config", args.target_config, *flags]
    plan = work / "saved.mlir"
    subprocess.run([*command, "--emit-plan", "--output", plan], check=True)
    text = plan.read_text(encoding="utf-8")
    assert "ftlpu.plan.resident_matmuls" in text and "ftlpu.plan.handoff" in text, text[:1000]
    assert not re.search(r"\b(?:slice|bank|base_row|slices|address)\s*=", text)
    if name.startswith("ffn"):
        assert 'strategy = "ffn"' in text
        assert text.count("page_rows =") == 3
        assert 'lhs = "swiglu_bf16"' in text
        for role in ("gate_result", "up_result", "vxm_chain", "swiglu_bf16"):
            assert f'resident_value = "{role}"' in text
    if name == "cross":
        assert "split_k = true" in text and "keep_acc = true" in text
    direct, replay = work / "direct.ftlpu", work / "replay.ftlpu"
    for image, extra in ((direct, []), (replay, ["--input-plan", plan])):
        subprocess.run([*command, *extra, "--output", image,
                        "--verify-icu-issues", "--emit-operator-map"], check=True)
    for suffix in ("", ".operators.json"):
        assert Path(str(direct) + suffix).read_bytes() == Path(str(replay) + suffix).read_bytes(), (name, suffix)
    if args.opt and stage == "kernel":
        opt = [args.opt, "--target-config", args.target_config, "--icu-compression", "raw-macro", *flags]
        checked, bound, one = (work / n for n in ("checked.mlir", "bound.mlir", "one.mlir"))
        for pipeline, output in (("ftlpu-verify-plan", checked), ("ftlpu-plan-to-tensor", bound)):
            subprocess.run([*opt, "--pipeline", pipeline, "--input", plan, "--kernel-input", graph,
                            "--output", output], check=True)
        subprocess.run([*opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", graph, "--output", one],
                       check=True)
        assert bound.read_bytes().strip() == one.read_bytes().strip(), name
        physical = bound.read_text(encoding="utf-8")
        assert "ftlpu.tensor.matmul_task" in physical and "ftlpu.kernel." not in physical
        assert "base_row =" in physical and "ftlpu.bound_resident_matmuls" in physical
        generated = work / "opt.plan.mlir"
        subprocess.run([*opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", graph,
                        "--output", generated], check=True)
        assert generated.read_bytes().strip() == plan.read_bytes().strip(), name
        if name == "ffn":
            assert "ftlpu.tensor.swish_task" in physical and "ftlpu.tensor.elementwise_task" in physical
    if name == "w8":
        # Same W8 graph, no change in SRAM capacity. A compiler that
        # silently replans on import would emit a single page in both cases.
        # With 64 rows per page the middle page finishes N0 and opens N1.
        for rows, pages in ((96, 2), (64, 3)):
            narrower = text.replace("page_rows = 192", f"page_rows = {rows}").replace(
                "pages = 1 ", f"pages = {pages} ")
            if pages == 3:
                narrower = (narrower.replace("split_k = false", "split_k = true")
                            .replace("keep_acc = false", "keep_acc = true")
                            .replace("k_tiles_per_page = 3 ", "k_tiles_per_page = 2 "))
            assert narrower != text
            case = work / f"pages-{pages}"
            case.mkdir(exist_ok=True)
            smaller = case / "smaller.mlir"
            smaller.write_text(narrower, encoding="utf-8")
            image = case / "smaller.ftlpu"
            subprocess.run([*command, "--input-plan", smaller, "--output", image, "--verify-icu-issues",
                            "--emit-operator-map"], check=True)
            mapping = json.loads(Path(str(image) + ".operators.json").read_text())
            assert {row["block"] for row in mapping["runs"]} == set(range(pages))
            if args.runner:
                run_case(args, case, 4, 96, 39, "matmul", "f32", scale=0.1, binary=image, pages=pages)
        # Reroute both ends of an actual operation, preserving all values.
        rerouted = text.replace("activation_e = 8", "activation_e = 10").replace(
            "result_w = 16", "result_w = 20")
        assert rerouted != text and "activation_e = 10" in rerouted
        custom = work / "ports.mlir"
        custom.write_text(rerouted, encoding="utf-8")
        routed = work / "ports.ftlpu"
        subprocess.run([*command, "--input-plan", custom, "--output", routed,
                        "--verify-icu-issues"], check=True)
        assert direct.read_bytes() != routed.read_bytes()
        if args.runner:
            run_case(args, work, 4, 96, 39, "matmul", "f32", scale=0.1,
                     binary=routed, session=True)
    if name in ("w8", "ffn"):
        changed = [re.sub(r"weight_buffers = \d+", "weight_buffers = 3", text, count=1),
                   re.sub(r"page_rows = \d+", "page_rows = 1", text, count=1),
                   re.sub(r"(?m)^.*ftlpu\.plan\.handoff.*\n", "", text, count=1)]
        changed.extend([text.replace("activation_e = 8", "activation_e = 6"),
                        text.replace("activation_e = 8", "activation_e = 31"),
                        text.replace("mxm_streams =", "missing_streams =")])
        if name == "w8":
            changed.extend([narrower.replace("keep_acc = true", "keep_acc = false"),
                            narrower.replace("split_k = true", "split_k = false"),
                            narrower.replace("pages = 3 ", "pages = 2 ")])
        if name == "ffn":
            assert "overlap_swiglu = true" in text
            changed.append(text.replace("result_w = 20", "result_w = 16"))
            changed.append(text.replace('resident_value = "gate_result"', 'resident_value = "up_result"'))
            changed.append(text.replace("panel_batch = 1 ", "panel_batch = 0 "))
            changed.append(text.replace("panel_batch = 1 ", "panel_batch = 2 "))
        for invalid in changed:
            assert invalid != text
            stale = work / "bad.mlir"
            stale.write_text(invalid, encoding="utf-8")
            result = subprocess.run([*command, "--input-plan", stale, "--output", work / "bad.ftlpu"],
                                    capture_output=True)
            assert result.returncode != 0 and b"error" in result.stderr.lower(), (name, result.stderr[:500])
            assert not (work / "bad.ftlpu").exists()
    print("PASS", name, direct.stat().st_size, flush=True)


def run(args, root):
    test_case(args, root, "bf16", module(4, 64, 64, "matmul", "f32"))
    test_case(args, root, "cross", module(1, 8193, 33, "transpose", "f32"))
    test_case(args, root, "w8", module(4, 96, 39, "matmul", "f32", 0.1, True))
    form, stage = ("transpose", "kernel")
    test_case(args, root, "paged", module(32, 1536, 256, form, "bf16", 0.125, True),
              stage, ["--weight-bank", "1"])
    scales = (0.25, 0.125, 0.5)
    test_case(args, root, "ffn", kernel(32, 576, 1536, 576, "i8", "f32", "bf16", scales),
              flags=["--ffn-schedule", "fused"])
    test_case(args, root, "ffn_tail", kernel(1, 8224, 32, 35, "bf16", "f32", "f32", (1.0,) * 3),
              flags=["--ffn-schedule", "tail", "--weight-bank", "1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", required=True)
    parser.add_argument("--opt")
    parser.add_argument("--runner")
    parser.add_argument("--target-config", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run(args, args.output_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(args, Path(tmp))
