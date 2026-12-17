"""Exercise planning separately from RCU selection, including non-default replay."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from native_moe_tile_test import check_grouped, grouped_fixture, kernel


def exercise(args, root, h):
    # A compact grouped problem whose expert union fits in one time window.
    # Replaying a narrower window and two F panels per page must still use
    # the same router, consume all H/F values and publish one answer.
    dims = (65, 2, h, 96, 3)
    experts, top_k, h, f, tokens = dims
    graph = root / "moe.mlir"
    graph.write_text(kernel(f, experts, h, tokens, top_k), encoding="utf-8")
    command = [args.compile, "--target-config", args.target_config,
               "--input-stage", "kernel", "--input", graph]
    plan = root / "plan.mlir"
    subprocess.run([*command, "--emit-plan", "--output", plan], check=True)
    saved = plan.read_text(encoding="utf-8")
    assert "ftlpu.plan.moe_matmuls" in saved and "grouped = true" in saved
    assert "group_tokens = 3 " in saved and "max_page_columns = 96 " in saved
    assert "router_weight_buffers = 2 " in saved
    assert "task_rows = 1 " in saved and "base_row =" not in saved
    direct = root / "direct.ftlpu"
    replay = root / "replay.ftlpu"
    subprocess.run([*command, "--output", direct], check=True)
    subprocess.run([*command, "--input-plan", plan, "--output", replay], check=True)
    assert direct.read_bytes() == replay.read_bytes()

    def modify(field, value):
        before = field.split(" = ")[0]
        edited = saved.replace(field + " ", before + " = " + value + " ", 1)
        assert edited != saved
        return edited

    for field, value in (("max_page_columns = 96", "33"), ("max_page_columns = 96", "128"),
                         ("group_tokens = 3", "0"), ("group_tokens = 3", "4"),
                         ("router_weight_buffers = 2", "3"),
                         ("task_rows = 1", "2"), (f"hidden = {h}", str(h * 2))):
        bad = root / "bad.mlir"
        bad.write_text(modify(field, value), encoding="utf-8")
        fail = subprocess.run([*command, "--input-plan", bad, "--output", root / "bad.ftlpu"],
                              capture_output=True, text=True)
        assert fail.returncode and "MoE" in fail.stderr and not (root / "bad.ftlpu").exists(), fail.stderr

    small = root / "small.mlir"
    choice = modify("max_page_columns = 96", "64").replace("group_tokens = 3 ", "group_tokens = 2 ")
    if h > 32:
        # Two K tiles per router output panel. Hold all expert windows
        # and page choices fixed so a dropped buffer choice is visible.
        control = root / "double.ftlpu"
        small.write_text(choice, encoding="utf-8")
        subprocess.run([*command, "--input-plan", small, "--output", control], check=True)
        choice = choice.replace("router_weight_buffers = 2 ", "router_weight_buffers = 1 ")
    small.write_text(choice, encoding="utf-8")
    tensor = root / "tensor.mlir"
    subprocess.run([args.opt, "--pipeline", "ftlpu-plan-to-tensor", "--target-config", args.target_config,
                    "--input", small, "--kernel-input", graph, "--output", tensor], check=True)
    bound = tensor.read_text(encoding="utf-8")
    assert "ftlpu.moe_matmuls" in bound and "group_tokens = 2 " in bound and "max_page_columns = 64 " in bound
    image = root / "small.ftlpu"
    subprocess.run([*command, "--input-plan", small, "--output", image], check=True)
    assert image.read_bytes() != direct.read_bytes()
    if h > 32:
        assert "router_weight_buffers = 1 " in bound
        assert image.read_bytes() != control.read_bytes(), "router ignored single buffering"
    expected = grouped_fixture(root, *dims)
    bank = root / "operands.bf16"
    x = root / "hidden.bf16"
    x.write_bytes(bank.read_bytes()[:tokens * h * 2])
    subprocess.run([args.runner, image, bank, root, "--session", x, "--trace-mode", "full"], check=True)
    check_grouped(root, *dims, expected)
    stats = json.loads((root / "cycles.json").read_text())
    assert stats["group_tokens"] == [2, 1] and stats["group_pages"] == [2, 2], stats
    print(f"PASS MoE T3 H{h} F96 E65 K2, replay windows 2+1, pages 64+32", flush=True)


def run(args, root):
    exercise(args, root, 32)
    router = root / "single_buffer"
    router.mkdir(exist_ok=True)
    exercise(args, router, 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("compile", "opt", "runner", "target-config"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run(args, args.output_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(args, Path(tmp))
