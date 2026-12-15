"""A native Kernel with dead/returned results must obey its saved storage lifetimes."""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path


def run(opt, pipeline, source, output, *extra, reject=None):
    process = subprocess.run([opt, "--pipeline", pipeline, "--input", source, "--output", output, *extra],
                             text=True, capture_output=True)
    if reject is None and process.returncode:
        raise AssertionError(process.stderr)
    if reject and (not process.returncode or reject not in process.stderr):
        raise AssertionError(f"expected {reject!r}, got {process.returncode}: {process.stderr}")


def test(opt, kernel, root):
    plan, split, one = (root / name for name in ("plan.mlir", "split.mlir", "one.mlir"))
    run(opt, "ftlpu-kernel-to-plan", kernel, plan)
    run(opt, "ftlpu-verify-plan", plan, root / "verified.plan.mlir", "--kernel-input", kernel)
    run(opt, "ftlpu-plan-to-tensor", plan, split, "--kernel-input", kernel)
    run(opt, "ftlpu-kernel-to-tensor", kernel, one)
    if one.read_bytes().strip() != split.read_bytes().strip() or "ftlpu.tensor.matmul" not in split.read_text():
        raise AssertionError("one-shot and saved Plan produced different physical Tensor IR")
    run(opt, "ftlpu-kernel-to-plan", split, root / "wrong_stage.mlir",
        reject="expected Kernel IR before memory planning")
    ir = plan.read_text()
    for pattern, message in [(r'^.*"ftlpu[.]plan[.]region".*$', "missing region"),
                             (r'^.*kind = "public_output".*$', "missing func.return operand")]:
        broken, count = re.subn(pattern, "", ir, count=1, flags=re.MULTILINE)
        if not count:
            raise AssertionError(f"test Plan lacks {pattern}")
        invalid = root / "invalid.mlir"
        invalid.write_text(broken)
        run(opt, "ftlpu-plan-to-tensor", invalid, root / "invalid.tensor.mlir",
            "--kernel-input", kernel, reject=message)
    for field, changed in [('layout = "weight_operand"', 'layout = "activation_operand"'),
                           ('input_ports = [', 'omitted_ports = [')]:
        assert field in ir
        wrong = root / "wrong_arg.plan.mlir"
        wrong.write_text(ir.replace(field, changed, 1))
        run(opt, "ftlpu-plan-to-tensor", wrong, root / "wrong_arg.tensor.mlir",
            "--kernel-input", kernel, reject="saved native storage or port conflicts")
    different = root / "different.mlir"
    different.write_text(kernel.read_text().replace("return %result", "return %middle"))
    run(opt, "ftlpu-plan-to-tensor", plan, root / "wrong.mlir", "--kernel-input", different, reject="kernel_sha256")


def fixed_ports(opt, root):
    cases = {
        "packed_fp4_projection": (
            ["1x32xbf16", "32x16xi8", "32x1xf8E8M0FNU"], "1x32xbf16", ""),
        "moe": (["1x32xbf16", "2x32xbf16", "2x64x32xbf16", "2x32x32xbf16"], "1x32xbf16",
                '{k = 1 : i64, score_function = "softmax", group_reduce = "none", groups = 1 : i64, '
                'top_groups = 1 : i64, choice_bias = false, normalize = true, routed_scale = 1.0 : f32, shared_expert = "none"}'),
    }
    for name, (shapes, result_shape, options) in cases.items():
        types = [f"tensor<{s}>" for s in shapes]
        operands = [f"%x{i}" for i in range(len(types))]
        arguments = ", ".join(f"{v}: {t}" for v, t in zip(operands, types))
        result = f"tensor<{result_shape}>"
        kernel, plan, tensor = [root / (name + suffix) for suffix in [".mlir", ".plan.mlir", ".tensor.mlir"]]
        kernel.write_text(f'module {{ func.func @test({arguments}) -> {result} {{\n'
                          f'  %y = "ftlpu.kernel.{name}"({", ".join(operands)}) {options} '
                          f': ({", ".join(types)}) -> {result}\n  return %y : {result}\n}} }}')
        run(opt, "ftlpu-kernel-to-plan", kernel, plan)
        run(opt, "ftlpu-plan-to-tensor", plan, tensor, "--kernel-input", kernel)
        symbolic = plan.read_text()
        assert "physical_ports" in tensor.read_text() and "base_row" not in symbolic
        assert "ftlpu.plan.fixed_port_roles" in symbolic
        role = "e8m0_block_scale" if name == "packed_fp4_projection" else "expert_down_weight"
        assert role in symbolic
        broken = root / (name + ".missing_role.mlir")
        broken.write_text(symbolic.replace("ftlpu.plan.fixed_port_roles", "ftlpu.plan.missing_roles", 1))
        run(opt, "ftlpu-plan-to-tensor", broken, tensor, "--kernel-input", kernel,
            reject="saved fixed device port roles conflict")


def native_vector_stages(opt, root):
    kernel = root / "vector.kernel.mlir"
    kernel.write_text(
        'module { func.func @gate(%x: tensor<1x32xbf16>) -> tensor<1x32xf32> {\n'
        '  %y = "ftlpu.kernel.vector_alu"(%x, %x) {kind = "sigmoid", use_immediate = true, '
        'immediate = 0.0 : f32, reduce = false} : (tensor<1x32xbf16>, tensor<1x32xbf16>) -> tensor<1x32xf32>\n'
        '  return %y : tensor<1x32xf32>\n} }')
    prebound = root / "vector.prebound.kernel.mlir"
    for needle, replacement in [
            ('kind = "sigmoid"', 'ftlpu.vector_result_placement = {bank = 0 : i64, slices = [0 : i64]}, kind = "sigmoid"'),
            ('kind = "sigmoid"', 'base_row = 17 : i64, kind = "sigmoid"'),
            ('kind = "sigmoid"', 'ports = [{bank = 1 : i64}], kind = "sigmoid"'),
            ('%x: tensor<1x32xbf16>', '%x: tensor<1x32xbf16> {ftlpu.port = {slice = 4 : i64}}'),
            ('-> tensor<1x32xf32> {\n', '-> (tensor<1x32xf32> {ftlpu.port = {address = 0 : i64}}) {\n')]:
        prebound.write_text(kernel.read_text().replace(needle, replacement, 1))
        run(opt, "ftlpu-kernel-to-plan", prebound, root / "illegal.plan.mlir",
            reject="physical port already assigned on Kernel input")
    plan, tensor, schedule = (root / ("vector." + name + ".mlir") for name in ("plan", "tensor", "schedule"))
    run(opt, "ftlpu-kernel-to-plan", kernel, plan)
    run(opt, "ftlpu-plan-to-tensor", plan, tensor, "--kernel-input", kernel)
    original = plan.read_text()
    assert "ftlpu.plan.vector_chains =" in original
    corrupted, count = re.subn(r"columns = array<i64: [^>]+>", "columns = array<i64: 99>",
                               original, count=1)
    assert count == 1
    invalid_chain = root / "vector.invalid_chain.mlir"
    invalid_chain.write_text(corrupted)
    run(opt, "ftlpu-plan-to-tensor", invalid_chain, root / "invalid_chain.tensor.mlir",
        "--kernel-input", kernel, reject="saved VXM chain stages conflict")
    choice = 'ftlpu.plan.vector_operand_layout = "channel_words"'
    assert choice in original
    wrong = root / "vector.changed.plan.mlir"
    wrong.write_text(original.replace(choice, choice.replace("channel_words", "broadcast_elements"), 1))
    run(opt, "ftlpu-plan-to-tensor", wrong, root / "vector.changed.tensor.mlir",
        "--kernel-input", kernel, reject="saved VXM operand layout conflicts")
    physical = tensor.read_text()
    assert "base_row" not in plan.read_text() and 'kind = "sigmoid"' not in physical
    assert "ftlpu.vector_result_placement" in physical
    run(opt, "ftlpu-tensor-to-schedule", tensor, schedule)
    assert "ftlpu.schedule." in schedule.read_text()
    # The sigmoid expands to negate, exp, add and reciprocal. Split off
    # negate while preserving all four opcodes, ports and result precisions.
    groups = iter(["array<i64: 0>", "array<i64: 1, 2, 3>", "array<i64>", "array<i64>"])
    split_ir, changed = re.subn(r"\bcolumns = array<i64[^>]*>", lambda _: "columns = " + next(groups), original)
    assert changed == 4 and split_ir != original
    split_plan = root / "two_groups.plan.mlir"
    split_tensor = root / "two_groups.tensor.mlir"
    split_schedule = root / "two_groups.schedule.mlir"
    split_plan.write_text(split_ir)
    run(opt, "ftlpu-plan-to-tensor", split_plan, split_tensor, "--kernel-input", kernel)
    assert "ftlpu.vector_issue_columns = array<i64: 1, 2, 3>" in split_tensor.read_text()
    run(opt, "ftlpu-tensor-to-schedule", split_tensor, split_schedule)
    def memory_issues(path):
        return len(re.findall(r"ftlpu\.schedule\.mem_(?:read|write|transfer)\b", path.read_text()))
    assert memory_issues(split_schedule) > memory_issues(schedule), "saved chain boundary requires a spill and reload"
    broken = root / "vector.unbound.mlir"
    broken.write_text(physical.replace("ftlpu.vector_result_placement", "missing_result_port"))
    run(opt, "ftlpu-tensor-to-schedule", broken, schedule, reject="incomplete vector memory plan")



def native_flash_stages(opt, root, target):
    def kernel_file(width):
        path = root / f"flash{width}.kernel.mlir"
        tensor = f"tensor<32x{2*width}xbf16>"
        cfg = (f'head_dim = {width} : i64, kv_heads = 2 : i64, query_heads = 2 : i64, '
               'seq_len = 32 : i64, kv_seq_len = 32 : i64, actual_kv_len = 32 : i64, '
               'position_offset = 0 : i64, attention_strategy = "flash_tile"')
        path.write_text(
            f'module {{ func.func @tile(%q: {tensor}, %k: {tensor}, %v: {tensor}) -> {tensor} {{\n'
            f'  %o = ftlpu.kernel.attention_core %q, %k, %v {{config = {{{cfg}}}}} '
            f': ({tensor}, {tensor}, {tensor}) -> {tensor}\n  return %o : {tensor}\n}} }}')
        return path

    args = ["--target-config", target]
    plan, physical = root / "flash.plan.mlir", root / "flash.tensor.mlir"
    for width in (32, 32768):
        source = kernel_file(width)
        run(opt, "ftlpu-kernel-to-plan", source, plan, *args)
        saved = plan.read_text()
        assert "ftlpu.plan.flash_resources" in saved and "word_planes" in saved
        assert "base_row" not in saved and "ftlpu.tensor." not in saved
        if width == 32:
            run(opt, "ftlpu-plan-to-tensor", plan, physical, "--kernel-input", source, *args)
            assert "base_row" in physical.read_text()
            corrupt = root / "flash.changed.mlir"
            corrupt.write_text(saved.replace("words = 32 :", "words = 33 :", 1))
            run(opt, "ftlpu-plan-to-tensor", corrupt, physical, "--kernel-input", source, *args,
                reject="saved Flash resource geometry conflicts")
        else:
            run(opt, "ftlpu-plan-to-tensor", plan, physical, "--kernel-input", source, *args,
                reject="Flash port query requires 32768 MEM rows")


def bf16_row_max_ports(opt, root, target):
    x, y = "tensor<4x64xbf16>", "tensor<1x64xf32>"
    kernel = root / "bf16_row_max.kernel.mlir"
    kernel.write_text(f"""module {{ func.func @stage(%x:{x}) -> {y}
        attributes {{ftlpu.vector_bf16_spill=false}} {{
        %v = ftlpu.kernel.vector_alu %x, %x {{kind="multiply", use_immediate=true,
          immediate=1.0:f32, reduce=true, reduction_axis=0:i64,
          reduction_kind="max", reduction_seed_first=true}} : ({x},{x}) -> {y}
        return %v : {y} }} }}""")
    flags = ["--target-config", target, "--require-resolved-handoffs"]
    plan, tensor, schedule = (root / ("row_max." + name + ".mlir") for name in ("plan", "tensor", "schedule"))
    run(opt, "ftlpu-kernel-to-plan", kernel, plan, *flags)
    run(opt, "ftlpu-plan-to-tensor", plan, tensor, "--kernel-input", kernel, *flags)
    run(opt, "ftlpu-tensor-to-schedule", tensor, schedule, "--target-config", target)
    assert "row_max.fp32_accumulator" in schedule.read_text()


def dense_core_ports(opt, root, target):
    # Cross a tile boundary. Q and K have split reduction domains, V is a
    # transpose input, and the result uses the selected native context layout.
    q, kv = "tensor<128x1024xbf16>", "tensor<128x512xbf16>"
    kernel = root / "dense.core.mlir"
    kernel.write_text(f"""module {{ func.func @stage(%q:{q}, %k:{kv}, %v:{kv}) -> {q} {{
      %r = ftlpu.kernel.attention_core %q, %k, %v {{config = {{head_dim = 512:i64,
        query_heads = 2:i64, kv_heads = 1:i64, seq_len = 128:i64, kv_seq_len = 128:i64,
        actual_kv_len = 128:i64, position_offset = 0:i64}}}}
        : ({q},{kv},{kv}) -> {q}
      return %r : {q}
    }} }}""")
    args = ["--target-config", target, "--require-resolved-handoffs"]
    plan, split, one = (root / ("dense." + s + ".mlir") for s in ("plan", "split", "one"))
    run(opt, "ftlpu-kernel-to-plan", kernel, plan, *args)
    saved = plan.read_text()
    assert "ftlpu.plan.dense_attention_resources" in saved and "base_row" not in saved
    for role, words in (("query", 256), ("key", 1024), ("value", 256), ("score", 1024)):
        port = re.search(rf'{role} = [{{]([^}}]+)[}}]', saved)
        assert port and f"words = {words} : i64" in port[1]
    run(opt, "ftlpu-plan-to-tensor", plan, split, "--kernel-input", kernel, *args)
    run(opt, "ftlpu-kernel-to-tensor", kernel, one, *args)
    assert split.read_bytes().strip() == one.read_bytes().strip()
    wrong = root / "dense.wrong.mlir"
    wrong.write_text(saved.replace("reduction_split = 8 :", "reduction_split = 7 :", 1))
    run(opt, "ftlpu-plan-to-tensor", wrong, split, "--kernel-input", kernel, *args,
        reject="saved dense attention port geometry conflicts")


def linear_and_conv_ports(opt, root, target):
    projection = root / "linear.kernel.mlir"
    projection.write_text("""module {
      func.func @linear(%x: tensor<32x64xbf16>, %w: tensor<64x64xi8>) -> tensor<32x64xbf16> {
        %y = "ftlpu.kernel.matmul"(%x, %w) {k = 64 : i64, m = 32 : i64, n = 64 : i64,
          unit = "MXM", rhs_scale = 1.0 : f32} : (tensor<32x64xbf16>, tensor<64x64xi8>) -> tensor<32x64xbf16>
        return %y : tensor<32x64xbf16>
      }
    }""")
    conv = Path(__file__).parent / "Inputs" / "depthwise_conv1d_kernel4.kernel.mlir"
    for name, kernel, resource, role, bad in [
        ("linear", projection, "projection_ports", "weight", "saved projection port geometry"),
        ("conv", conv, "depthwise_resources", "padded", "saved Conv1D port geometry"),
    ]:
        flags = ["--target-config", target, "--mxm-execution", "ws"]
        plan, split, one = (root / (name + suffix) for suffix in (".plan.mlir", ".tensor.mlir", ".one.mlir"))
        run(opt, "ftlpu-kernel-to-plan", kernel, plan, *flags)
        source = plan.read_text()
        assert f"ftlpu.plan.{resource} =" in source and "base_row" not in source
        run(opt, "ftlpu-plan-to-tensor", plan, split, "--kernel-input", kernel, *flags)
        run(opt, "ftlpu-kernel-to-tensor", kernel, one, *flags)
        assert split.read_bytes().strip() == one.read_bytes().strip()
        invalid = root / (name + ".invalid.mlir")
        changed, count = re.subn(rf'({role} = [{{][^}}]+?words = )\d+', r'\g<1>999', source, count=1)
        assert count == 1
        invalid.write_text(changed)
        run(opt, "ftlpu-plan-to-tensor", invalid, split, "--kernel-input", kernel, *flags, reject=bad)


def ffn_weight_ports(opt, root, target):
    fixture = Path(__file__).resolve().parents[1] / "examples/w8a16_ffn/ffn_32x64x128x64_bf16.stablehlo.mlir"
    for label, rows, mode, config, layout in [
        ("multi_ws", 32, "ws", [], "w8a16_mxm_weight_replicated"),
        ("single_ws", 32, "ws", ["--target-config", target], "w8a16_mxm_weight_wave_striped"),
        ("single_is", 1, "is", ["--target-config", target], "w8a16_is_weight"),
    ]:
        folder = root / label
        folder.mkdir()
        flags = ["--mxm-execution", mode, *config]
        source = folder / "ffn.stablehlo.mlir"
        source.write_text(fixture.read_text().replace("tensor<32x", f"tensor<{rows}x"))
        kernel, plan, physical, one = (folder / name for name in ("kernel.mlir", "plan.mlir", "physical.mlir", "one.mlir"))
        run(opt, "ftlpu-stablehlo-to-kernel", source, kernel, *flags)
        run(opt, "ftlpu-kernel-to-plan", kernel, plan, *flags)
        ir = plan.read_text()
        for role in ("gate_weight", "up_weight", "down_weight"):
            entry = re.search(rf"{role} = \{{([^}}]+)\}}", ir)
            expected = "w8a16_mxm_weight_wave_striped" if role == "down_weight" and mode == "ws" else layout
            assert entry and f'kind = "{expected}"' in entry[1] and "words =" in entry[1], (label, role)
        run(opt, "ftlpu-plan-to-tensor", plan, physical, "--kernel-input", kernel, *flags)
        run(opt, "ftlpu-kernel-to-tensor", kernel, one, *flags)
        assert physical.read_bytes().rstrip() == one.read_bytes().rstrip(), label


def gdn_scan_and_weighted_product(opt, root):
    scan = """func.func @scan(%x: tensor<32x16xf32>) -> tensor<32x16xf32>
      attributes {ftlpu.vector_bf16_spill = true} {
      %y = ftlpu.kernel.vector_alu %x, %x {kind = "cumsum_rows", use_immediate = true,
        immediate = 0.0 : f32, reduce = false} : (tensor<32x16xf32>, tensor<32x16xf32>) -> tensor<32x16xf32>
      return %y : tensor<32x16xf32>
    }"""
    product = """func.func @product(%k: tensor<32x64xbf16>, %r: tensor<64x32xbf16>,
      %d: tensor<64x64xf32>) -> tensor<64x64xf32> {
      %a = ftlpu.kernel.vector_alu %k, %r {kind = "head_last_row_scale_transpose", use_immediate = false,
        immediate = 0.0 : f32, reduce = false} : (tensor<32x64xbf16>, tensor<64x32xbf16>) -> tensor<64x32xbf16>
      %s = ftlpu.kernel.vector_alu %a, %d {kind = "head_cross_product", use_immediate = false,
        immediate = 0.0 : f32, reduce = false} : (tensor<64x32xbf16>, tensor<64x64xf32>) -> tensor<64x64xf32>
      return %s : tensor<64x64xf32>
    }"""
    for name, body in (("scan", scan), ("product", product)):
        folder = root / name
        folder.mkdir()
        kernel, plan, split, one = (folder / (s + ".mlir") for s in ("kernel", "plan", "split", "one"))
        kernel.write_text("module attributes {ftlpu.sxm_wide = true, ftlpu.vector_fp32_ingress = true} {\n" + body + "\n}")
        strict = "--require-resolved-handoffs"
        run(opt, "ftlpu-kernel-to-plan", kernel, plan, strict)
        symbolic = plan.read_text()
        assert "base_row" not in symbolic
        if name == "product":
            assert 'kind = "sr_forward"' in symbolic and 'destination = "mxm_activation"' in symbolic
            assert 'kind = "token_partition_east_first_planar"' in symbolic
            assert 'columns = array<i64: 0, 1>' in symbolic
            changed = symbolic.replace('columns = array<i64: 0, 1>', 'columns = array<i64: 0>', 1)
            diagnostic = "saved VXM chain stages conflict"
        else:
            assert 'ftlpu.plan.vector_ports' in symbolic and 'kind = "fp32_quad_planar"' in symbolic
            changed = symbolic.replace('words = 32 : i64', 'words = 31 : i64', 1)
            diagnostic = "saved VXM port geometry"
        assert changed != symbolic
        run(opt, "ftlpu-plan-to-tensor", plan, split, "--kernel-input", kernel, strict)
        run(opt, "ftlpu-kernel-to-tensor", kernel, one, strict)
        assert split.read_bytes().rstrip() == one.read_bytes().rstrip()
        run(opt, "ftlpu-tensor-to-schedule", split, folder / "schedule.mlir")
        invalid = folder / "invalid.mlir"
        invalid.write_text(changed)
        run(opt, "ftlpu-plan-to-tensor", invalid, split, "--kernel-input", kernel, strict, reject=diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for argument in ("opt", "kernel"):
        parser.add_argument("--" + argument, required=True, type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        test(args.opt.resolve(), args.kernel.resolve(), Path(directory))
        fixed_ports(args.opt.resolve(), Path(directory))
        native_vector_stages(args.opt.resolve(), Path(directory))
        gdn_scan_and_weighted_product(args.opt.resolve(), Path(directory))
        if args.target:
            native_flash_stages(args.opt.resolve(), Path(directory), args.target.resolve())
            bf16_row_max_ports(args.opt.resolve(), Path(directory), args.target.resolve())
            dense_core_ports(args.opt.resolve(), Path(directory), args.target.resolve())
            linear_and_conv_ports(args.opt.resolve(), Path(directory), args.target.resolve())
            ffn_weight_ports(args.opt.resolve(), Path(directory), args.target.resolve())
