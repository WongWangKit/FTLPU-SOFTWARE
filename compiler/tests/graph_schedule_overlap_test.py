"""Compare the public graph schedule with serialized raw-macro execution."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from activation_batch_matmul_test import LogicalGraph, batch_matmul, bf16, compile_graph, run
from deepseek_v41_qkv_norm_test import trace_times

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from analyze_runtime_pipeline import duration, intersect, merge, trace_series


def vector(graph, name, lhs, rhs, kind):
    ty = graph.type(lhs.shape, 'bf16')
    source = f'''module {{ func.func @stage(%x: {ty}, %y: {ty}) -> {ty} {{
      %result = ftlpu.kernel.vector_alu %x, %y {{kind="{kind}", reduce=false,
        use_immediate=false, immediate=0.0:f32}} : ({ty}, {ty}) -> {ty}
      return %result : {ty} }} }}'''
    return graph.run(name, source, [(lhs, 'bf16'), (rhs, 'bf16')], [(lhs.shape, 'bf16')])[0]


def fixture(case, seed):
    rng = np.random.default_rng(seed)
    graph = LogicalGraph()

    def operand(shape):
        # Small integral inputs and power-of-two products are exactly representable.
        # This makes any timing-dependent data corruption visible bit for bit.
        return bf16(rng.integers(-2, 3, shape).astype('f4') / 4)

    if case == 'head_sum':
        # The two heads use FP32 storage holding exact BF16 inputs, then
        # accumulate to FP32. This native kernel only issues SXM/MXM.
        a, b = operand((2, 32, 32)), operand((2, 32, 32))
        ty = graph.type((64, 32), 'f32')
        gemm = f'''module {{ func.func @stage(%a: {ty}, %b: {ty}) -> {ty} {{
          %p = ftlpu.kernel.vector_alu %a, %b {{kind="head_matmul", mxm_precision="bf16",
            use_immediate=false, immediate=0.0:f32, reduce=false}} : ({ty}, {ty}) -> {ty}
          return %p : {ty} }} }}'''
        product = graph.run('matrix', gemm, [(v.reshape(64, 32), 'f32') for v in (a, b)],
                            [((64, 32), 'f32')])[0]
        # The independent VXM branch consumes one BF16 vector per row and
        # writes its sole FP32 result after the last row. All arithmetic VXM
        # cycles in this graph can therefore be attributed to this reduction.
        x = operand((128, 32))
        source_ty, result_ty = graph.type(x.shape, 'bf16'), graph.type((1, 32), 'f32')
        reduction = f'''module {{ func.func @stage(%x: {source_ty}) -> {result_ty} {{
          %s = ftlpu.kernel.vector_alu %x, %x {{kind="multiply", use_immediate=true,
            immediate=1.0:f32, reduce=true, reduction_axis=0:i64, reduction_kind="add"}}
            : ({source_ty}, {source_ty}) -> {result_ty}
          return %s : {result_ty} }} }}'''
        summed = graph.run('axis_sum', reduction, [(x, 'bf16')], [((1, 32), 'f32')])[0]
        return graph, [product, summed], [(a @ b).reshape(64, 32), x.sum(0, keepdims=True)]

    if case == 'linear':
        a = operand((32, 256))
        w = rng.integers(-2, 3, (64, 256), dtype='i1')
        product = graph.project('a', a, w, .125)
        expected = bf16((a @ w.T.astype('f4')) * .125)
        operation = 'add'
    elif case == 'batched':
        a, w = operand((2, 16, 64)), operand((2, 64, 96))
        product = batch_matmul(graph, 'b', a, w)
        product = product.reshape(32, 96)
        expected = bf16((a @ w).reshape(32, 96))
        operation = 'multiply'
    else:
        a, w = operand((2, 32, 96)), operand((2, 32, 96))
        expected = bf16((a @ w.transpose(0, 2, 1)).reshape(64, 32))
        operation = 'subtract'
    # The middle branch is independent. Its successor must wait for both
    # the vector result and the matrix result, even when overlap is enabled.
    x, y = operand(expected.shape), operand(expected.shape)
    parallel = vector(graph, 'c', x, y, operation)
    if case == 'transposed':
        # Independent operand preparation can start under the long vector
        # branch even if the matrix arithmetic shares some of its SR ports.
        product = batch_matmul(graph, 'u', a, w, transpose=True).reshape(64, 32)
    ref = bf16({'add': np.add, 'subtract': np.subtract, 'multiply': np.multiply}[operation](x, y))
    joined = vector(graph, 'd', product, parallel, 'add')
    return graph, [product, parallel, joined], [expected, ref, bf16(expected + ref)]


def execute(graph, outputs, expected, build, target, directory, policy):
    attrs = ['ftlpu.projection_vector_overlap = false', 'ftlpu.projection_conv_overlap = false']
    if policy != 'default':
        attrs.append('ftlpu.graph_schedule_overlap = ' + ('true' if policy == 'on' else 'false'))
    exe, env, binary = compile_graph(graph, outputs, directory, build, target, module_attrs=attrs)
    trace = directory / 'runtime.pipeline.csv'
    run([exe('runtime', 'compiled_stage_file_runner'), binary, directory / 'inputs.txt',
         directory / 'actual', trace], directory / 'execution.log', env)
    run([exe('runtime', 'ftlpu_icu_program_export'), directory / 'actual.runtime.ftlpu',
         directory / 'runtime_icu_programs', '--pre-execution-dir', directory / 'actual.pre_execution',
         '--compute-imem-segments'], directory / 'export.log', env)
    return inspect_result(outputs, expected, directory, policy)


def inspect_result(outputs, expected, directory, policy):
    trace = directory / 'runtime.pipeline.csv'
    hashes = []
    for i, reference in enumerate(expected):
        raw = (directory / f'actual.{i}.bin').read_bytes()
        if outputs[i].dtype == 'f32':
            actual = np.frombuffer(raw, '<f4').reshape(reference.shape)
        else:
            actual = (np.frombuffer(raw, '<u2').astype('u4') << 16).view('f4').reshape(reference.shape)
        np.testing.assert_array_equal(actual, reference)
        hashes.append(hashlib.sha256(raw).hexdigest())
    stats = dict(re.findall(r'(\w+)=(\d+)', (directory / 'execution.log').read_text().splitlines()[-1]))
    if stats.get('host_operations') != '0':
        raise AssertionError(f'unexpected host execution: {stats}')
    plan = json.loads((directory / 'graph_plan.json').read_text())
    physical = plan['physical_schedule']
    assert physical['enabled'] == (policy != 'off'), physical
    tracks = trace_series(trace)
    mxm = merge(span for name, spans in tracks.items() if name.startswith('MXM.') and name.endswith('.Compute')
                for span in spans)
    vxm = merge(span for name, spans in tracks.items() if name.startswith('VXM.C') for span in spans)
    assert mxm and vxm, 'runtime trace did not include arithmetic on both functional units'
    return dict(cycles=int(stats['cycles']), timing=trace_times(trace),
                page_wait_cycles=int(stats['weight_page_runtime_wait_cycles']),
                mxm_arithmetic_cycles=duration(mxm), vxm_arithmetic_cycles=duration(vxm),
                mxm_vxm_joint_issue_cycles=duration(intersect(mxm, vxm)),
                issue_track_sha256=hashlib.sha256(json.dumps(tracks, sort_keys=True).encode()).hexdigest(),
                output_sha256=hashes, physical_schedule=physical)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    directory = args.output_dir.resolve()
    report = {}
    for case, seed in [('linear', 2401), ('batched', 2402), ('transposed', 2403), ('head_sum', 2404)]:
        graph, outputs, expected = fixture(case, seed)
        records = {}
        for policy in ('off', 'on', 'default'):
            if policy == 'default':
                for index, node in enumerate(graph.nodes):
                    node['name'] = 'renamed_' + str(index)
            records[policy] = execute(graph, outputs, expected, args.build_dir.resolve(),
                                      args.target_config.resolve(), directory / case / policy, policy)
        assert records['on']['output_sha256'] == records['off']['output_sha256'] == records['default']['output_sha256']
        assert records['on']['cycles'] == records['default']['cycles'], records
        assert records['on']['physical_schedule'] == records['default']['physical_schedule'], records
        assert records['on']['issue_track_sha256'] == records['default']['issue_track_sha256'], records
        cold = [records[o]['timing']['cold_cycles_through_compute'] for o in ('on', 'off')]
        if case == 'linear':
            # Dynamic paging may fence an entire region on this target.
            assert cold[0] <= cold[1], records
        else:
            assert cold[0] < cold[1], records
        if case == 'head_sum':
            assert records['off']['mxm_vxm_joint_issue_cycles'] == 0, records
            assert records['on']['mxm_vxm_joint_issue_cycles'] > 0, records
            for key in ('mxm_arithmetic_cycles', 'vxm_arithmetic_cycles'):
                assert records['on'][key] == records['off'][key], records
        report[case] = records
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
