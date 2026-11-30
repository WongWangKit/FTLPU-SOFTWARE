"""Check per-request Engram history and indexed C2C ingress at a real layer binding."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from prepare_deepseek_v41_engram_lookup import hash_reference


def hash_requests(lookup, runtime, out, ids, positions, steps):
    cfg = np.fromstring((lookup / 'hash_config.txt').read_text(), dtype=np.int64, sep=' ')
    vocab, _, pad, heads, ngram = cfg[:5]
    ends = 5 + ngram + heads * (ngram - 1)
    token_map = cfg[ends:]
    assert len(token_map) == vocab
    multipliers = cfg[5:5 + ngram]
    primes = cfg[5 + ngram:ends].reshape(ngram - 1, heads)
    device_ids, expected_ids = [], []
    for request, pos in enumerate(positions):
        folder = out / 'requests' / str(request)
        folder.mkdir(parents=True, exist_ok=True)
        tokens = ids[:pos + steps]
        np.savetxt(folder / 'tokens.txt', tokens, fmt='%d')
        ref = hash_reference(tokens, token_map, token_map[pad], multipliers, primes)
        # --prefill seeds one independent C++ history then appends one token per call.
        result = subprocess.run([runtime / 'ftlpu_engram_hash.exe', lookup / 'hash_config.txt',
                                 folder / 'tokens.txt', folder / 'rows.bin', '--prefill', str(pos)],
                                capture_output=True, text=True, check=True)
        got = np.fromfile(folder / 'rows.bin', '<u8').reshape(ref.shape)
        np.testing.assert_array_equal(got, ref)
        hist = re.search(r'chunked_match=1 history=([-\d,]+)', result.stdout)
        assert hist is not None, result.stdout
        np.testing.assert_array_equal([int(v) for v in hist[1].strip(',').split(',')],
                                      token_map[tokens[-(ngram - 1):]])
        device_ids.append(got[pos:])
        expected_ids.append(ref[pos:])
    collected = np.stack(expected_ids, axis=1)
    flattened = hash_reference(ids[positions], token_map, token_map[pad], multipliers, primes)
    crossed = int(np.count_nonzero(flattened != collected[0]))
    assert crossed > 0, 'Inputs cannot distinguish a batch of requests from a single sequence'
    return np.stack(device_ids, axis=1), collected, crossed


def prepare_forked_lookup(lookup, runtime, out, position, previous):
    """Prepare the indexed ingress for B32 requests forked from one S32 prompt."""
    prompt = np.loadtxt(lookup / 'token_ids.txt', dtype=np.int64)
    period = next(i for i in range(2, len(prompt)-4) if np.array_equal(prompt[i:i+4], prompt[1:5]))
    tokens = np.r_[prompt[0], np.resize(prompt[1:period], position)]
    np.testing.assert_array_equal(tokens[:len(prompt)], prompt)
    # Seed each request at the same S32 prefix, then append individual tokens
    # using the runtime's persistent n-gram history.
    steps = position + 1 - len(prompt)
    ids, reference, _ = hash_requests(lookup, runtime, out, tokens, np.full(32, len(prompt)), steps)
    if steps > 1:
        previous_ids = np.fromfile(previous / 'lookup/ids.bin', '<u8').reshape(32, 24)
        np.testing.assert_array_equal(ids[-2], previous_ids)
    original = np.fromfile(lookup / 'hash.expected.u64.bin', '<u8')
    rows = np.fromfile(lookup / 'lookup.expected.bf16.bin', '<u2').reshape(len(original), 256)
    embeddings = dict(zip(original.tolist(), rows))
    ids[-1].astype('<u8').tofile(out / 'ids.bin')
    np.stack([embeddings[int(key)] for key in reference[-1].flat]).tofile(out / 'lookup.expected.bf16.bin')
    magic, geometry, _, row_file, payload_file = (lookup / 'table_input.txt').read_text().splitlines()
    base, count, width, stride = map(int, geometry.split())
    assert magic == 'BF16_ROW_TABLE_V1' and width == 256 and stride == 2 * width
    manifest = ['BF16_ROW_TABLE_INDEXED_V1', f'{geometry} {base + count * stride}',
                str(out / 'ids.bin'), str(lookup / row_file), str(lookup / payload_file)]
    (out / 'table_input.txt').write_text('\n'.join(manifest) + '\n')
    return out


def run_ingress(program, binding, runtime, lookup, out, ids, expected_ids, embeddings):
    out.mkdir(parents=True, exist_ok=True)
    magic, geometry, _, row_file, payload_file = (lookup / 'table_input.txt').read_text().splitlines()
    base, count, width, stride = map(int, geometry.split())
    assert magic == 'BF16_ROW_TABLE_V1' and width == 256 and stride == 2 * width
    ids.astype('<u8').tofile(out / 'ids.bin')
    expected = np.stack([embeddings[int(k)] for k in expected_ids.flat])
    expected.tofile(out / 'expected.bin')
    manifest = ['BF16_ROW_TABLE_INDEXED_V1', f'{geometry} {base + count * stride}',
                str(out / 'ids.bin'), str(lookup / row_file), str(lookup / payload_file)]
    (out / 'table.txt').write_text('\n'.join(manifest) + '\n')
    with (out / 'execution.log').open('w') as log:
        subprocess.run([runtime / 'row_table_compiled_binding_test.exe', program, str(binding),
                        out / 'table.txt', out / 'expected.bin', out], stdout=log, stderr=subprocess.STDOUT, check=True)
    actual = out / 'table'
    with (out / 'export.log').open('w') as log:
        subprocess.run([runtime / 'ftlpu_icu_program_export.exe', actual / 'runtime.ftlpu',
                        actual / 'runtime_icu_programs', '--pre-execution-dir', actual / 'pre_execution'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out / 'timing.csv').open(newline='') as src:
        timing = next(row for row in csv.DictReader(src) if row['mode'] == 'table')
    assert int(timing['table_rows']) == ids.size
    with (actual / 'runtime.pipeline.csv').open(newline='') as src:
        resources = set()
        indexed_sides = set()
        transfer_cycles = {'C2C.TableLookup': 0, 'C2C.HostOutput': 0}
        for row in csv.DictReader(src):
            name = row['resource']
            resources.add(name)
            if name in ('C2C.E.DMA', 'C2C.W.DMA') and f'index_ddr={base + count * stride} ' in row['detail']:
                indexed_sides.add(name)
            if name in transfer_cycles:
                count = int(row['inner_count']) * int(row['outer_count']) - int(row['skip_first'])
                transfer_cycles[name] += count * (int(row['end']) - int(row['start']))
    assert 'C2C.TableLookup' in resources and not any(s.startswith(('MXM.', 'VXM.')) for s in resources)
    assert indexed_sides and transfer_cycles['C2C.TableLookup'] == int(timing['ingress_cycles'])
    assert (actual / 'runtime_icu_programs/index.csv').is_file()
    return dict(lookup_rows=ids.size, unique_rows=len(np.unique(ids)), matched_bytes=expected.nbytes,
                ingress_cycles=int(timing['ingress_cycles']), physical_bytes=int(timing['physical_bytes']),
                diagnostic_readback_cycles=transfer_cycles['C2C.HostOutput'],
                mxm_issues=0, vxm_issues=0, runtime_pipeline=str(actual / 'runtime.pipeline.csv'),
                runtime_icu_index=str(actual / 'runtime_icu_programs/index.csv'))


def main():
    repo = Path(__file__).resolve().parents[2]
    results = repo / 'results'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', type=Path, default=repo / 'tmp/build-engram-index/runtime')
    parser.add_argument('--lookup-dir', type=Path, default=results / 'deepseek_v41_flash_layer1_engram_prefill/host_lookup')
    parser.add_argument('--layer-program-dir', type=Path, default=results / 'deepseek_v41_flash_layer1_pre_moe_prefill')
    parser.add_argument('--compiler', type=Path, default=repo / 'tmp/build-encoder-127x/compiler/ftlpu-compile-b32.exe')
    parser.add_argument('--binding-program', type=Path, help='Use the raw-macro program already built from the specified layer kernel')
    parser.add_argument('--output-dir', type=Path, default=results / 'deepseek_v41_flash_layer1_pre_moe_decode_b32/engram_lookup')
    args = parser.parse_args()
    runtime, lookup, layer, out = (p.resolve() for p in (args.runtime_dir, args.lookup_dir, args.layer_program_dir, args.output_dir))
    out.mkdir(parents=True, exist_ok=True)
    batch, steps = 32, 3
    report = dict(status='running', scope='Engram incremental host hash and indexed device lookup',
                  batch=batch, q_len=1, steps=[], command=[sys.executable, *sys.argv],
                  precision='checkpoint embeddings decoded offline to BF16; exact BF16 word comparison',
                  persistent_state='one C++ EngramHashState per request, three compressed tokens of history',
                  measurement='C2C ingress only; the comparison upload and diagnostic readback are excluded')
    summary = out / 'summary.json'
    def publish():
        tmp = summary.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n')
        tmp.replace(summary)
    publish()
    try:
        seed = json.loads((layer / 'summary.json').read_text())
        metadata = json.loads((lookup / 'hash_metadata.json').read_text())
        assert seed['layer']==metadata['layer'] and seed['raw_macro'] and seed['status']=='passed'
        table_dir = lookup / 'table_bf16'
        provenance = json.loads((table_dir / 'provenance.json').read_text())
        assert provenance['source']['revision']==metadata['revision'] and provenance['source']['layer']==metadata['layer']
        for directory, hashes in [(lookup,metadata['fixture_sha256']), (table_dir,provenance['sha256'])]:
            for name, digest in hashes.items():
                assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest, name
        report.update(model=metadata['model'], layer=metadata['layer'], revision=metadata['revision'],
                      table_rows=provenance['table_rows'], fixture_resident_rows=provenance['fixture_resident_rows'])
        model_dir=args.binding_program.resolve().parent if args.binding_program else layer
        model = (model_dir / 'kernel.mlir').read_text()
        args_line = re.search(r'func.func\s+@\w+\((.*?)\)\s*->', model, re.S)
        names = re.findall(r'%(\w+)\s*:\s*tensor<', args_line[1])
        index = names.index('lookup')
        if args.binding_program:
            program = args.binding_program.resolve()
        else:
            build = out / 'binding_plan'
            build.mkdir(exist_ok=True)
            program = build / 'program.ftlpu'
            isolated, count = re.subn(r'ftlpu\.artifact_directory\s*=\s*"[^"]+"',
                                      lambda _: f'ftlpu.artifact_directory="{build.as_posix()}"', model)
            if count != 1:
                raise ValueError('Expected one compiler artifact directory in the source graph')
            (build / 'kernel.mlir').write_text(isolated)
            command = [args.compiler.resolve(), '--input', build / 'kernel.mlir', '--input-stage', 'kernel',
                       '--target-config', layer / 'target_config.json', '--icu-compression', 'raw-macro',
                       '--mxm-execution', 'ws', '--output', program]
            with (build / 'compile.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        graph = json.loads((program.parent / 'graph_plan.json').read_text())
        binding, = (s for s in graph['input_sources'] if s['logical_argument'] == index)
        assert binding['source_contiguous'] and binding['source_offset'] == 0 and binding['shape'] == [batch, 6144]
        report.update(real_compiled_binding=binding['binding_index'], program_sha256=hashlib.sha256(program.read_bytes()).hexdigest())
        prompt = np.loadtxt(lookup / 'token_ids.txt', dtype=np.int64)
        # The imported real-weight table contains the n-grams of this repeating
        # sentence. Shuffle different prefix lengths across adjacent batch lanes.
        period = next(i for i in range(2, len(prompt)-4) if np.array_equal(prompt[i:i+4], prompt[1:5]))
        positions = 3 + np.random.default_rng(411125).permutation(batch)
        ids = np.r_[prompt[0], np.resize(prompt[1:period], int(positions.max()) + steps)]
        report['initial_positions'] = positions.tolist()
        actual, gold, crossed = hash_requests(lookup, runtime, out, ids, positions, steps)
        assert actual.shape == (steps, batch, 24)
        report['step1_cross_request_control_mismatches'] = crossed
        original = np.fromfile(lookup / 'hash.expected.u64.bin', '<u8')
        reference = np.fromfile(lookup / 'lookup.expected.bf16.bin', '<u2').reshape(len(original), 256)
        embeddings = dict(zip(original.tolist(), reference))
        assert len(np.unique(gold[0], axis=0)) > 1
        for step in range(steps):
            metrics = run_ingress(program, binding['binding_index'], runtime, lookup, out / f'step{step+1}',
                                  actual[step], gold[step], embeddings)
            report['steps'].append(dict(step=step+1, **metrics))
            publish()
        report.update(status='passed', checked_requests=batch, checked_hash_indices=actual.size,
                      matched_bytes=sum(s['matched_bytes'] for s in report['steps']))
    except Exception as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        publish()


if __name__ == '__main__':
    main()
