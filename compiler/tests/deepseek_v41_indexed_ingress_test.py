"""Exercise compiled layer1 input placement with host-planned and indexed DMA."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding', type=int, default=2)
    for option in ('build-dir', 'program', 'lookup-dir', 'output-dir'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    lookup = args.lookup_dir.resolve()
    manifest = lookup/'table_input.txt'
    magic, geometry, ids, rows, payload = manifest.read_text().splitlines()
    assert magic == 'BF16_ROW_TABLE_V1'
    base, row_count, elements, stride = map(int, geometry.split())
    assert elements == 256 and stride == 512
    # Test DDR allocation immediately following the immutable table.
    index_base = base + row_count * stride
    runner = args.build_dir.resolve()/'runtime/row_table_compiled_binding_test.exe'
    exporter = args.build_dir.resolve()/'runtime/ftlpu_icu_program_export.exe'
    reference = lookup/'lookup.expected.bf16.bin'
    index_file = lookup/ids
    records = {}
    for mode in ('absolute', 'indexed', 'reordered'):
        case = out/mode
        case.mkdir(exist_ok=True)
        config, gold = manifest, reference
        if mode != 'absolute':
            selected = index_file
            if mode == 'reordered':
                def reverse_rows(source, size, target):
                    data = source.read_bytes()
                    assert len(data) % size == 0
                    target.write_bytes(b''.join(data[i:i+size] for i in range(len(data)-size,-1,-size)))
                selected = case/'ids.u64.bin'
                gold = case/'gold.bf16.bin'
                reverse_rows(index_file, 8, selected)
                reverse_rows(reference, stride, gold)
            config = case/'table_input.txt'
            config.write_text('\n'.join(['BF16_ROW_TABLE_INDEXED_V1', f'{geometry} {index_base}',
                str(selected), str(lookup/rows), str(lookup/payload)])+'\n')
        subprocess.run([runner, args.program.resolve(), str(args.binding), config, gold, case], check=True)
        with (case/'timing.csv').open() as f:
            timing = next(r for r in csv.DictReader(f) if r['mode']=='table')
        table_dir = case/'table'
        programs = sorted((table_dir/'pre_execution').glob('*.ftlpu'))
        assert programs
        records[mode] = dict(timing=timing, exact_output_bytes=gold.stat().st_size,
            pre_execution_hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in programs])
        if mode == 'indexed':
            subprocess.run([exporter, table_dir/'runtime.ftlpu', table_dir/'runtime_icu_programs',
                '--pre-execution-dir', table_dir/'pre_execution'], check=True)
    assert records['indexed']['pre_execution_hashes'] == records['reordered']['pre_execution_hashes']
    (out/'summary.json').write_text(json.dumps(dict(status='passed', scope='compiled BF16 lookup ingress',
        program=str(args.program.resolve()), program_sha256=hashlib.sha256(args.program.read_bytes()).hexdigest(),
        binding=args.binding, index_bytes=index_file.stat().st_size//2,
        indexed_program_identical_after_reorder=True, runs=records),indent=2)+'\n')


if __name__ == '__main__':
    main()
