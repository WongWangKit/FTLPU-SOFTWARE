"""Check saved SWA decode handoffs and reject a FIFO read on the wrong side."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile


def check(plan, batch):
    queries = re.findall(
        r'layout = "token_partition_east_first_planar"[^\n>]*producer = "swa\.query_pair(\d+)"', plan)
    assert sorted(map(int, queries)) == list(range(0, batch, 2)), queries
    captures = list(re.finditer(
        r'consumer = "context_inverse_rope\.[^"]+\.x\d+"[^\n]*?contract = "([^"]+)"', plan))
    ports = Counter(m[1] for m in captures)
    # Two words in the rotary tail of every 512-wide head. One FIFO
    # frame consumes 32 heads of a request with one common position.
    assert ports == {f'read_fifo_{side}_words': batch * 2 for side in ('east', 'west')}, ports
    return captures[0], dict(ports)


def reject_wrong_side(args, plan, match):
    other = 'read_fifo_east_words' if match[1] == 'read_fifo_west_words' else 'read_fifo_west_words'
    bad = plan[:match.start(1)] + other + plan[match.end(1):]
    with tempfile.TemporaryDirectory(dir=args.result) as root:
        path = Path(root) / 'wrong_side.mlir'
        path.write_text(bad, encoding='utf-8')
        run = subprocess.run([args.compiler, '--input', args.result / 'kernel.mlir',
                              '--input-stage', 'kernel', '--target-config', args.target_config,
                              '--input-plan', path, '--require-resolved-handoffs',
                              '--icu-compression', 'raw-macro', '--emit-device-tasks',
                              '--output', Path(root) / 'tasks' / 'manifest.json'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        assert run.returncode and b'partitioned FIFO capture reads a row on the opposite hemisphere' in run.stdout, (
            run.returncode, run.stdout[:400])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, default=Path(
        'results/deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json'))
    args = parser.parse_args()
    batch = json.loads((args.result / 'summary.json').read_text())['batch']
    plan = (args.result / 'symbolic.plan.mlir').read_text(encoding='utf-8')
    edge, ports = check(plan, batch)
    reject_wrong_side(args, plan, edge)
    print(json.dumps(dict(batch=batch, direct_captures=ports, rejected_wrong_side=True)))
