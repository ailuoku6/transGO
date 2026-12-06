"""Expanded real-position validation of the promising GPU linear graph."""
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.acceleration_bench import load_fixture
from benchmarks.acceleration_variants import CoreMLPredictor, compare_outputs, export_variant
from benchmarks.throughput import positions


def main():
    torch.set_num_threads(2)
    model, config, *_, report = load_fixture()
    files = sorted(Path('runs/transfer-19x19/replay').glob('*.sgf'), key=lambda p: p.stat().st_size, reverse=True)[:8]
    boards = []
    for path in files:
        game, _ = positions(config, path)
        boards.extend(game)
    samples = np.stack([b.features() for b in boards])
    legal = np.asarray([b.legal_mask() for b in boards], bool)
    with torch.inference_mode():
        # Independent CPU reference, small batches to bound memory.
        parts = [model(torch.from_numpy(samples[i:i+4])) for i in range(0, len(samples), 4)]
        reference = {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}
    engine = CoreMLPredictor({n: export_variant(model, n, 'linear') for n in (1, 8, 16, 32, 64)}, 'gpu')
    baseline = CoreMLPredictor({n: export_variant(model, n, 'channel') for n in (1, 8, 16, 32, 64)}, 'gpu')
    report.update(sgfs=[str(p) for p in files], samples=len(samples), records=[], completed=False)
    for count in (1, 8, 16, 32, 64, 80, 128, 193):
        # Small buckets must see all fixture positions, not only the opening.
        for offset in range(0, len(samples), count):
            indices = (np.arange(count) + offset) % len(samples)
            actual = engine.predict(samples[indices])
            old = baseline.predict(samples[indices])
            expected = {k: v[indices] for k, v in reference.items()}
            row = {'count': count, 'offset': offset,
                   'fp32': compare_outputs(actual, expected, legal[indices]),
                   'baseline_fp32': compare_outputs(old, expected, legal[indices]),
                   'relative_baseline': compare_outputs(actual, old, legal[indices])}
            report['records'].append(row)
    report['completed'] = True
    report['all_passed'] = all(r['relative_baseline']['passed'] for r in report['records'])
    report['all_fp32_passed'] = all(r['fp32']['passed'] for r in report['records'])
    Path('.feature_memo/19路训练推理吞吐优化/four-gpu-expanded.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if not report['all_passed']:
        raise SystemExit('expanded GPU numerical check failed')


if __name__ == '__main__':
    main()
