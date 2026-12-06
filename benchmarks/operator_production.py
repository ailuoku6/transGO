"""Check the production batch64 export against the previous cached graph."""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from benchmarks.throughput import positions
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    boards, _ = positions(config, next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    backends = {name: CoreMLBackend(model, 64, layout='auto', split_projections=split)
                for name, split in [('previous', False), ('production', True)]}
    for backend in backends.values():
        backend.prepare(19)
    report = {'checkpoint_sha256': model_version(checkpoint), 'comparisons': [], 'seconds': {name: [] for name in backends}}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for count in (1, 8, 16, 32, 64, 80, 128):
        features = np.stack([boards[i % len(boards)].features() for i in range(count)])
        outputs = {name: backend.predict(features) for name, backend in backends.items()}
        errors = {}
        for key in OUTPUT_NAMES:
            errors[key] = float(np.max(np.abs(outputs['previous'][key] - outputs['production'][key])))
            np.testing.assert_array_equal(outputs['previous'][key], outputs['production'][key])
        report['comparisons'].append({'positions': count, 'max_abs_errors': errors})
        destination.write_text(json.dumps(report, indent=2) + '\n')
    features = np.stack([boards[i % len(boards)].features() for i in range(64)])
    for backend in backends.values():
        for _ in range(3):
            backend.predict(features)
    for repeat in range(11):
        for name in (list(backends) if repeat % 2 else list(reversed(backends))):
            started = time.perf_counter()
            backends[name].predict(features)
            report['seconds'][name].append(time.perf_counter() - started)
    report['median_ms'] = {name: 1000 * statistics.median(values) for name, values in report['seconds'].items()}
    report['plan'] = backends['production'].compute_plan_report(19)
    assert report['plan']['split_projections']
    assert report['plan']['estimated_cost_weights'] is not None
    report['validation_passed'] = True
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
