"""Paired spawned MCTS check for the frozen split-projection experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.throughput import init_worker, positions, search_job
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.inference import InferenceServer
from transformer_go.search import Evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    boards, sequences = positions(config, next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    baseline = CoreMLBackend(model, 64, layout='auto', adaptive=True, split_projections=False)
    baseline.prepare(19)
    packages = list(Path('runs/coreml').glob(f'ops-{baseline.fingerprint}-split_projections-*.mlpackage'))
    if not packages:
        raise RuntimeError('run operator_probe --batch 64 --modes split_projections first')
    package = max(packages, key=lambda p: p.stat().st_mtime)
    candidate = CoreMLBackend(model, 64, layout='auto', adaptive=True, split_projections=False)
    candidate.models = dict(baseline.models)
    candidate.models[19] = candidate.ct.models.MLModel(str(package), compute_units=candidate.ct.ComputeUnit.CPU_AND_NE)
    features = np.stack([boards[i % len(boards)].features() for i in range(128)])
    a, b = baseline.predict(features), candidate.predict(features)
    for key in OUTPUT_NAMES:
        np.testing.assert_array_equal(a[key], b[key])
    report = {'checkpoint_sha256': model_version(checkpoint), 'candidate_package': str(package),
              'note': 'Only the batch64 graph is replaced; smaller adaptive buckets keep the current graph.',
              'workers': 8, 'searches_per_round': 16, 'simulations': config.search.simulations, 'rounds': []}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = None
    for repeat in range(3):
        for name in (['baseline', 'candidate'] if repeat % 2 == 0 else ['candidate', 'baseline']):
            backend = baseline if name == 'baseline' else candidate
            backend._stats.clear()
            evaluator = Evaluator(model, torch.device('cpu'))
            evaluator.coreml, evaluator.backend = backend, 'coreml'
            context = multiprocessing.get_context('spawn')
            server = InferenceServer({'model': evaluator}, 8, context, 128, 2)
            started = time.perf_counter()
            with server, ProcessPoolExecutor(8, mp_context=context, initializer=init_worker,
                                             initargs=(server.channels, config.to_dict(), sequences)) as pool:
                games = list(pool.map(search_job, range(8)))
            elapsed = time.perf_counter() - started
            search_outputs = [(hashlib.sha256(np.asarray(row['policy'], dtype=np.float64).tobytes()).hexdigest(),
                               row['value'], row['simulations']) for game in games for row in game]
            if expected is None:
                expected = search_outputs
            row = {'round': repeat, 'mode': name, 'seconds': elapsed,
                   'identical_search': search_outputs == expected,
                   'search_outputs': search_outputs, 'inference': server.stats()}
            report['rounds'].append(row)
            destination.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({k: v for k, v in row.items() if k != 'search_outputs'}), flush=True)
            if not row['identical_search']:
                raise RuntimeError('MCTS outputs changed; do not adopt this operator rewrite')


if __name__ == '__main__':
    main()
