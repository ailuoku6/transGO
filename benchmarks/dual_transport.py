"""Paired transport/head selection probe, then identical-budget MCTS ABBA."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import argparse
import multiprocessing
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from benchmarks.throughput import positions, init_worker, search_job
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import OUTPUT_NAMES
from transformer_go.coreml_dual import DualCoreMLBackend, SEARCH_OUTPUT_NAMES
from transformer_go.inference import InferenceServer
from transformer_go.search import Evaluator


class BorrowedEvaluator:
    """The benchmark owns/reuses the runtime across paired test rounds."""
    def __init__(self, evaluator):
        self.coreml = evaluator.coreml
        self.cache = evaluator.cache
        self.evaluate_arrays = evaluator.evaluate_arrays


def legacy_split(count, sizes, costs):
    def estimate(device, n):
        full, tail = divmod(n, sizes[-1])
        return full * costs[device][sizes[-1]] + (costs[device][next(s for s in sizes if s >= tail)] if tail else 0)
    candidates = {0, count}
    if count >= 16: candidates.update(range(8, count - 7, 8))
    return min(candidates, key=lambda n: (max(estimate('ane', n), estimate('gpu', count-n)),
                                         0 if n in (0, count) else 1, n))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search-only', action='store_true')
    parser.add_argument('--compare-scheduler', action='store_true')
    parser.add_argument('--compact-only', action='store_true')
    parser.add_argument('--candidate-wait-ms', type=float, default=2)
    parser.add_argument('--output', default='.feature_memo/19路训练推理吞吐优化/dual-transport.json')
    args = parser.parse_args()
    import transformer_go.coreml_dual as dual_module
    implementation = dual_module.choose_split
    current_split = lambda count, sizes, costs: implementation(count, sizes, costs, minimize_work=True)
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    before = {key: model_version(f'runs/transfer-19x19/{key}.pt') for key in ('initial', 'best', 'learner')}
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    boards, sequences = positions(config, next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    backend = DualCoreMLBackend(model, 64, layout='auto', adaptive=True)
    backend.prepare(19)
    initial_costs = deepcopy(backend._costs)
    report = {'checkpoint_sha256': before['initial'], 'predictions': [], 'search': [], 'completed': False}
    destination = Path(args.output)
    def publish(): destination.write_text(json.dumps(report, indent=2)+'\n')
    modes = {'pipe_full': (False, OUTPUT_NAMES), 'pipe_search': (False, SEARCH_OUTPUT_NAMES),
             'shared_full': (True, OUTPUT_NAMES), 'shared_search': (True, SEARCH_OUTPUT_NAMES)}
    candidate_mode = 'pipe_search' if args.compare_scheduler or args.compact_only else 'shared_search'
    try:
        for n in (() if args.search_only else (1, 16, 127, 128, 193)):
            features = np.stack([boards[i % len(boards)].features() for i in range(n)])
            row = {'positions': n, 'seconds': {key: [] for key in modes}}
            reference = None
            for key, (shared, names) in modes.items():
                backend.runtime.shared_inputs = shared
                backend._costs = deepcopy(initial_costs)
                value = backend.predict(features, output_names=names)
                if reference is None: reference = value
                for name in names:
                    np.testing.assert_array_equal(value[name], reference[name])
            for repeat in range(7):
                for key in (list(modes) if repeat % 2 else list(reversed(modes))):
                    shared, names = modes[key]
                    backend.runtime.shared_inputs = shared
                    backend._costs = deepcopy(initial_costs)
                    started = time.perf_counter()
                    backend.predict(features, output_names=names)
                    row['seconds'][key].append(time.perf_counter()-started)
            row['median_ms'] = {key: statistics.median(v)*1000 for key,v in row['seconds'].items()}
            row['bit_exact'] = True
            report['predictions'].append(row)
            publish()
            print(json.dumps({'positions': n, 'median_ms': row['median_ms']}), flush=True)
        for mode in ('pipe_full', candidate_mode, candidate_mode, 'pipe_full'):
            if args.compare_scheduler:
                dual_module.choose_split = legacy_split if mode == 'pipe_full' else current_split
            shared, names = modes[mode]
            backend.runtime.shared_inputs = shared
            backend._costs = deepcopy(initial_costs)
            backend._stats.clear()
            for stats in backend._device_stats.values(): stats.clear()
            evaluator = Evaluator(model, torch.device('cpu'))
            evaluator.coreml, evaluator.backend = backend, 'coreml'
            # Use legacy all-head transfer for its search path only in baseline.
            backend.predict_search = lambda features, names=names: backend.predict(features, output_names=names)
            context = multiprocessing.get_context('spawn')
            wait_ms = 2 if mode == 'pipe_full' else args.candidate_wait_ms
            server = InferenceServer({'model': BorrowedEvaluator(evaluator)}, 8, context, 128, wait_ms)
            started = time.perf_counter()
            with server, ProcessPoolExecutor(8, mp_context=context, initializer=init_worker,
                                             initargs=(server.channels, config.to_dict(), sequences)) as pool:
                results = list(pool.map(search_job, range(8)))
            elapsed = time.perf_counter()-started
            for group in results:
                for result in group:
                    assert result['simulations'] == 400
                    assert np.isfinite(result['policy']).all() and np.isfinite(result['value'])
                    np.testing.assert_allclose(sum(result['policy']), 1, atol=1e-6)
            row = {'mode': mode, 'seconds': elapsed, 'results': results, 'inference': server.stats(), 'compare_scheduler': args.compare_scheduler, 'wait_ms': wait_ms}
            report['search'].append(row)
            publish()
            print(json.dumps({'mode': mode, 'seconds': elapsed, 'inference': server.stats()}), flush=True)
    finally:
        runtime = backend.runtime
        backend.close()
    assert all(not process.is_alive() for process in runtime.processes.values())
    assert before == {key: model_version(f'runs/transfer-19x19/{key}.pt') for key in before}
    report['completed'] = report['source_checkpoints_unchanged'] = report['processes_reaped'] = True
    publish()


if __name__ == '__main__': main()
