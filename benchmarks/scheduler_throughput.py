"""Paired scheduler comparison against a frozen inference.py baseline.

Synthetic mode exercises real queues with deterministic device latencies;
it is not GPU/ANE throughput. CoreML mode plays evolving game prefixes at
the unchanged search budget, on isolated devices only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np

from transformer_go.inference import InferenceServer, RemoteEvaluator


class SyntheticDevice:
    def __init__(self, delay, offset):
        self.delay, self.offset = delay, offset
        self.cache = SimpleNamespace(capacity=0)

    def evaluate_arrays(self, features, legal):
        physical = next(n for n in (1, 8, 16) if n >= len(features))
        time.sleep(.001 + self.delay * physical / 16)
        values = features[:, 0, 0, 0] + self.offset
        return np.repeat(values[:, None], legal.shape[1], axis=1), values, -values


class SyntheticProvider:
    def __init__(self, offset):
        self.views = {d: SyntheticDevice(t, offset) for d, t in [('ane', .024), ('gpu', .016)]}
        self.coreml = SimpleNamespace(device_batch_size=16, stats=lambda: {})

    def device_evaluators(self):
        return self.views


def baseline_server(path):
    spec = importlib.util.spec_from_file_location('scheduler_baseline', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.InferenceServer


def synthetic(server_class, phase, workers, moves, wait_ms):
    keys = ('selfplay',) if phase == 'selfplay' else ('candidate', 'baseline')
    providers = {key: SyntheticProvider(100 * i) for i, key in enumerate(keys)}
    server = server_class(providers, workers, multiprocessing.get_context('spawn'), 16, wait_ms)
    barrier = threading.Barrier(workers)

    def play(index):
        ids = iter(range(1, 1_000_000))
        clients = [RemoteEvaluator(server.requests, server.responses[index], server.stopped,
                                   index, key, 16, request_ids=ids) for key in keys]
        features = np.zeros((16, 21, 19, 19), np.float32)
        features[:, 0, 0, 0] = np.arange(16) + index
        legal = np.ones((16, 362), bool)
        barrier.wait(10)
        for move in range(moves):
            chosen = (move + index) % len(keys)
            # One root, then a full 400-leaf search budget.
            for count in [1, *([16] * 25)]:
                actual = clients[chosen].evaluate_arrays(features[:count], legal[:count])
                expected = features[:count, 0, 0, 0] + 100 * chosen
                for value, reference in zip(actual, (np.repeat(expected[:, None], 362, axis=1), expected, -expected)):
                    np.testing.assert_array_equal(value, reference)
        return moves

    with server, ThreadPoolExecutor(workers) as pool:
        cpu_start, start = time.process_time(), time.perf_counter()
        total_moves = sum(pool.map(play, range(workers)))
        seconds, cpu_seconds = time.perf_counter() - start, time.process_time() - cpu_start
    stats = server.stats()
    positions = sum(s['positions'] for s in stats.values())
    return dict(seconds=seconds, cpu_seconds=cpu_seconds, moves=total_moves, positions=positions,
                positions_per_second=positions / seconds, inference=stats, exact_outputs=True)


def coreml(server_class, phase, workers, moves, wait_ms, checkpoint):
    import torch
    from benchmarks.acceleration_search import ready_worker
    from benchmarks.game_prefix import init_worker, play
    from transformer_go.checkpoint import load_checkpoint
    from transformer_go.search import Evaluator

    torch.set_num_threads(2)
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    assert config.board_size == 19 and config.search.simulations == 400
    keys = ('selfplay',) if phase == 'selfplay' else ('candidate', 'baseline')
    evaluators = {key: Evaluator(model, torch.device('cpu'), backend='coreml',
                                 coreml_execution='dual', coreml_batch_size=16) for key in keys}
    try:
        for evaluator in evaluators.values():
            evaluator.prepare(19)
        runtime = next(iter(evaluators.values())).coreml.runtime
        context = multiprocessing.get_context('spawn')
        server = server_class(evaluators, workers, context, 16, wait_ms)
        with server, ProcessPoolExecutor(workers, mp_context=context, initializer=init_worker,
                                        initargs=(server.channels, config.to_dict(), phase, moves)) as pool:
            pids = sorted(set(pool.map(ready_worker, range(workers * 4))))
            began = time.perf_counter()
            games = list(pool.map(play, range(workers)))
            seconds = time.perf_counter() - began
        stats = server.stats()
        assert all(not process.is_alive() for process in runtime.processes.values())
        positions = sum(s['positions'] for s in stats.values())
        return dict(seconds=seconds, moves=sum(len(game) for game in games), positions=positions,
                    positions_per_second=positions / seconds, inference=stats, games=games,
                    worker_pids=pids, processes_reaped=True)
    finally:
        for evaluator in evaluators.values():
            evaluator.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['synthetic', 'coreml'], default='synthetic')
    parser.add_argument('--baseline', required=True, help='Frozen pre-change inference.py')
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', default='runs/transfer-19x19/initial.pt')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--moves', type=int, default=4)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--wait-ms', type=float, default=2)
    parser.add_argument('--phases', nargs='+', choices=['selfplay', 'evaluation'], default=['selfplay', 'evaluation'])
    args = parser.parse_args()
    if min(args.workers, args.moves, args.rounds) < 1:
        parser.error('workers, moves and rounds must be positive')
    classes = {'baseline': baseline_server(args.baseline), 'candidate': InferenceServer}
    report = dict(backend=args.backend, workers=args.workers, moves=args.moves, rounds=args.rounds,
                  wait_ms=args.wait_ms, records=[], completed=False,
                  baseline_sha256=hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),
                  candidate_sha256=hashlib.sha256(Path('transformer_go/inference.py').read_bytes()).hexdigest(),
                  scope='Queue-only synthetic diagnostic' if args.backend == 'synthetic' else
                        'Actual 19x19 game prefixes; 400 simulations; identical frozen weights under separate model keys')
    if args.backend == 'coreml':
        report.update(checkpoint=args.checkpoint, checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest())
    destination = Path(args.output)
    for repeat in range(args.rounds):
        for phase in args.phases:
            for variant in (list(classes) if repeat % 2 == 0 else list(classes)[::-1]):
                print(json.dumps(dict(starting=variant, phase=phase, repeat=repeat)), flush=True)
                parameters = (classes[variant], phase, args.workers, args.moves, args.wait_ms)
                result = (synthetic(*parameters) if args.backend == 'synthetic'
                          else coreml(*parameters, args.checkpoint))
                result.update(variant=variant, phase=phase, repeat=repeat)
                report['records'].append(result)
                destination.write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps({k: v for k, v in result.items() if k not in ('games', 'inference')}), flush=True)
    report['completed'] = True
    destination.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
