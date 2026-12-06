"""Fixed-budget 8-worker MCTS ablation and combined-device benchmarks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.acceleration_bench import load_fixture
from benchmarks.acceleration_variants import compare_outputs, export_variant
from benchmarks.async_devices import AsyncDeviceServer, DeviceEvaluator, IndependentRuntime
from benchmarks.throughput import init_worker, search_job
from transformer_go.coreml import OUTPUT_NAMES
from transformer_go.coreml_dual import choose_split, SEARCH_OUTPUT_NAMES
from transformer_go.inference import InferenceServer
from transformer_go.search import Evaluator


class ExperimentalPair:
    def __init__(self, model, checkpoint, ane='channel', gpu='channel'):
        self.runtime = None
        self.sizes = [1, 8, 16, 32, 64]
        self.specs = {}
        for device, variant in [('ane', ane), ('gpu', gpu)]:
            if variant.startswith('mlx:'):
                self.specs[device] = {'kind': 'mlx', 'mode': variant.split(':')[1],
                                     'checkpoint': checkpoint, 'sizes': self.sizes}
            else:
                # Head changes apply to both measured physical sizes. Other
                # buckets retain the verified channel layout until measured.
                packages = {n: export_variant(model, n, variant if not variant.startswith('heads') or n in (16, 64) else 'channel')
                            for n in self.sizes}
                self.specs[device] = {'kind': 'coreml', 'packages': packages, 'sizes': self.sizes}
        self.runtime = IndependentRuntime()
        try:
            self.costs = {d: self.runtime.call_device(d, 'load', ('model', spec), timeout=900)
                          for d, spec in self.specs.items()}
        except BaseException:
            self.runtime.close()
            raise
        self.calls = self.positions = 0
        self.last_split = None

    def predict(self, features, output_names=OUTPUT_NAMES):
        split = choose_split(len(features), self.sizes, self.costs)
        chunks = {'ane': features[:split], 'gpu': features[split:]}
        payloads = {d: ('model', np.ascontiguousarray(x), output_names) for d, x in chunks.items() if len(x)}
        replies = self.runtime.call('predict', payloads)
        for d, (_, timings) in replies.items():
            for physical, actual, seconds in timings:
                self.costs[d][physical] = .8 * self.costs[d][physical] + .2 * seconds
        self.last_split = {'ane': split, 'gpu': len(features) - split}
        self.calls += 1
        self.positions += len(features)
        return {name: np.concatenate([replies[d][0][name] for d in ('ane', 'gpu') if d in replies])
                for name in output_names}

    def predict_search(self, features):
        return self.predict(features, SEARCH_OUTPUT_NAMES)

    def close(self):
        if self.runtime is not None: self.runtime.close()

    def stats(self):
        return {'calls': self.calls, 'positions': self.positions, 'last_split': self.last_split, 'costs': self.costs}


def ready_worker(index):
    # Submit enough tasks before measurement to start the process pool.
    import os
    time.sleep(.05)
    return os.getpid()


def run_one(model, config, sequences, checkpoint, spec, workers=8, jobs=8, validate=False):
    if any(n < config.search.batch_size for n in spec.get('device_batch_sizes', {}).values()):
        raise ValueError('device batch cap must accommodate one leaf request')
    began = time.perf_counter()
    pair = None
    evaluator = Evaluator(model, torch.device('cpu'), backend='coreml',
                          coreml_execution='dual', coreml_batch_size=64)
    if spec['name'] == 'production':
        evaluator.prepare(19)
    else:
        # The unprepared production backend has not spawned any process.
        evaluator.coreml.close()
        pair = ExperimentalPair(model, checkpoint, spec.get('ane', 'channel'), spec.get('gpu', 'channel'))
        evaluator.coreml = pair
    prepare = time.perf_counter() - began
    validation = []
    if pair is not None and validate:
        from transformer_go._native import Board
        boards = []
        for moves in sequences:
            board = Board(19, config.komi, config.rules)
            for action in moves: board = board.play(action)
            boards.append(board)
        samples = np.stack([b.features() for b in boards])
        masks = np.asarray([b.legal_mask() for b in boards], bool)
        with torch.inference_mode():
            fp32 = {k: v.numpy() for k, v in model(torch.from_numpy(samples)).items()}
        for n in (1, 8, 16, 32, 64, 80, 128, 193):
            indices = np.arange(n) % len(samples)
            features = samples[indices]
            actual = pair.predict(features)
            split = pair.last_split['ane']
            parts = []
            for device, chunk in (('ane', features[:split]), ('gpu', features[split:])):
                if len(chunk):
                    result, _ = pair.runtime.call_device(device, 'predict', ('model', chunk, OUTPUT_NAMES))
                    parts.append(result)
            expected = {k: np.concatenate([p[k] for p in parts]) for k in OUTPUT_NAMES}
            parity = compare_outputs(actual, expected, masks[indices])
            assert parity['bitwise_equal'], 'combined output ordering or padding mismatch'
            validation.append({'count': n, 'split': dict(pair.last_split), 'transport': parity,
                               'fp32': compare_outputs(actual, {k: v[indices] for k, v in fp32.items()}, masks[indices])})
    context = multiprocessing.get_context('spawn')
    runtime = pair.runtime if pair is not None else evaluator.coreml.runtime
    if spec.get('async', False):
        devices = {d: {'model': DeviceEvaluator(runtime, d, 'model')} for d in ('ane', 'gpu')}
        server = AsyncDeviceServer(devices, workers, context, 64, 2,
                                   device_batch_sizes=spec.get('device_batch_sizes'))
    else:
        server = InferenceServer({'model': evaluator}, workers, context, 128, 2)
    began = time.perf_counter()
    try:
        with server, ProcessPoolExecutor(workers, mp_context=context, initializer=init_worker,
                initargs=(server.channels, config.to_dict(), sequences)) as pool:
            pids = sorted(set(pool.map(ready_worker, range(workers * 4))))
            started = time.perf_counter()
            results = list(pool.map(search_job, range(jobs)))
            seconds = time.perf_counter() - started
        wall = time.perf_counter() - began
        stats = server.stats()
        if pair is not None: pair.close()
        assert all(not p.is_alive() for p in runtime.processes.values())
        for group in results:
            for row in group:
                assert row['simulations'] == config.search.simulations == 400
                assert np.isfinite(row['value']) and np.isfinite(row['policy']).all()
                assert np.min(row['policy']) >= 0
                np.testing.assert_allclose(np.sum(row['policy']), 1, atol=1e-6)
        stat_models = stats['models'] if spec.get('async') else stats
        positions = sum(r['positions'] for r in stat_models.values())
        return {'name': spec['name'], 'spec': spec, 'seconds': seconds, 'wall_with_pool_seconds': wall,
                'prepare_seconds': prepare, 'positions': positions, 'positions_per_second': positions / seconds,
                'worker_pids': pids, 'inference': stats, 'results': results, 'processes_reaped': True,
                'validation': validation}
    finally:
        evaluator.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--specs', required=True, help='JSON list of named variants')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, config, boards, sequences, samples, legal, report = load_fixture()
    specs = json.loads(Path(args.specs).read_text())
    report.update(records=[], completed=False, jobs=args.jobs, rounds=args.rounds)
    destination = Path(args.output)
    if args.resume and destination.exists():
        previous = json.loads(destination.read_text())
        if previous['sha256'] != report['sha256'] or previous['jobs'] != args.jobs:
            raise ValueError('cannot resume a different checkpoint or workload')
        report['records'] = previous['records']
    def publish(): destination.write_text(json.dumps(report, indent=2) + '\n')
    publish()
    for repeat in range(args.rounds):
        order = specs if repeat % 2 == 0 else specs[::-1]
        for spec in order:
            if any(r['round'] == repeat and r['spec'] == spec for r in report['records']):
                continue
            print(json.dumps({'starting': spec, 'round': repeat}), flush=True)
            result = run_one(model, config, sequences, report['checkpoint'], spec, jobs=args.jobs, validate=repeat == 0)
            result['round'] = repeat
            report['records'].append(result)
            publish()
            print(json.dumps({k: v for k, v in result.items() if k not in ('results', 'inference', 'validation')}), flush=True)
    report['completed'] = True
    publish()


if __name__ == '__main__':
    main()
