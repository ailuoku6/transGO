"""Actual evolving self-play prefixes for final acceleration verification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import torch

from benchmarks.acceleration_bench import load_fixture
from benchmarks.acceleration_search import ExperimentalPair, ready_worker
from benchmarks.async_devices import AsyncDeviceServer, DeviceEvaluator
from benchmarks.game_prefix import init_worker, play
from transformer_go.inference import InferenceServer
from transformer_go.search import Evaluator


def run_prefix(model, config, checkpoint, spec, moves, workers=8):
    pair = None
    evaluator = Evaluator(model, torch.device('cpu'), backend='coreml', coreml_batch_size=64)
    if spec['name'] == 'production':
        evaluator.prepare(19)
        runtime = evaluator.coreml.runtime
    else:
        evaluator.coreml.close()
        pair = ExperimentalPair(model, checkpoint, spec.get('ane', 'channel'), spec.get('gpu', 'channel'))
        evaluator.coreml, runtime = pair, pair.runtime
    context = multiprocessing.get_context('spawn')
    if spec.get('async'):
        server = AsyncDeviceServer({d: {'selfplay': DeviceEvaluator(runtime, d, 'model')} for d in ('ane', 'gpu')},
            workers, context, 64, 2, device_batch_sizes=spec.get('device_batch_sizes'))
    else:
        server = InferenceServer({'selfplay': evaluator}, workers, context, 128, 2)
    try:
        with server, ProcessPoolExecutor(workers, mp_context=context, initializer=init_worker,
                initargs=(server.channels, config.to_dict(), 'selfplay', moves)) as pool:
            list(pool.map(ready_worker, range(workers * 4)))
            began = time.perf_counter()
            games = list(pool.map(play, range(workers)))
            elapsed = time.perf_counter() - began
        stats = server.stats()
        if pair: pair.close()
        assert all(not p.is_alive() for p in runtime.processes.values())
        models = stats['models'] if spec.get('async') else stats
        positions = sum(r['positions'] for r in models.values())
        return {'spec': spec, 'seconds': elapsed, 'positions': positions,
                'positions_per_second': positions / elapsed, 'moves': sum(len(g) for g in games),
                'games': games, 'inference': stats, 'processes_reaped': True}
    finally:
        evaluator.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--specs', required=True)
    parser.add_argument('--moves', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, config, *_, report = load_fixture()
    specs = json.loads(Path(args.specs).read_text())
    report.update(records=[], completed=False, moves=args.moves, rounds=args.rounds,
                  scope='actual selfplay prefixes, not completed games or full training rounds')
    destination = Path(args.output)
    for repeat in range(args.rounds):
        for spec in specs if repeat % 2 == 0 else specs[::-1]:
            print(json.dumps({'starting': spec, 'round': repeat}), flush=True)
            result = run_prefix(model, config, report['checkpoint'], spec, args.moves)
            result['round'] = repeat
            report['records'].append(result)
            destination.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({k: v for k, v in result.items() if k not in ('games', 'inference')}), flush=True)
    report['completed'] = True
    destination.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
