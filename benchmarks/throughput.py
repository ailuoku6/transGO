"""Compare original and optimized Core ML paths, including spawned MCTS workers.

Uses immutable weights, real board positions, fixed search budgets and paired
prediction timings. Writes diagnostics only, never training checkpoints/replay.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

from transformer_go._native import Board
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.config import from_dict
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.inference import InferenceServer, worker_evaluators
from transformer_go.search import Evaluator, search
from transformer_go.sgf import parse


_WORKER = None


def init_worker(channels, raw, sequences):
    global _WORKER
    torch.set_num_threads(1)
    config = from_dict(raw)
    boards = []
    for moves in sequences:
        board = Board(config.board_size, config.komi, config.rules)
        for action in moves:
            board = board.play(action)
        boards.append(board)
    _WORKER = (worker_evaluators(channels, ('model',))[0], config, boards)


def search_job(index):
    evaluator, config, boards = _WORKER
    rows = []
    for offset in range(2):
        board = boards[(index + offset) % len(boards)]
        started = time.perf_counter()
        result = search(board, evaluator, config.search, seed=42 + index * 2 + offset,
                        min_moves=150, score_utility=0.05)
        rows.append({'seconds': time.perf_counter() - started,
                     'simulations': result['simulations'], 'value': result['value'],
                     'policy': result['policy']})
    return rows


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def positions(config, sgf):
    board = Board(config.board_size, config.komi, config.rules)
    boards, sequences, moves = [board], [[]], []
    if sgf:
        for node in parse(Path(sgf).read_text())[1:]:
            if 'B' not in node and 'W' not in node:
                continue
            point = node['B' if 'B' in node else 'W'][0]
            action = config.board_size ** 2 if not point else (ord(point[1]) - 97) * config.board_size + ord(point[0]) - 97
            moves.append(action)
            board = board.play(action)
            if board.move_number in (100, 200, 300) and not board.terminal():
                boards.append(board)
                sequences.append(moves.copy())
    return boards, sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='runs/transfer-19x19/initial.pt')
    parser.add_argument('--sgf')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--repetitions', type=int, default=9)
    parser.add_argument('--skip-search', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 1 or args.repetitions < 3:
        parser.error('positive batch/workers and at least 3 repetitions required')
    torch.set_num_threads(2)
    model, config, _ = load_checkpoint(args.checkpoint, torch.device('cpu'))
    boards, sequences = positions(config, args.sgf)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'checkpoint_sha256': model_version(args.checkpoint), 'macos': platform.mac_ver()[0],
              'torch': str(torch.__version__), 'board_size': config.board_size,
              'board_plies': [b.move_number for b in boards], 'batch': args.batch,
              'workers': args.workers, 'repetitions': args.repetitions,
              'predictions': [], 'search': {}}

    def publish():
        output.write_text(json.dumps(report, indent=2) + '\n')

    backends = {}
    for mode in ('original', 'optimized'):
        start = time.perf_counter()
        backend = CoreMLBackend(model, args.batch, adaptive=mode == 'optimized',
                                layout='auto' if mode == 'optimized' else 'linear')
        backend.prepare(config.board_size)
        backends[mode] = backend
        report[mode + '_startup_seconds'] = time.perf_counter() - start
        print(json.dumps({'ready': mode, 'startup_seconds': report[mode + '_startup_seconds']}), flush=True)
        publish()
    for count in sorted({1, 8, 16, 32, args.batch, args.batch + 16, 2 * args.batch}):
        features = np.stack([boards[i % len(boards)].features() for i in range(count)])
        values = {key: backend.predict(features) for key, backend in backends.items()}
        errors = {name: float(np.max(np.abs(values['original'][name] - values['optimized'][name]))) for name in OUTPUT_NAMES}
        probability_errors = {name: float(np.max(np.abs(softmax(values['original'][name]) - softmax(values['optimized'][name]))))
                              for name in ('policy_logits', 'value_logits', 'ownership_logits')}
        valid = (max(probability_errors.values()) <= .005 and errors['score_mean'] <= .003
                 and errors['moves_left'] <= .003 and errors['score_logvar'] <= .02)
        row = {'positions': count, 'max_abs_errors': errors, 'max_probability_errors': probability_errors,
               'parity_passed': valid, 'times': {key: [] for key in backends}}
        report['predictions'].append(row)
        if not valid:
            publish()
            raise SystemExit('optimized prediction failed numerical gate')
        for backend in backends.values():
            for _ in range(2):
                backend.predict(features)
        for repeat in range(args.repetitions):
            order = list(backends) if repeat % 2 else list(reversed(backends))
            for key in order:
                started = time.perf_counter()
                backends[key].predict(features)
                row['times'][key].append(time.perf_counter() - started)
        row['median_ms'] = {key: 1000 * statistics.median(times) for key, times in row['times'].items()}
        row['speedup'] = row['median_ms']['original'] / row['median_ms']['optimized']
        print(json.dumps({'prediction': row}), flush=True)
        publish()
    if not args.skip_search:
        context = multiprocessing.get_context('spawn')
        for mode, backend in backends.items():
            evaluator = Evaluator(model, torch.device('cpu'))
            evaluator.backend, evaluator.coreml = 'coreml', backend
            # Fresh counters for physical-padding utilization in actual search.
            backend._stats.clear()
            server = InferenceServer({'model': evaluator}, args.workers, context,
                                     max_batch_size=128, max_wait_ms=2)
            started = time.perf_counter()
            with server, ProcessPoolExecutor(args.workers, mp_context=context,
                                             initializer=init_worker,
                                             initargs=(server.channels, config.to_dict(), sequences)) as pool:
                results = list(pool.map(search_job, range(args.workers)))
            report['search'][mode] = {'wall_seconds': time.perf_counter() - started,
                                      'results': results, 'inference': server.stats()}
            print(json.dumps({'search': mode, 'wall_seconds': report['search'][mode]['wall_seconds'],
                              'inference': server.stats()}), flush=True)
            publish()
    report['static_compute_plan'] = backends['optimized'].compute_plan_report(config.board_size)
    report['validation_passed'] = True
    publish()


if __name__ == '__main__':
    main()
