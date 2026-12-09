"""CPU-only native preparation/search comparison; no neural inference.

Loads each extension in a separate process, compares actual 400-simulation
searches using a deterministic lightweight evaluator and immutable SGF input.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


class DiagnosticEvaluator:
    native_array_protocol = True

    def __init__(self, audit=False):
        self.audit = audit
        self.digest = hashlib.sha256()
        self.calls = self.positions = 0
        self.board_calls = 0

    def __call__(self, boards):
        self.board_calls += 1
        return self.evaluate_arrays(np.stack([b.features() for b in boards]),
                                    np.asarray([b.legal_mask() for b in boards], bool))

    def evaluate_arrays(self, features, legal):
        self.calls += 1
        self.positions += len(features)
        if self.audit:
            self.digest.update(features.tobytes())
            self.digest.update(legal.tobytes())
        weights = (1 + np.arange(legal.shape[1], dtype=np.float32) % 7) * legal
        policies = weights / weights.sum(axis=1, keepdims=True)
        scores = features[:, 19, 0, 0].copy()
        return policies, np.tanh(scores).astype(np.float32), scores


def run_case(extension, mode, loops, sgf):
    import transformer_go
    spec = importlib.util.spec_from_file_location('transformer_go._native', extension)
    module = importlib.util.module_from_spec(spec)
    sys.modules['transformer_go._native'] = module
    spec.loader.exec_module(module)
    from transformer_go._native import Board, Search
    from transformer_go.sgf import parse

    contents = Path(sgf).read_text()
    nodes = parse(contents)
    board = Board(19, 7.5, 'chinese-area-psk')
    boards = [board]
    for node in nodes[1:]:
        value = node.get('B', node.get('W'))
        if value is None:
            continue
        coord = value[0]
        action = 361 if not coord else (ord(coord[1]) - 97) * 19 + ord(coord[0]) - 97
        board = board.play(action)
        if board.move_number in (100, 200, 300):
            boards.append(board)
        if board.move_number >= 300:
            break
    assert [b.move_number for b in boards] == [0, 100, 200, 300]

    def exercise(audit=False):
        evaluator = DiagnosticEvaluator(audit)
        callback = evaluator.__call__ if mode == 'boards' else evaluator
        results = []
        for noise in (False, True):
            for initial in boards:
                tree, current = Search(seed=321), initial
                for move in range(2):
                    result = tree.run(current, callback, 400, 16, min_moves=200 if noise else 0,
                                      epsilon=.25 if noise else 0, shaped_noise=noise,
                                      policy_correction=noise, score_utility=.05, reuse=True)
                    assert result['simulations'] == sum(result['visits']) == 400
                    results.append(result)
                    action = int(np.argmax(result['visits']))
                    current = current.play(action)
                    tree.advance(action)
                    if current.terminal():
                        break
        return evaluator, results

    audited, outputs = exercise(True)
    sample_times = []
    for _ in range(loops):
        began = time.perf_counter()
        evaluated, actual = exercise()
        sample_times.append(time.perf_counter() - began)
        assert actual == outputs
        assert evaluated.positions == audited.positions
    return dict(extension=str(extension), mode=mode, samples_seconds=sample_times,
                median_seconds=statistics.median(sample_times), searches=len(outputs),
                input_sha256=audited.digest.hexdigest(),
                output_sha256=hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest(),
                calls=audited.calls, positions=audited.positions, board_callbacks=audited.board_calls,
                sgf=sgf, sgf_sha256=hashlib.sha256(contents.encode()).hexdigest(),
                extension_sha256=hashlib.sha256(Path(extension).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline')
    parser.add_argument('--candidate')
    parser.add_argument('--extension')
    parser.add_argument('--mode', choices=['boards', 'arrays'], default='arrays')
    parser.add_argument('--sgf')
    parser.add_argument('--output', required=True)
    parser.add_argument('--loops', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    sgf = args.sgf or json.loads(Path('.feature_memo/19路训练推理吞吐优化/async-production.json').read_text())['sgf']
    destination = Path(args.output)
    if args.extension:
        result = run_case(args.extension, args.mode, args.loops, sgf)
        destination.write_text(json.dumps(result, indent=2) + chr(10))
        return
    if not args.baseline or not args.candidate:
        parser.error('--baseline and --candidate are required for comparison')
    report = dict(scope='Actual CPU MCTS with deterministic fake network, not GPU/ANE throughput',
                  simulations=400, records=[], completed=False)
    variants = [('baseline', args.baseline, 'boards'),
                ('feature_fill_only', args.candidate, 'boards'),
                ('native_arrays', args.candidate, 'arrays')]
    for repeat in range(args.rounds):
        for name, extension, mode in (variants if repeat % 2 == 0 else variants[::-1]):
            case_path = destination.with_name(destination.stem + '-case.json')
            subprocess.run([sys.executable, '-m', 'benchmarks.native_arrays', '--extension', extension,
                            '--mode', mode, '--sgf', sgf, '--loops', str(args.loops),
                            '--output', str(case_path)], check=True, timeout=180)
            result = json.loads(case_path.read_text())
            result.update(variant=name, repeat=repeat)
            if report['records']:
                for key in ('input_sha256', 'output_sha256', 'calls', 'positions', 'sgf_sha256'):
                    assert result[key] == report['records'][0][key], (name, key)
            report['records'].append(result)
            destination.write_text(json.dumps(report, indent=2) + chr(10))
            print(json.dumps({k: result[k] for k in ('variant', 'repeat', 'median_seconds', 'searches',
                                                   'positions', 'board_callbacks')}), flush=True)
    report['completed'] = True
    destination.write_text(json.dumps(report, indent=2) + chr(10))


if __name__ == '__main__':
    main()
