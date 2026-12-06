"""Bounded GPU + ANE inference probe on identical frozen weights and positions.

Separate CPU_AND_NE and CPU_AND_GPU models process disjoint boards concurrently.
This does not change the production backend or measure hardware utilization.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from benchmarks.throughput import positions, softmax
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES


_PROCESS_MODELS = None
_PROCESS_FEATURES = None


def init_device_process(device, packages, features):
    global _PROCESS_MODELS, _PROCESS_FEATURES
    import coremltools as ct
    torch.set_num_threads(1)
    unit = ct.ComputeUnit.CPU_AND_NE if device == 'ane' else ct.ComputeUnit.CPU_AND_GPU
    _PROCESS_MODELS = {size: ct.models.MLModel(path, compute_units=unit) for size, path in packages.items()}
    _PROCESS_FEATURES = features


def process_predict(start, count):
    parts = []
    while count:
        size = min(count, 64)
        output = _PROCESS_MODELS[size].predict({'features': _PROCESS_FEATURES[start:start + size]})
        parts.append({key: np.array(output[key], copy=True) for key in OUTPUT_NAMES})
        start += size
        count -= size
    return {key: np.concatenate([p[key] for p in parts]) for key in OUTPUT_NAMES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--processes', action='store_true', help='isolate GPU/ANE runtimes in spawned processes')
    parser.add_argument('--repetitions', type=int, default=9)
    args = parser.parse_args()
    if args.repetitions < 3:
        parser.error('at least three repetitions required')
    import coremltools as ct
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    sgf = next(Path('runs/transfer-19x19/replay').glob('*.sgf'))
    boards, _ = positions(config, sgf)
    features = np.stack([boards[i % len(boards)].features() for i in range(128)])
    legal = np.stack([boards[i % len(boards)].legal_mask() for i in range(128)]).astype(bool)
    models, packages = {}, {}
    for size in (32, 64):
        backend = CoreMLBackend(model, size, layout='auto')
        backend._load_model(19)
        if not args.processes:
            models['ane', size] = backend._load_model(19)
        package = backend.cache_dir / f'{backend.fingerprint}-19x19.mlpackage'
        packages[size] = str(package)
        if not args.processes:
            models['gpu', size] = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        del backend
    from contextlib import ExitStack
    stack = ExitStack()
    if args.processes:
        executors = {device: stack.enter_context(ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context('spawn'), initializer=init_device_process,
            initargs=(device, packages, features))) for device in ('ane', 'gpu')}
    def predict(device, start, count):
        if args.processes:
            return executors[device].submit(process_predict, start, count).result()
        parts = []
        while count:
            size = min(count, 64)
            output = models[device, size].predict({'features': features[start:start + size]})
            parts.append({key: np.array(output[key], copy=True) for key in OUTPUT_NAMES})
            start += size
            count -= size
        return {key: np.concatenate([p[key] for p in parts]) for key in OUTPUT_NAMES}
    def merge(a, b):
        return {key: np.concatenate((a[key], b[key])) for key in OUTPUT_NAMES}
    with stack, ThreadPoolExecutor(2) as pool:
        def parallel(ane_count):
            a = pool.submit(predict, 'ane', 0, ane_count)
            b = pool.submit(predict, 'gpu', ane_count, 128-ane_count)
            return merge(a.result(), b.result())
        functions = {
            'ane_only': lambda: predict('ane', 0, 128),
            'gpu_only': lambda: predict('gpu', 0, 128),
            'serial_ane64_gpu64': lambda: merge(predict('ane', 0, 64), predict('gpu', 64, 64)),
            'parallel_ane64_gpu64': lambda: parallel(64),
            'serial_ane32_gpu96': lambda: merge(predict('ane', 0, 32), predict('gpu', 32, 96)),
            'parallel_ane32_gpu96': lambda: parallel(32)}
        reference = functions['ane_only']()
        rows = {}
        for name, function in functions.items():
            actual = function()
            probability_errors = {}
            for key in ('policy_logits', 'value_logits', 'ownership_logits'):
                left, right = actual[key], reference[key]
                if key == 'policy_logits':
                    left, right = np.where(legal, left, -np.inf), np.where(legal, right, -np.inf)
                probability_errors[key] = float(np.max(np.abs(softmax(left) - softmax(right))))
            rows[name] = {'seconds': [], 'max_abs_errors': {
                key: float(np.max(np.abs(actual[key]-reference[key]))) for key in OUTPUT_NAMES},
                'probability_errors': probability_errors}
            assert all(np.isfinite(v).all() for v in actual.values())
            function()
            print(json.dumps({'ready': name}), flush=True)
        report = {'checkpoint_sha256': model_version(checkpoint), 'positions_per_call': 128,
                  'board_plies': [board.move_number for board in boards], 'repetitions': args.repetitions,
                  'compute_precision': 'CoreML FP16', 'rows': rows,
                  'runtime_isolation': 'processes' if args.processes else 'threads',
                  'limitations': 'Forward-only warmed comparison, shared-memory/thermal contention included; no MCTS or strength validation, no utilization trace.'}
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        for repeat in range(args.repetitions):
            for name in (list(functions) if repeat % 2 else list(reversed(functions))):
                start = time.perf_counter()
                functions[name]()
                rows[name]['seconds'].append(time.perf_counter() - start)
            path.write_text(json.dumps(report, indent=2)+'\n')
        for name, row in rows.items():
            row['median_ms'] = statistics.median(row['seconds']) * 1000
            row['positions_per_second'] = 128000 / row['median_ms']
        report['completed'] = True
        path.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
