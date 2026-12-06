"""Compare two batches of 64 with one batch of 128, keeping all work fixed.

Diagnostic only: frozen initial weights, four real board positions, no replay
or checkpoint writes. MLX is an optional experimental dependency.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from benchmarks.mlx_probe import MLXNetwork
from benchmarks.throughput import positions, softmax
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    sgf = next(Path('runs/transfer-19x19/replay').glob('*.sgf'))
    boards, _ = positions(config, sgf)
    samples = np.stack([board.features() for board in boards])
    indices = np.arange(128) % len(samples)
    features = samples[indices]
    with torch.inference_mode():
        reference = {key: value.numpy()[indices] for key, value in model(torch.from_numpy(samples)).items()}
    results = {'checkpoint_sha256': model_version(checkpoint), 'positions': 128,
               'board_plies': [board.move_number for board in boards], 'records': {}}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        destination.write_text(json.dumps(results, indent=2) + '\n')

    backends = {}
    for count in (64, 128):
        started = time.perf_counter()
        backend = CoreMLBackend(model, count, layout='auto')
        backend.prepare(19)
        backends[f'ane_b{count}'] = backend.predict
        results[f'ane_b{count}_prepare_seconds'] = time.perf_counter() - started
        publish()
        print(json.dumps({'prepared': f'ane_b{count}'}), flush=True)
    for dtype in ('float16', 'float32'):
        backend = MLXNetwork(model, 19, dtype)
        for count in (64, 128):
            def predict(inputs, network=backend, batch=count):
                pieces = [network.predict(inputs[start:start + batch]) for start in range(0, len(inputs), batch)]
                return pieces[0] if len(pieces) == 1 else {
                    key: np.concatenate([piece[key] for piece in pieces]) for key in OUTPUT_NAMES}
            backends[f'mlx_{dtype}_b{count}'] = predict
    predictions = {}
    for name, predict in backends.items():
        predictions[name] = values = predict(features)
        row = {'seconds': [],
               'max_abs_errors_vs_cpu_fp32': {key: float(np.max(np.abs(values[key] - reference[key]))) for key in OUTPUT_NAMES},
               'probability_errors_vs_cpu_fp32': {key: float(np.max(np.abs(softmax(values[key]) - softmax(reference[key]))))
                    for key in ('policy_logits', 'value_logits', 'ownership_logits')}}
        results['records'][name] = row
        for _ in range(2):
            predict(features)
        publish()
        print(json.dumps({'warmed': name}), flush=True)
    for repeat in range(9):
        for name in (list(backends) if repeat % 2 else list(reversed(backends))):
            started = time.perf_counter()
            backends[name](features)
            results['records'][name]['seconds'].append(time.perf_counter() - started)
    for name, row in results['records'].items():
        row['median_ms'] = statistics.median(row['seconds']) * 1000
        row['positions_per_second'] = 128000 / row['median_ms']
    results['batch128_vs_64'] = {}
    for prefix in ('ane', 'mlx_float16', 'mlx_float32'):
        small, large = f'{prefix}_b64', f'{prefix}_b128'
        results['batch128_vs_64'][prefix] = {
            'speedup': results['records'][small]['median_ms'] / results['records'][large]['median_ms'],
            'max_abs_errors': {key: float(np.max(np.abs(predictions[small][key] - predictions[large][key]))) for key in OUTPUT_NAMES}}
    publish()
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
