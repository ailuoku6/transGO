"""Check lossless replay storage and minibatch cost on existing self-play shards."""
import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
from transformer_go.data import load_replay, load_replay_window, augment, transform_spatial


def legacy_augment(batch, rng):
    batch = {key: value.copy() for key, value in batch.items()}
    n = batch['features'].shape[-1]
    for i in range(len(batch['value'])):
        symmetry = int(rng.integers(8))
        for key in ('features', 'ownership'):
            batch[key][i] = transform_spatial(batch[key][i], symmetry)
        for key in ('legal', 'policy'):
            batch[key][i, :-1] = transform_spatial(batch[key][i, :-1].reshape(n, n), symmetry).reshape(-1)
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', default='runs/transfer-19x19/replay')
    parser.add_argument('--size', type=int, default=19)
    parser.add_argument('--positions', type=int, default=100000)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    original, weights = load_replay(args.directory, args.size, args.positions, return_sampling_weights=True)
    original_load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    window = load_replay_window(args.directory, args.size, args.positions)
    packed_load_seconds = time.perf_counter() - start
    count = len(window)
    # Check every position in bounded chunks, including all six label arrays.
    for start in range(0, count, 128):
        restored = window.take(np.arange(start, min(start + 128, count)))
        for key, value in restored.items():
            np.testing.assert_array_equal(value, original[key][start:start + len(value)])
            assert value.dtype == original[key].dtype
    probability = weights / weights.sum()
    old_rng, new_rng = np.random.default_rng(42), np.random.default_rng(42)
    times = {'original': [], 'packed': []}
    for _ in range(100):
        started = time.perf_counter()
        indices = old_rng.choice(count, size=32, replace=True, p=probability)
        expected = legacy_augment({k: v[indices] for k, v in original.items()}, old_rng)
        times['original'].append(time.perf_counter() - started)
        started = time.perf_counter()
        actual = augment(window.sample(new_rng, 32), new_rng, copy=False)
        times['packed'].append(time.perf_counter() - started)
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])
        assert old_rng.bit_generator.state == new_rng.bit_generator.state
    original_bytes = sum(v.nbytes for v in original.values())
    report = {'positions': count, 'original_array_bytes': original_bytes,
              'packed_array_bytes': window.nbytes, 'compression_ratio': original_bytes / window.nbytes,
              'original_load_seconds': original_load_seconds, 'packed_load_seconds': packed_load_seconds,
              'sample_augment_median_ms': {k: statistics.median(v) * 1000 for k, v in times.items()},
              'all_positions_identical': True, 'sampling_and_rng_identical': True,
              'projected_100k_original_gib': original_bytes / count * 100000 / 2**30,
              'projected_100k_packed_gib': window.nbytes / count * 100000 / 2**30,
              'note': 'Array storage measured; 100k extrapolated. Not total process RSS or device memory.'}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
