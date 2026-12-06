"""Run paired single-component experiments on immutable 19x19 weights."""
import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from benchmarks.acceleration_variants import (CoreMLPredictor, ExperimentalMLX,
    HeadGroupedNetwork, compare_outputs, export_variant, timed)
from benchmarks.throughput import positions
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import OUTPUT_NAMES


def load_fixture():
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    sgf = max(Path('runs/transfer-19x19/replay').glob('*.sgf'), key=lambda p: p.stat().st_size)
    boards, sequences = positions(config, sgf)
    samples = np.stack([b.features() for b in boards])
    legal = np.asarray([b.legal_mask() for b in boards], bool)
    return model, config, boards, sequences, samples, legal, {
        'checkpoint': checkpoint, 'sha256': model_version(checkpoint), 'sgf': str(sgf),
        'board_plies': [b.move_number for b in boards],
        'versions': {n: importlib.metadata.version(n) for n in ('torch', 'coremltools', 'mlx', 'mlx-metal')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['heads', 'gpu', 'mlx', 'metal'], required=True)
    parser.add_argument('--batches', type=int, nargs='+', default=[16, 64])
    parser.add_argument('--modes', nargs='+')
    parser.add_argument('--repetitions', type=int, default=11)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, config, boards, sequences, samples, masks, report = load_fixture()
    report.update(phase=args.phase, repetitions=args.repetitions, records=[], completed=False)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    def publish():
        destination.write_text(json.dumps(report, indent=2) + '\n')
    with torch.inference_mode():
        reference = {k: v.numpy() for k, v in model(torch.from_numpy(samples)).items()}
    defaults = {'heads': ['heads6', 'heads1', 'heads2', 'heads3'],
                'gpu': ['linear', 'linear_sdpa'],
                'mlx': ['default', 'fused'], 'metal': ['metal_local', 'metal_all']}
    modes = args.modes or defaults[args.phase]
    for batch in args.batches:
        device = 'ane' if args.phase == 'heads' else 'gpu'
        indices = np.arange(batch) % len(samples)
        features, legal = samples[indices], masks[indices]
        baseline = (ExperimentalMLX(model, 19, mode='default') if args.phase == 'metal' else
                    CoreMLPredictor({batch: export_variant(model, batch, 'channel')}, device))
        expected = baseline.predict(features)
        for mode in modes:
            record = {'batch': batch, 'device': device, 'mode': mode,
                      'baseline': 'mlx_default' if args.phase == 'metal' else 'coreml_channel',
                      'times': {'baseline': [], 'candidate': []}}
            report['records'].append(record)
            candidate = None
            try:
                began = time.perf_counter()
                if args.phase in ('mlx', 'metal'):
                    candidate = ExperimentalMLX(model, 19, mode=mode)
                else:
                    candidate = CoreMLPredictor({batch: export_variant(model, batch, mode)}, device)
                actual = candidate.predict(features)
                record['prepare_seconds'] = time.perf_counter() - began
                record['comparison'] = compare_outputs(actual, expected, legal)
                record['fp32_comparison'] = compare_outputs(actual, {k: v[indices] for k, v in reference.items()}, legal)
                record['baseline_fp32_comparison'] = compare_outputs(expected, {k: v[indices] for k, v in reference.items()}, legal)
                for engine in (baseline, candidate):
                    for _ in range(2): engine.predict(features)
                for repeat in range(args.repetitions):
                    order = [('baseline', baseline), ('candidate', candidate)]
                    if repeat % 2: order.reverse()
                    for name, engine in order:
                        seconds, _ = timed(engine, features)
                        record['times'][name].append(seconds)
                record['median_ms'] = {k: 1000 * statistics.median(v) for k, v in record['times'].items()}
                ratios = np.array(record['times']['baseline']) / np.array(record['times']['candidate'])
                record['paired_median_speedup'] = float(np.median(ratios))
                record['paired_ratio_range'] = [float(ratios.min()), float(ratios.max())]
                record['candidate_wins'] = int((ratios > 1).sum())
                record['positions_per_second'] = batch * 1000 / record['median_ms']['candidate']
                record['accepted_numeric'] = record['comparison']['passed']
                print(json.dumps({'result': {k: v for k, v in record.items() if k not in ('times', 'fp32_comparison', 'baseline_fp32_comparison')}}), flush=True)
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {error}'
                print(json.dumps({'error': record}), flush=True)
            finally:
                del candidate
                gc.collect()
                if args.phase in ('mlx', 'metal'):
                    import mlx.core as mx
                    mx.clear_cache()
                publish()
        del baseline
        gc.collect()
    assert report['sha256'] == model_version(report['checkpoint'])
    report['completed'] = True
    publish()


if __name__ == '__main__':
    main()
