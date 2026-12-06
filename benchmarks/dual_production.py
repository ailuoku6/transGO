"""Production dual-device contracts and fixed-budget spawned MCTS probe."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from tempfile import mkdtemp
import time

import numpy as np
import torch

from benchmarks.throughput import positions, init_worker, search_job
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.coreml_dual import DualCoreMLBackend
from transformer_go.inference import InferenceServer
from transformer_go.search import Evaluator
from transformer_go.config import load_config
from transformer_go.pipeline import run_pipeline


def main():
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    before = {name: model_version(f'runs/transfer-19x19/{name}.pt') for name in ('best', 'learner', 'initial')}
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    boards, sequences = positions(config, next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    destination = Path('.feature_memo/19路训练推理吞吐优化/dual-production.json')
    report = {'checkpoint_sha256': before['initial'], 'requests': [], 'search': [], 'completed': False}
    def publish():
        destination.write_text(json.dumps(report, indent=2)+'\n')
    backend = DualCoreMLBackend(model, 64, layout='auto', adaptive=True)
    baseline = CoreMLBackend(model, 64, layout='auto', adaptive=True)
    backend.prepare(19)
    # Explicit per-device graph results verify partition, padding and order.
    ct = backend.ct
    reference_models = {}
    for device in ('ane', 'gpu'):
        unit = ct.ComputeUnit.CPU_AND_NE if device == 'ane' else ct.ComputeUnit.CPU_AND_GPU
        reference_models[device] = {}
        for size in backend.batch_sizes:
            exporter = backend.gpu_exporter if device == 'gpu' else backend
            reference_models[device][size] = ct.models.MLModel(str(exporter.export_package(19, size)), compute_units=unit)
    from transformer_go.coreml_dual import _predict
    for count in (1, 8, 16, 32, 64, 80, 128, 193):
        features = np.stack([boards[i % len(boards)].features() for i in range(count)])
        actual = backend.predict(features)
        split = backend.stats()['last_split']['ane']
        parts = []
        for device, chunk in (('ane', features[:split]), ('gpu', features[split:])):
            if len(chunk):
                parts.append(_predict(reference_models[device], chunk)[0])
        errors = {}
        for key in OUTPUT_NAMES:
            expected = np.concatenate([part[key] for part in parts])
            errors[key] = float(np.max(np.abs(actual[key]-expected)))
            np.testing.assert_allclose(actual[key], expected, rtol=1e-5, atol=1e-5)
        report['requests'].append({'count': count, 'split': backend.stats()['last_split'], 'errors': errors})
        publish()
    runtime = backend.runtime
    backend.close()
    assert all(not p.is_alive() for p in runtime.processes.values())
    del reference_models, baseline, backend
    for mode in ('ane', 'dual'):
        evaluator = Evaluator(model, torch.device('cpu'), backend='coreml', coreml_execution=mode,
                              coreml_batch_size=64)
        began = time.perf_counter()
        evaluator.prepare(19)
        startup = time.perf_counter()-began
        context = multiprocessing.get_context('spawn')
        server = InferenceServer({'model': evaluator}, 8, context, 128, 2)
        runtime = getattr(evaluator.coreml, 'runtime', None)
        began = time.perf_counter()
        with server, ProcessPoolExecutor(8, mp_context=context, initializer=init_worker,
                                         initargs=(server.channels, config.to_dict(), sequences)) as pool:
            results = list(pool.map(search_job, range(8)))
        elapsed = time.perf_counter()-began
        for group in results:
            for result in group:
                assert result['simulations'] == 400
                assert np.isfinite(result['value']) and np.isfinite(result['policy']).all()
                np.testing.assert_allclose(np.sum(result['policy']), 1, atol=1e-6)
        if runtime:
            assert all(not p.is_alive() for p in runtime.processes.values())
        report['search'].append({'mode': mode, 'seconds': elapsed, 'startup_seconds': startup,
                                'results': results, 'inference': server.stats()})
        print(json.dumps({'mode': mode, 'seconds': elapsed, 'inference': server.stats()}), flush=True)
        publish()
    # Actual selfplay -> MLX learner -> candidate/baseline evaluation, two rounds.
    smoke = load_config('configs/smoke.yaml')
    smoke.train.backend = 'mlx'
    root = Path(mkdtemp(prefix='dual-production-loop-'))
    run_pipeline(smoke, torch.device('cpu'), root, iterations=2, selfplay_games=2, train_steps=1,
                 eval_games=2, selfplay_workers=2, eval_workers=2, report=lambda _: None,
                 evaluator_options={'backend': 'coreml', 'coreml_batch_size': 4, 'coreml_cache_dir': root/'coreml'})
    _, _, learner = load_checkpoint(root/'learner.pt', torch.device('cpu'))
    assert learner['step'] == 2
    records = [json.loads((root/f'iteration-{i:04d}.json').read_text()) for i in (1, 2)]
    assert all(r['coreml_execution'] == 'dual' and r['training_backend'] == 'mlx' for r in records)
    assert not any(p.name.startswith('coreml-') for p in multiprocessing.active_children())
    report['smoke_loop'] = {'directory': str(root), 'rounds': 2, 'learner_step': 2, 'processes_reaped': True}
    assert before == {name: model_version(f'runs/transfer-19x19/{name}.pt') for name in before}
    report['source_checkpoints_unchanged'] = report['completed'] = True
    publish()


if __name__ == '__main__':
    main()
