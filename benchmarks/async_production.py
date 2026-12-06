"""Acceptance for the production GPU-linear / independent <=16 device queues."""
import json
from pathlib import Path
from tempfile import mkdtemp
import time

import numpy as np
import torch

from benchmarks.acceleration_bench import load_fixture
from benchmarks.acceleration_search import run_one
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.config import load_config
from transformer_go.coreml import OUTPUT_NAMES
from transformer_go.coreml_dual import DualCoreMLBackend
from transformer_go.pipeline import run_pipeline


def main():
    torch.set_num_threads(2)
    model, config, boards, sequences, samples, masks, report = load_fixture()
    destination = Path('.feature_memo/19路训练推理吞吐优化/async-production.json')
    report.update(requests=[], search=[], completed=False)
    def publish(): destination.write_text(json.dumps(report, indent=2) + '\n')
    backend = DualCoreMLBackend(model, 64, layout='auto', adaptive=True)
    try:
        backend.prepare(19)
        assert backend.device_batch_size == 16 and backend.batch_sizes == [1, 8, 16]
        assert backend.gpu_exporter.layout == 'linear'
        for count in (1, 8, 16, 32, 64, 80, 128, 193):
            features = samples[np.arange(count) % len(samples)]
            actual = backend.predict(features)
            split = backend.stats()['last_split']['ane']
            parts = []
            for device, chunk in [('ane', features[:split]), ('gpu', features[split:])]:
                if len(chunk): parts.append(backend.predict_device(device, chunk))
            expected = {key: np.concatenate([p[key] for p in parts]) for key in OUTPUT_NAMES}
            errors = {key: float(np.max(np.abs(actual[key] - expected[key]))) for key in OUTPUT_NAMES}
            assert max(errors.values()) == 0
            report['requests'].append({'count': count, 'split': split, 'errors': errors})
            publish()
        report['backend'] = backend.stats()
    finally:
        backend.close()
    assert all(not p.is_alive() for p in backend.runtime.processes.values())
    # Same production server used by selfplay/evaluation; no benchmark scheduler.
    for repeat in range(2):
        result = run_one(model, config, sequences, report['checkpoint'], {'name': 'production'}, jobs=8)
        stats = result['inference']['model']
        assert stats['scheduler'] == 'independent-device-queues'
        assert stats['device_batch_sizes'] == {'ane': 16, 'gpu': 16}
        assert stats['coreml']['gpu_layout'] == 'linear'
        assert all(stats['device_dispatches'][d] > 0 for d in ('ane', 'gpu'))
        report['search'].append(result)
        print(json.dumps({'production_search_seconds': result['seconds'], 'stats': stats}), flush=True)
        publish()
    smoke = load_config('configs/smoke.yaml')
    smoke.train.backend = 'mlx'
    root = Path(mkdtemp(prefix='async-production-loop-'))
    events = []
    run_pipeline(smoke, torch.device('cpu'), root, iterations=2, selfplay_games=2, train_steps=1,
                 eval_games=2, selfplay_workers=2, eval_workers=2, report=events.append,
                 evaluator_options={'backend': 'coreml', 'coreml_batch_size': 16,
                                    'coreml_cache_dir': str(root / 'coreml')})
    _, _, learner = load_checkpoint(root / 'learner.pt', torch.device('cpu'))
    assert learner['step'] == 2
    summaries = [e for e in events if e.get('event') == 'inference_summary']
    assert summaries and all(v['scheduler'] == 'independent-device-queues'
                             for e in summaries for v in e['models'].values())
    records = [json.loads((root / f'iteration-{n:04d}.json').read_text()) for n in (1, 2)]
    for record in records:
        assert record['coreml_device_batch_size'] == 16 and record['coreml_gpu_layout'] == 'linear'
        stats = record['evaluation']['inference']
        assert set(stats) == {'candidate', 'baseline'}
        for values in stats.values():
            assert values['scheduler'] == 'independent-device-queues'
            assert values['device_batch_sizes'] == {'ane': 16, 'gpu': 16}
            assert values['coreml']['gpu_layout'] == 'linear'
    import multiprocessing
    assert not any(p.name.startswith('coreml-') for p in multiprocessing.active_children())
    report['smoke'] = {'directory': str(root), 'learner_step': 2, 'inference_summaries': summaries,
                       'evaluation_inference': [r['evaluation']['inference'] for r in records],
                       'processes_reaped': True}
    assert model_version(report['checkpoint']) == report['sha256']
    report['completed'] = True
    publish()


if __name__ == '__main__':
    main()
