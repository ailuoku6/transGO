"""Bounded FP32 training comparison; never saves parameters or replay.

Includes NumPy->device inputs, all losses, backward, clipping, bias-corrected
AdamW and finite checks/metric readback. Excludes replay I/O, sampling, logging
and checkpoint I/O. TorchScript is a forward-dispatch proxy, not a C++ port.
"""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from benchmarks.mlx_training import MLXTrainingNetwork, mlx_losses, make_optimizer
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.data import read_shard, augment
from transformer_go.train import losses


class TorchRunner:
    def __init__(self, model, config, example, scripted=False):
        self.config = config
        self.model = deepcopy(model).to('mps').train()
        if scripted:
            batch = self.batch(example)
            self.model = torch.jit.trace(self.model, (batch['features'], batch['legal']),
                                        strict=False, check_trace=False)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.train.lr,
                                           weight_decay=config.train.weight_decay)
        torch.mps.synchronize()

    def batch(self, arrays):
        return {k: torch.from_numpy(np.ascontiguousarray(v)).to('mps') for k, v in arrays.items()}

    def step(self, arrays, capture=False):
        batch = self.batch(arrays)
        self.optimizer.zero_grad(set_to_none=True)
        metrics = losses(self.model(batch['features'], batch['legal']), batch, self.config.train)
        if not torch.isfinite(metrics['total']):
            raise FloatingPointError('nonfinite Torch loss')
        metrics['total'].backward()
        gradients = {name: value.grad.detach().cpu().numpy().copy() for name, value in self.model.named_parameters()} if capture else None
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip, error_if_nonfinite=True)
        self.optimizer.step()
        values = torch.stack([v.detach() for v in metrics.values()] + [norm.detach()]).cpu().tolist()
        result = dict(zip((*metrics, 'grad_norm'), values))
        if capture:
            result['gradients'] = gradients
            result['parameters'] = {name: p.detach().cpu().numpy().copy() for name, p in self.model.named_parameters()}
        return result


class MLXRunner:
    def __init__(self, model, config, example, compiled=False):
        import mlx.core as mx
        import mlx.optimizers as optim
        self.mx = mx
        self.net = MLXTrainingNetwork(model, config.board_size)
        self.params = self.net.parameters(model)
        self.optimizer = make_optimizer(config.train)
        self.optimizer.init(self.params)
        net, optimizer = self.net, self.optimizer
        def loss_fn(p, batch):
            metrics = mlx_losses(net(p, batch['features'], batch['legal']), batch, config.train)
            return metrics['total'], metrics
        raw_grad = mx.value_and_grad(loss_fn)
        def gradients(p, batch):
            (_, metrics), raw = raw_grad(p, batch)
            clipped, norm = optim.clip_grad_norm(raw, config.train.grad_clip)
            return metrics, raw, clipped, norm
        def update(p, gradients):
            return optimizer.apply_gradients(gradients, p)
        self.grad_fn = mx.compile(gradients) if compiled else gradients
        self.update_fn = mx.compile(update, inputs=self.optimizer.state, outputs=self.optimizer.state) if compiled else update
        mx.eval(self.params, self.optimizer.state)
        mx.synchronize()

    def step(self, arrays, capture=False):
        mx = self.mx
        batch = {k: mx.array(np.ascontiguousarray(v)) for k, v in arrays.items()}
        metrics, raw, clipped, norm = self.grad_fn(self.params, batch)
        # Both guards run before any optimizer update, including compiled mode.
        mx.eval(metrics, clipped, norm)
        values = {k: float(v) for k, v in metrics.items()}
        values['grad_norm'] = float(norm)
        if not all(np.isfinite(v) for v in values.values()):
            raise FloatingPointError('nonfinite MLX loss or gradients')
        self.params = self.update_fn(self.params, clipped)
        mx.eval(self.params, self.optimizer.state)
        mx.synchronize()
        if capture:
            mx.eval(raw)
            values['gradients'] = {k: np.asarray(v).copy() for k, v in raw.items()}
            values['parameters'] = {k: np.asarray(v).copy() for k, v in self.params.items()}
        return values


def difference(reference, actual):
    aa = bb = ab = error = 0.
    maximum, worst = 0., None
    for name, a in reference.items():
        a, b = a.astype(np.float64), actual[name].astype(np.float64)
        delta = a - b
        aa += float(np.sum(a * a)); bb += float(np.sum(b * b)); ab += float(np.sum(a * b))
        error += float(np.sum(delta * delta))
        current = float(np.max(np.abs(delta)))
        if current > maximum: maximum, worst = current, name
    return {'relative_l2_error': (error / max(aa, 1e-30)) ** .5,
            'cosine': ab / max((aa * bb) ** .5, 1e-30), 'max_abs_error': maximum, 'worst_parameter': worst}


def release():
    import mlx.core as mx
    gc.collect()
    torch.mps.empty_cache()
    mx.clear_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=7)
    parser.add_argument('--warmup', type=int, default=2)
    args = parser.parse_args()
    if args.steps < 3 or args.warmup < 1:
        parser.error('at least three measured steps and one warmup required')
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    shard = next(Path('runs/transfer-19x19/replay').glob('*.npz'))
    data, _ = read_shard(shard)
    rng = np.random.default_rng(5601)
    batches = []
    for _ in range(args.steps + args.warmup):
        indices = rng.integers(len(data['value']), size=config.train.batch_size)
        batch = augment({k: np.ascontiguousarray(v[indices]) for k, v in data.items()}, rng, copy=False)
        batches.append(batch)
    initial = {name: p.detach().numpy().copy() for name, p in model.named_parameters()}
    factories = {'torch_eager': lambda: TorchRunner(model, config, batches[0]),
                 'mlx_compiled': lambda: MLXRunner(model, config, batches[0], compiled=True),
                 'torchscript': lambda: TorchRunner(model, config, batches[0], scripted=True),
                 'mlx_eager': lambda: MLXRunner(model, config, batches[0])}
    report = {'checkpoint_sha256': model_version(checkpoint), 'shard': str(shard),
              'board_size': config.board_size, 'batch_size': config.train.batch_size, 'dtype': 'float32',
              'optimizer': {'name': 'AdamW', 'lr': config.train.lr, 'weight_decay': config.train.weight_decay,
                            'betas': [.9, .999], 'eps': 1e-8, 'bias_correction': True, 'fresh_state': True},
              'validation': {}, 'runs': [], 'limitations': __doc__}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    def publish(): output.write_text(json.dumps(report, indent=2) + '\n')
    reference = None
    for name, create in factories.items():
        try:
            runner = create()
            result = runner.step(batches[0], capture=True)
            delta = {key: result['parameters'][key] - initial[key] for key in initial}
            if reference is None: reference = result, delta
            ref, ref_delta = reference
            report['validation'][name] = {
                'losses': {k: v for k, v in result.items() if k not in ('gradients', 'parameters')},
                'loss_abs_errors': {k: abs(result[k] - ref[k]) for k in ref if k not in ('gradients', 'parameters')},
                'gradients': difference(ref['gradients'], result['gradients']),
                'parameter_updates': difference(ref_delta, delta),
                'position_gradient_norm': float(np.linalg.norm(result['gradients']['position.weight'])),
                'stem_gradient_norm': float(np.linalg.norm(result['gradients']['stem.weight']))}
            del runner, result, delta
            release()
        except Exception as error:
            report['validation'][name] = {'error': f'{type(error).__name__}: {error}'}
            publish()
            raise
        publish()
        print(json.dumps({'validation': name, **report['validation'][name]}), flush=True)
    del reference
    for round_index in range(2):
        for name in (list(factories) if round_index == 0 else list(reversed(factories))):
            runner = factories[name]()
            rows = []
            for index, batch in enumerate(batches):
                started = time.perf_counter()
                metrics = runner.step(batch)
                rows.append({'step': index + 1, 'seconds': time.perf_counter() - started, **metrics})
            record = {'round': round_index, 'mode': name, 'rows': rows,
                      'warmup_steps': args.warmup, 'median_seconds': statistics.median(r['seconds'] for r in rows[args.warmup:])}
            report['runs'].append(record)
            del runner
            release()
            publish()
            print(json.dumps({'run': name, 'round': round_index, 'median_seconds': record['median_seconds']}), flush=True)
    report['median_seconds'] = {name: statistics.median(row['seconds'] for run in report['runs'] if run['mode'] == name
        for row in run['rows'][args.warmup:]) for name in factories}
    report['completed'] = True
    publish()
    print(json.dumps({'median_seconds': report['median_seconds']}), flush=True)


if __name__ == '__main__':
    main()
