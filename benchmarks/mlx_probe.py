"""Experimental immutable-weight MLX GPU inference comparison."""
import argparse
from pathlib import Path
import json
import statistics
import time
import numpy as np
import torch
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import ExportNetwork, CoreMLBackend, OUTPUT_NAMES
from benchmarks.throughput import positions, softmax


class MLXNetwork:
    def __init__(self, model, size, dtype='float32', compiled=True):
        import mlx.core as mx
        self.mx, self.size, self.config = mx, size, model.config
        self.dtype = getattr(mx, dtype)
        self.weights = {name: mx.array(value.detach().cpu().numpy()).astype(self.dtype)
                        for name, value in model.state_dict().items()}
        fixed = ExportNetwork(model, size)
        self.position = mx.array(fixed.position.numpy()).astype(self.dtype)
        self.bias = mx.array(fixed.attention_bias.numpy()).astype(self.dtype)
        self.stem = self.weights['stem.weight'].transpose(0, 2, 3, 1)
        mx.eval(self.weights, self.position, self.bias, self.stem)
        self.forward = mx.compile(self._forward) if compiled else self._forward

    def linear(self, x, name):
        return x @ self.weights[name + '.weight'].T + self.weights[name + '.bias']

    def norm(self, x, name):
        return self.mx.fast.layer_norm(x, self.weights[name + '.weight'], self.weights[name + '.bias'], eps=1e-5)

    def silu(self, x):
        return x * self.mx.sigmoid(x)

    def attention(self, q, k, v, local):
        return self.mx.fast.scaled_dot_product_attention(
            q, k, v, scale=q.shape[-1] ** -.5, mask=self.bias if local else None)

    def _forward(self, features):
        mx, config = self.mx, self.config
        b = features.shape[0]
        t, d, heads = self.size**2 + 1, config.width, config.heads
        x = mx.conv2d(features.transpose(0, 2, 3, 1), self.stem, padding=1) + self.weights['stem.bias']
        x = x.reshape(b, t-1, d) + self.position
        x = mx.concatenate((x, mx.broadcast_to(self.weights['pass_token'], (b, 1, d))), axis=1)
        for i in range(config.layers):
            prefix = f'blocks.{i}'
            h = self.norm(x, prefix + '.norm1')
            qkv = h @ self.weights[prefix + '.attention.in_proj_weight'].T + self.weights[prefix + '.attention.in_proj_bias']
            q, k, v = [part.reshape(b, t, heads, d//heads).transpose(0, 2, 1, 3)
                       for part in mx.split(qkv, 3, axis=-1)]
            h = self.attention(q, k, v, bool((i+1) % config.global_every))
            h = h.transpose(0, 2, 1, 3).reshape(b, t, d)
            x = x + self.linear(h, prefix + '.attention.out_proj')
            a, c = mx.split(self.linear(self.norm(x, prefix + '.norm2'), prefix + '.up'), 2, axis=-1)
            x = x + self.linear(self.silu(a)*c, prefix + '.down')
        x = self.norm(x, 'norm')
        pooled = x.mean(axis=1)
        score = self.linear(pooled, 'score')
        moves = self.linear(pooled, 'moves').squeeze(-1)
        return (self.linear(x, 'policy').squeeze(-1), self.linear(self.silu(self.linear(pooled, 'value.0')), 'value.2'),
                score[:, 0], mx.clip(score[:, 1], -8, 8),
                self.linear(x[:, :-1], 'ownership').reshape(b, self.size, self.size, 3),
                mx.logaddexp(moves, mx.zeros_like(moves)))

    def predict(self, features):
        outputs = self.forward(self.mx.array(features).astype(self.dtype))
        self.mx.eval(outputs)
        return {key: np.array(value.astype(self.mx.float32)) for key, value in zip(OUTPUT_NAMES, outputs)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--batches', type=int, nargs='+', default=[16, 64])
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, config, _ = load_checkpoint('runs/transfer-19x19/initial.pt', torch.device('cpu'))
    sgf = next(Path('runs/transfer-19x19/replay').glob('*.sgf'))
    boards, _ = positions(config, sgf)
    samples = np.stack([board.features() for board in boards])
    with torch.inference_mode():
        reference = {key: value.numpy() for key, value in model(torch.from_numpy(samples)).items()}
    variants = {dtype: MLXNetwork(model, 19, dtype) for dtype in ('float32', 'float16')}
    results = []
    destination = Path(args.output)
    for count in args.batches:
        indices = np.arange(count) % len(samples)
        features = samples[indices]
        coreml = CoreMLBackend(model, count, layout='auto')
        coreml.prepare(19)
        backends = {'coreml': coreml, **variants}
        records = {}
        for name, backend in backends.items():
            start = time.perf_counter()
            outputs = backend.predict(features)
            row = {'backend': name, 'batch': count, 'startup_seconds': time.perf_counter() - start,
                   'errors': {key: float(np.max(np.abs(outputs[key]-reference[key][indices]))) for key in OUTPUT_NAMES},
                   'probability_errors': {key:float(np.max(np.abs(softmax(outputs[key])-softmax(reference[key][indices]))))
                                          for key in ('policy_logits','value_logits','ownership_logits')},
                   'seconds': []}
            records[name] = row
            results.append(row)
            for _ in range(2): backend.predict(features)
            print(json.dumps({'ready':row}),flush=True)
        for repeat in range(11):
            order = list(backends) if repeat%2 else list(reversed(backends))
            for name in order:
                start=time.perf_counter();backends[name].predict(features)
                records[name]['seconds'].append(time.perf_counter()-start)
        for name,row in records.items():
            row['median_ms'] = statistics.median(row['seconds'])*1000
            print(json.dumps({'completed':row}),flush=True)
        destination.write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__': main()
