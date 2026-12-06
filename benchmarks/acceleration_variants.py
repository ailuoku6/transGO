"""Opt-in frozen-model candidates. Never used by production defaults.

Includes exact head grouping, GPU export layouts, isolated MLX SDPA, and
a fused Metal online-softmax attention kernel with exact 2D neighborhoods.
"""
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork
from benchmarks.mlx_probe import MLXNetwork

CACHE = Path('runs/acceleration-experiments/packages')


class HeadGroupedNetwork(ChannelFirstNetwork):
    def __init__(self, model, size, batch, group):
        super().__init__(model, size, batch, split_projections=batch == 64)
        if group < 1 or self.heads % group:
            raise ValueError('head group must divide head count')
        self.group = group

    def forward(self, features):
        b, d, t = self.batch_size, self.net.config.width, self.tokens
        x = self.net.stem(features).reshape(b, d, 1, t - 1) + self.position.T[None, :, None, :]
        x = torch.cat((x, self.net.pass_token.transpose(1, 2).unsqueeze(2).expand(b, -1, -1, -1)), dim=-1)
        for index, block in enumerate(self.net.blocks):
            h = self.norm(x, block.norm1)
            if self.split_projections:
                q, k, v = [F.conv2d(h, w[:, :, None, None], bias) for w, bias in zip(
                    block.attention.in_proj_weight.chunk(3, 0), block.attention.in_proj_bias.chunk(3, 0))]
            else:
                q, k, v = F.conv2d(h, block.attention.in_proj_weight[:, :, None, None], block.attention.in_proj_bias).chunk(3, 1)
            q, k, v = [a.reshape(b, self.heads, self.head_dim, t) for a in (q, k, v)]
            parts = []
            for start in range(0, self.heads, self.group):
                qs, ks, vs = [a[:, start:start + self.group] for a in (q, k, v)]
                scores = (qs.transpose(-2, -1) * self.head_dim ** -.5) @ ks
                if (index + 1) % self.net.config.global_every:
                    scores = scores + self.attention_bias
                parts.append((scores.softmax(-1) @ vs.transpose(-2, -1)).transpose(-2, -1))
            h = torch.cat(parts, dim=1).reshape(b, d, 1, t)
            x = x + self.linear(h, block.attention.out_proj)
            h = self.norm(x, block.norm2)
            if self.split_projections:
                a, c = [F.conv2d(h, w[:, :, None, None], bias) for w, bias in zip(
                    block.up.weight.chunk(2, 0), block.up.bias.chunk(2, 0))]
            else:
                a, c = self.linear(h, block.up).chunk(2, 1)
            x = x + self.linear(F.silu(a) * c, block.down)
        x = self.norm(x, self.net.norm)
        pooled = x.mean(-1, keepdim=True)
        score = self.linear(pooled, self.net.score).flatten(1)
        value = self.linear(F.silu(self.linear(pooled, self.net.value[0])), self.net.value[2]).flatten(1)
        return (self.linear(x, self.net.policy).reshape(b, t), value, score[:, 0], score[:, 1].clamp(-8, 8),
                self.linear(x[..., :-1], self.net.ownership).squeeze(2).transpose(1, 2).reshape(b, self.board_size, self.board_size, 3),
                F.softplus(self.linear(pooled, self.net.moves).reshape(b)))


def export_variant(model, batch, variant):
    if variant in ('channel', 'linear', 'linear_sdpa'):
        backend = CoreMLBackend(model, batch, layout='auto' if variant == 'channel' else 'linear',
                                attention='sdpa_global' if variant == 'linear_sdpa' else 'explicit')
        return str(backend.export_package(19, batch).resolve())
    if not variant.startswith('heads'):
        raise ValueError(variant)
    group = int(variant[5:])
    base = CoreMLBackend(model, batch, layout='auto')
    # HeadGroupedNetwork v1; separate from unrelated GPU experiments below.
    signature = 'bb9514f06030'
    CACHE.mkdir(parents=True, exist_ok=True)
    package = CACHE / f'{base.fingerprint}-{variant}-{signature}.mlpackage'
    if not package.exists():
        ct = base.ct
        network = HeadGroupedNetwork(model, 19, batch, group).eval()
        features = torch.zeros(batch, model.config.channels, 19, 19)
        with torch.inference_mode():
            traced = torch.jit.trace(network, features, check_trace=False)
        converted = ct.convert(traced, convert_to='mlprogram',
            minimum_deployment_target=ct.target.macOS13,
            inputs=[ct.TensorType(name='features', shape=features.shape, dtype=np.float32)],
            outputs=[ct.TensorType(name=name, dtype=np.float32) for name in OUTPUT_NAMES],
            compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
        converted.save(str(package))
    return str(package.resolve())


# One SIMD group per query: FP32 dot/reduction and online stable softmax.
# QK, normalization and AV are fused, with no T*T score tensor.
# This portable SIMD prototype deliberately does not claim TensorOps matrix use.
METAL_ATTENTION = r'''
    uint lane = thread_position_in_grid.x % 32;
    uint row = thread_position_in_grid.x / 32;
    if (row >= ROWS) return;
    uint query = row % TOKENS;
    uint base = (row / TOKENS) * TOKENS * 32;
    if (LOCAL && query == N * N) {
        out[row * 32 + lane] = v[base + query * 32 + lane];
        return;
    }
    float qvalue = float(q[row * 32 + lane]) * 0.1767766952966369f;
    float maximum = -INFINITY, denominator = 0.0f, accumulator = 0.0f;
    int qr = int(query) / N, qc = int(query) % N;
    int begin_r = LOCAL ? max(0, qr - RADIUS) : 0;
    int end_r = LOCAL ? min(N - 1, qr + RADIUS) : 0;
    for (int r = begin_r; r <= end_r; ++r) {
        int begin_c = LOCAL ? max(0, qc - RADIUS) : 0;
        int end_c = LOCAL ? min(N - 1, qc + RADIUS) : TOKENS - 1;
        for (int c = begin_c; c <= end_c; ++c) {
            uint key = LOCAL ? r * N + c : c;
            uint address = base + key * 32 + lane;
            float score = simd_sum(qvalue * float(k[address]));
            float next_max = max(maximum, score);
            float old_scale = exp(maximum - next_max);
            float new_scale = exp(score - next_max);
            denominator = denominator * old_scale + new_scale;
            accumulator = accumulator * old_scale + new_scale * float(v[address]);
            maximum = next_max;
        }
    }
    out[row * 32 + lane] = T(accumulator / denominator);
'''


class ExperimentalMLX(MLXNetwork):
    def __init__(self, model, size, mode='default', dtype='float16'):
        self.mode = mode
        self.kernel = None
        super().__init__(model, size, dtype, compiled=True)

    def attention(self, q, k, v, local):
        mx = self.mx
        if self.mode == 'fused_pad':
            dimension = q.shape[-1]
            if dimension != 32:
                raise ValueError('padding probe expects head_dim=32')
            padded = [mx.pad(a, [(0, 0), (0, 0), (0, 0), (0, 32)]) for a in (q, k, v)]
            result = mx.fast.scaled_dot_product_attention(*padded, scale=dimension ** -.5,
                mask=self.bias if local else None, force_fused=True)
            return result[..., :dimension]
        if self.mode in ('metal_local', 'metal_all') and (local or self.mode == 'metal_all'):
            if q.shape[-1] != 32:
                raise ValueError('SIMD prototype requires head_dim=32')
            if self.kernel is None:
                self.kernel = mx.fast.metal_kernel(name='go_fused_attention', input_names=['q', 'k', 'v'],
                    output_names=['out'], source=METAL_ATTENTION)
            rows = q.shape[0] * q.shape[1] * q.shape[2]
            return self.kernel(inputs=[mx.contiguous(a) for a in (q, k, v)],
                template=[('T', q.dtype), ('N', self.size), ('TOKENS', q.shape[2]),
                          ('ROWS', rows), ('LOCAL', local), ('RADIUS', self.config.window // 2)],
                grid=(rows * 32, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[q.shape], output_dtypes=[q.dtype])[0]
        options = {'force_fused': True} if self.mode == 'fused' else {}
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -.5,
            mask=self.bias if local else None, **options)


class CoreMLPredictor:
    def __init__(self, packages, device):
        import coremltools as ct
        unit = ct.ComputeUnit.CPU_AND_NE if device == 'ane' else ct.ComputeUnit.CPU_AND_GPU
        self.models = {int(size): ct.models.MLModel(path, compute_units=unit) for size, path in packages.items()}

    def predict(self, features):
        from transformer_go.coreml_dual import _predict
        return _predict(self.models, features)[0]


def compare_outputs(actual, expected, legal=None):
    from benchmarks.throughput import softmax
    raw, probabilities = {}, {}
    for name in OUTPUT_NAMES:
        if actual[name].shape != expected[name].shape or not np.isfinite(actual[name]).all():
            raise ValueError(f'invalid output {name}')
        raw[name] = float(np.max(np.abs(actual[name] - expected[name])))
    for name in ('policy_logits', 'value_logits', 'ownership_logits'):
        a, b = actual[name], expected[name]
        if name == 'policy_logits' and legal is not None:
            a, b = np.where(legal, a, -np.inf), np.where(legal, b, -np.inf)
        probabilities[name] = float(np.max(np.abs(softmax(a) - softmax(b))))
    # Relative to the existing FP16 engine, not a proof of playing-strength parity.
    passed = (max(probabilities.values()) <= .005 and raw['score_mean'] <= .003
              and raw['moves_left'] <= .003 and raw['score_logvar'] <= .02)
    return {'raw': raw, 'probabilities': probabilities, 'passed': passed,
            'bitwise_equal': all(np.array_equal(actual[n], expected[n]) for n in OUTPUT_NAMES)}


def timed(predictor, features):
    began = time.perf_counter()
    result = predictor.predict(features)
    return time.perf_counter() - began, result
