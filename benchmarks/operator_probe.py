"""Frozen-weight Core ML operator rewrites; no production defaults changed.

Static compute-plan costs are estimates, not measured per-op latency. Every
candidate is measured as a complete network with independent numeric checks.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.throughput import positions, softmax
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork


class OperatorNetwork(ChannelFirstNetwork):
    def __init__(self, model, board_size, batch_size, mode):
        super().__init__(model, board_size, batch_size)
        self.mode = mode
        self.register_buffer('local_disallowed', torch.isneginf(self.attention_bias))
        if mode in ('local_tiles', 'local_tiles_slice'):
            # 5x5 queries with a window//2 halo. Every valid query keeps
            # exactly its original Chebyshev neighborhood. Pass stays isolated.
            tile, radius = 5, self.net.config.window // 2
            self.tile_count = ((board_size + tile - 1) // tile) ** 2
            self.tile_queries, self.tile_keys = tile ** 2, (tile + 2 * radius) ** 2
            qi, ki, masks, restore = [], [], [], {}
            for row in range(0, board_size, tile):
                for col in range(0, board_size, tile):
                    queries = [(row + a, col + b) for a in range(tile) for b in range(tile)]
                    keys = [(row + a, col + b) for a in range(-radius, tile + radius) for b in range(-radius, tile + radius)]
                    def valid(point): return 0 <= point[0] < board_size and 0 <= point[1] < board_size
                    for point in queries:
                        if valid(point): restore[point] = len(qi)
                        qi.append(point[0] * board_size + point[1] if valid(point) else board_size ** 2)
                    ki.extend(a * board_size + b if valid((a, b)) else board_size ** 2 for a, b in keys)
                    mask = np.full((len(queries), len(keys)), -np.inf, dtype=np.float32)
                    for i, q in enumerate(queries):
                        if not valid(q):
                            mask[i, 0] = 0  # Discarded padded query: avoid all-infinite softmax.
                        else:
                            for j, k in enumerate(keys):
                                if valid(k) and max(abs(q[0]-k[0]), abs(q[1]-k[1])) <= radius:
                                    mask[i, j] = 0
                    masks.append(mask)
            self.register_buffer('tile_q_indices', torch.tensor(qi, dtype=torch.long))
            self.register_buffer('tile_k_indices', torch.tensor(ki, dtype=torch.long))
            self.register_buffer('tile_restore', torch.tensor([restore[(r, c)] for r in range(board_size) for c in range(board_size)], dtype=torch.long))
            bias = torch.from_numpy(np.stack(masks))[None].expand(self.heads, -1, -1, -1)
            self.register_buffer('tile_bias', bias.reshape(1, self.heads * self.tile_count, self.tile_queries, self.tile_keys))

    def tiled_attention(self, q, k, v):
        if self.mode == 'local_tiles_slice':
            from benchmarks.local_tile_slices import tiled_attention_with_slices
            return tiled_attention_with_slices(self, q, k, v)
        b, h, d, tiles = self.batch_size, self.heads, self.head_dim, self.tile_count
        qt = q.index_select(-1, self.tile_q_indices).reshape(b, h, d, tiles, self.tile_queries)
        qt = qt.permute(0, 1, 3, 4, 2).reshape(b, h * tiles, self.tile_queries, d)
        kt = k.index_select(-1, self.tile_k_indices).reshape(b, h, d, tiles, self.tile_keys)
        kt = kt.permute(0, 1, 3, 2, 4).reshape(b, h * tiles, d, self.tile_keys)
        vt = v.index_select(-1, self.tile_k_indices).reshape(b, h, d, tiles, self.tile_keys)
        vt = vt.permute(0, 1, 3, 4, 2).reshape(b, h * tiles, self.tile_keys, d)
        weights = ((qt * d ** -0.5) @ kt) + self.tile_bias
        result = (weights.softmax(-1) @ vt).reshape(b, h, tiles, self.tile_queries, d)
        result = result.permute(0, 1, 4, 2, 3).reshape(b, h, d, tiles * self.tile_queries)
        result = result.index_select(-1, self.tile_restore)
        return torch.cat((result, v[..., -1:]), dim=-1).reshape(b, h * d, 1, self.tokens)

    def forward(self, features):
        b, d, t = self.batch_size, self.net.config.width, self.tokens
        x = self.net.stem(features).reshape(b, d, 1, t - 1) + self.position.T[None, :, None, :]
        x = torch.cat((x, self.net.pass_token.transpose(1, 2).unsqueeze(2).expand(b, -1, -1, -1)), dim=-1)
        for index, block in enumerate(self.net.blocks):
            h = self.norm(x, block.norm1)
            if self.mode in ('split_qkv', 'split_projections'):
                q, k, v = [F.conv2d(h, weight[:, :, None, None], bias) for weight, bias in zip(
                    block.attention.in_proj_weight.chunk(3, 0), block.attention.in_proj_bias.chunk(3, 0))]
            else:
                q, k, v = F.conv2d(h, block.attention.in_proj_weight[:, :, None, None], block.attention.in_proj_bias).chunk(3, 1)
            q, k, v = [a.reshape(b, self.heads, self.head_dim, t) for a in (q, k, v)]
            bias = self.attention_bias if (index + 1) % self.net.config.global_every else None
            if self.mode in ('local_tiles', 'local_tiles_slice') and bias is not None:
                h = self.tiled_attention(q, k, v)
            elif self.mode in ('key_major', 'channel_softmax'):
                # Scores [batch,heads,key,query], then AV directly returns
                # [batch,heads,channels,query] without a final transpose.
                weights = k.transpose(-2, -1) @ (q * self.head_dim ** -0.5)
                if bias is not None:
                    weights = weights + bias.T
                if self.mode == 'channel_softmax':
                    weights = weights.transpose(1, 2).softmax(1).transpose(1, 2)
                else:
                    weights = weights.softmax(-2)
                h = (v @ weights).reshape(b, d, 1, t)
            else:
                weights = (q.transpose(-2, -1) * self.head_dim ** -0.5) @ k
                if bias is not None:
                    weights = weights.masked_fill(self.local_disallowed, -torch.inf) if self.mode == 'masked_fill' else weights + bias
                h = (weights.softmax(-1) @ v.transpose(-2, -1)).transpose(-2, -1).reshape(b, d, 1, t)
            x = x + self.linear(h, block.attention.out_proj)
            h = self.norm(x, block.norm2)
            if self.mode in ('split_ffn', 'split_projections'):
                weight_a, weight_c = block.up.weight.chunk(2, 0)
                bias_a, bias_c = block.up.bias.chunk(2, 0)
                a = F.conv2d(h, weight_a[:, :, None, None], bias_a)
                c = F.conv2d(h, weight_c[:, :, None, None], bias_c)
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


def channel_norm(program):
    """Keep native LayerNorm, move its axis across inverse transposes."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil.scope import ScopeInfo
    count = 0
    for function in program.functions.values():
        with function:
            for norm in list(function.operations):
                if norm.op_type != 'layer_norm':
                    continue
                before = norm.x.op
                children = list(norm.outputs[0].child_ops)
                if before.op_type != 'transpose' or len(children) != 1 or children[0].op_type != 'transpose':
                    continue
                after = children[0]
                if not (np.array_equal(before.perm.val, [0, 2, 3, 1]) and
                        np.array_equal(after.perm.val, [0, 3, 1, 2]) and
                        list(norm.axes.val) in ([-1], [3])):
                    continue
                with mb.scope(*[ScopeInfo(source=source, data=data) for source, data in norm.scopes.items()]):
                    result = mb.layer_norm(x=before.x, axes=[1], gamma=norm.gamma,
                                           beta=norm.beta, epsilon=norm.epsilon,
                                           name=after.outputs[0].name + '_channel', before_op=after)
                function.replace_uses_of_var_after_op(after, after.outputs[0], result)
                function.remove_ops([after, norm])
                if not before.outputs[0].child_ops and before.outputs[0] not in function.outputs:
                    function.remove_ops([before])
                count += 1
    if count == 0:
        raise RuntimeError('no native LayerNorm transpose patterns found')
    program.validate()
    return count


def plan_report(ct, compiled):
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        compiled.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
    counts, costs, devices, rows = Counter(), Counter(), defaultdict(Counter), []
    for function in plan.model_structure.program.functions.values():
        for op in function.block.operations:
            counts[op.operator_name] += 1
            cost = plan.get_estimated_cost_for_mlprogram_operation(op)
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            weight = cost.weight if cost else 0.0
            costs[op.operator_name] += weight
            devices[op.operator_name][type(usage.preferred_compute_device).__name__ if usage else 'unknown'] += 1
            if weight:
                rows.append({'operator': op.operator_name, 'output': [v.name for v in op.outputs], 'estimated_weight': weight})
    return {'evidence': 'static_estimate_not_runtime_profile', 'counts': dict(counts),
            'estimated_weights': dict(costs), 'devices': {k: dict(v) for k, v in devices.items()},
            'largest_estimates': sorted(rows, key=lambda row: -row['estimated_weight'])[:25]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--modes', nargs='+', default=['key_major', 'channel_softmax', 'split_ffn', 'channel_norm'],
                        choices=['key_major', 'channel_softmax', 'split_ffn', 'channel_norm',
                                 'split_qkv', 'split_projections', 'masked_fill', 'local_tiles', 'local_tiles_slice'])
    parser.add_argument('--repetitions', type=int, default=11)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.batch < 1 or args.repetitions < 3:
        parser.error('use a positive batch and at least three repetitions')
    import coremltools as ct
    torch.set_num_threads(2)
    checkpoint = 'runs/transfer-19x19/initial.pt'
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    boards, _ = positions(config, next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    samples = np.stack([board.features() for board in boards])
    features = samples[np.arange(args.batch) % len(samples)]
    base = CoreMLBackend(model, args.batch, layout='auto', split_projections=False)
    compiled_base = base._load_model(19)
    baseline = compiled_base.predict({'features': features})
    report = {'checkpoint_sha256': model_version(checkpoint), 'batch': args.batch,
              'board_plies': [b.move_number for b in boards],
              'baseline_plan': plan_report(ct, compiled_base), 'records': {}}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        destination.write_text(json.dumps(report, indent=2) + '\n')

    publish()
    print(json.dumps({'baseline_plan': report['baseline_plan']}), flush=True)
    for mode in args.modes:
        record = {'torch_comparison_stage': 'before_mil_rewrite' if mode == 'channel_norm' else 'final_graph'}
        report['records'][mode] = record
        try:
            graph = OperatorNetwork(model, 19, args.batch, mode).eval()
            with torch.inference_mode():
                cpu_reference = ChannelFirstNetwork(model, 19, len(samples)).eval()(torch.from_numpy(samples))
                cpu_result = OperatorNetwork(model, 19, len(samples), mode).eval()(torch.from_numpy(samples))
                record['torch_errors'] = {key: float((a-b).abs().max()) for key, a, b in zip(OUTPUT_NAMES, cpu_reference, cpu_result)}
            # Hash experiment source too: never reuse a graph from a different rewrite.
            signature = hashlib.sha256(Path(__file__).read_bytes() +
                Path(__file__).with_name('local_tile_slices.py').read_bytes()).hexdigest()[:10]
            package = Path('runs/coreml') / f'ops-{base.fingerprint}-{mode}-{signature}.mlpackage'
            record['package'] = str(package)
            if not package.exists():
                with torch.inference_mode():
                    traced = torch.jit.trace(graph, torch.from_numpy(features), check_trace=False)
                options = dict(minimum_deployment_target=ct.target.macOS13,
                    inputs=[ct.TensorType(name='features', shape=features.shape, dtype=np.float32)],
                    outputs=[ct.TensorType(name=name, dtype=np.float32) for name in OUTPUT_NAMES],
                    compute_precision=ct.precision.FLOAT16)
                if mode == 'channel_norm':
                    program = ct.convert(traced, convert_to='milinternal', **options)
                    record['rewritten_norms'] = channel_norm(program)
                    converted = ct.convert(program, convert_to='mlprogram',
                        minimum_deployment_target=ct.target.macOS13, compute_units=ct.ComputeUnit.CPU_AND_NE,
                        compute_precision=ct.precision.FLOAT16, skip_model_load=True)
                else:
                    converted = ct.convert(traced, convert_to='mlprogram', **options,
                        compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
                converted.save(str(package))
            compiled = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
            actual = compiled.predict({'features': features})
            record['max_abs_errors'] = {key: float(np.max(np.abs(actual[key]-baseline[key]))) for key in OUTPUT_NAMES}
            record['probability_errors'] = {key: float(np.max(np.abs(softmax(actual[key])-softmax(baseline[key]))))
                for key in ('policy_logits', 'value_logits', 'ownership_logits')}
            record['plan'] = plan_report(ct, compiled)
            functions = {'baseline': lambda: compiled_base.predict({'features': features}),
                         'candidate': lambda: compiled.predict({'features': features})}
            for call in functions.values():
                for _ in range(3):
                    call()
            times = {key: [] for key in functions}
            for repeat in range(args.repetitions):
                for key in (list(functions) if repeat % 2 else list(reversed(functions))):
                    started = time.perf_counter()
                    functions[key]()
                    times[key].append(time.perf_counter() - started)
            record['seconds'] = times
            record['median_ms'] = {key: 1000 * statistics.median(values) for key, values in times.items()}
            record['speedup'] = record['median_ms']['baseline'] / record['median_ms']['candidate']
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
        publish()
        print(json.dumps({'mode': mode, **{k: v for k, v in record.items() if k != 'plan'}}), flush=True)


if __name__ == '__main__':
    main()
