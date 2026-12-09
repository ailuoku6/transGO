"""Search-only Core ML export and device-order ablations on frozen weights.

Production modules and training checkpoints are never changed. Hardware runs
must explicitly declare whether the user's training remains in the background.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from benchmarks.acceleration_search import ready_worker
from benchmarks.throughput import positions, softmax
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, ExportNetwork, OUTPUT_NAMES
from transformer_go.coreml_dual import DeviceRuntime, DualCoreMLBackend, SEARCH_OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork
from transformer_go.inference import InferenceServer, worker_evaluators
from transformer_go.search import Evaluator, SearchSession, search, choose_action
from transformer_go.config import from_dict
from transformer_go._native import Board
from transformer_go.evaluate import gatekeeper_temperature
from transformer_go.exploration import selfplay_temperature


class SearchOutputs(torch.nn.Module):
    """Trace only the three needed results; conversion eliminates dead branches."""
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, features):
        return self.network(features)[:3]


class SearchExporter(CoreMLBackend):
    def export_package(self, board_size, batch_size):
        # Isolate this experimental export from every production cache key.
        fingerprint = self._fingerprint(batch_size)
        package = self.cache_dir / f'search-heads-v1-{fingerprint}-{board_size}x{board_size}.mlpackage'
        if package.exists():
            return package
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        network = (ChannelFirstNetwork(self.model, board_size, batch_size,
                    split_projections=self.split_projections and board_size == 19 and batch_size == 64)
                   if self.layout == 'channel_first' or self.layout == 'auto' and board_size == 19
                   else ExportNetwork(self.model, board_size, batch_size, attention=self.attention))
        example = torch.zeros(batch_size, self.model.config.channels, board_size, board_size)
        with torch.inference_mode():
            traced = torch.jit.trace(SearchOutputs(network).eval(), example, check_trace=False)
        ct = self.ct
        converted = ct.convert(traced, convert_to='mlprogram',
            minimum_deployment_target=ct.target.macOS13,
            inputs=[ct.TensorType(name='features', shape=example.shape, dtype=np.float32)],
            outputs=[ct.TensorType(name=name, dtype=np.float32) for name in SEARCH_OUTPUT_NAMES],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
        spec = converted.get_spec()
        assert [o.name for o in spec.description.output] == list(SEARCH_OUTPUT_NAMES)
        names = [name.lower() for name in operation_names(spec)]
        assert not any('ownership' in name or 'moves' in name for name in names), names
        with TemporaryDirectory(prefix='search-export-', dir=self.cache_dir) as directory:
            staged = Path(directory) / 'model.mlpackage'
            converted.save(str(staged))
            staged.rename(package)
        return package


def operation_names(spec):
    def walk(block):
        for operation in block.operations:
            yield operation.type
            yield from (output.name for output in operation.outputs)
            for nested in operation.blocks:
                yield from walk(nested)
    for function in spec.mlProgram.functions.values():
        for block in function.block_specializations.values():
            yield from walk(block)


def flexible_predict(models, features, output_names=OUTPUT_NAMES):
    """Same physical buckets/checks as production, for either 3 or 6 outputs."""
    sizes = sorted(models)
    output, timings = None, []
    for start in range(0, len(features), sizes[-1]):
        chunk = features[start:start + sizes[-1]]
        size = next(n for n in sizes if n >= len(chunk))
        if len(chunk) == size:
            inputs = np.ascontiguousarray(chunk)
        else:
            inputs = np.zeros((size, *features.shape[1:]), np.float32)
            inputs[:len(chunk)] = chunk
        began = time.perf_counter()
        values = models[size].predict({'features': inputs})
        elapsed = time.perf_counter() - began
        if not set(output_names) <= values.keys():
            raise ValueError('requested outputs missing from experimental model')
        if output is None:
            output = {key: np.empty((len(features), *np.shape(values[key])[1:]), np.float32)
                      for key in output_names}
        for key, raw in values.items():
            value = np.asarray(raw, np.float32)
            if value.shape[0] != size or not np.isfinite(value).all():
                raise RuntimeError(f'invalid experimental Core ML output: {key}')
            if key in output:
                output[key][start:start + len(chunk)] = value[:len(chunk)]
        timings.append((size, len(chunk), elapsed))
    return output, timings


def device_main(connection, device):
    # Restrict the alternative predictor to these experiment-owned children.
    import transformer_go.coreml_dual as implementation
    implementation._predict = flexible_predict
    original = flexible_predict

    def predict(models, features, output_names=None):
        # Production load/warmup asks for all outputs. A three-head package
        # advertises its actual output contract; regular requests stay strict.
        if output_names is None:
            output_names = tuple(o.name for o in next(iter(models.values())).get_spec().description.output)
        return original(models, features, output_names)

    implementation._predict = predict
    implementation._device_main(connection, device)


class ExperimentalBackend(DualCoreMLBackend):
    def __init__(self, model, variant, runtime, cache_dir):
        super().__init__(model, 16, layout='auto', adaptive=True)
        self.variant = variant
        self.runtime = runtime
        exporter = SearchExporter if variant == 'three' else CoreMLBackend
        directory = cache_dir if variant == 'three' else 'runs/coreml'
        self.ane_exporter = exporter(model, 16, directory, layout='auto', adaptive=True)
        self.gpu_exporter = exporter(model, 16, directory, layout='linear', adaptive=True)

    def _prepare(self, board_size):
        if self._closed:
            raise RuntimeError('experimental backend closed')
        if board_size in self._keys:
            return
        key = f'{self._owner}:{board_size}'
        payloads = {device: (key, {n: str(exporter.export_package(board_size, n).resolve())
                                  for n in self.batch_sizes}, board_size, self.model.config.channels)
                    for device, exporter in [('ane', self.ane_exporter), ('gpu', self.gpu_exporter)]}
        costs = self.runtime.call('load', payloads, timeout=900)
        self._keys[board_size], self._costs[board_size] = key, costs

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._keys and not self.runtime.closed:
            self.runtime.call('unload', {d: list(self._keys.values()) for d in ('ane', 'gpu')})
        self.ane_exporter.close()
        self.gpu_exporter.close()


_WORKER = None


def init_worker(channels, raw, phase, moves):
    global _WORKER
    torch.set_num_threads(1)
    keys = ('selfplay',) if phase == 'selfplay' else ('candidate', 'baseline')
    _WORKER = worker_evaluators(channels, keys), from_dict(raw), phase, moves


def play(index):
    evaluators, config, phase, moves = _WORKER
    rng = np.random.default_rng(42000 + index * 100)
    board = Board(config.board_size, config.komi, config.rules)
    sessions = [SearchSession() for _ in evaluators]
    rows = []
    for move in range(moves):
        chosen = 0 if phase == 'selfplay' else (move + index) % 2
        result = search(board, evaluators[chosen], config.search, seed=int(rng.integers(2**31)),
            noise=phase == 'selfplay', min_moves=200 if phase == 'selfplay' else 0,
            score_utility=.05, session=sessions[chosen], shaped_noise=phase == 'selfplay',
            policy_correction=phase == 'selfplay')
        temperature = (selfplay_temperature(move, board.size, 'katago', config.search.temperature_moves)
                       if phase == 'selfplay' else gatekeeper_temperature(move, board.size))
        policy = result['selection_policy'] if phase == 'selfplay' else result['visits']
        action = choose_action(policy, temperature, rng)
        rows.append({'move': move, 'action': action, 'value': result['value'],
                     'simulations': result['simulations'],
                     'new_simulations': result['new_simulations'],
                     'reused_simulations': result['reused_simulations'],
                     'policy_sha256': hashlib.sha256(np.asarray(policy, np.float64).tobytes()).hexdigest()})
        assert result['simulations'] >= config.search.simulations == 400
        board = board.play(action)
        for session in sessions:
            session.advance(action)
        if board.terminal():
            break
    return rows


def fixture(checkpoint):
    model, config, _ = load_checkpoint(checkpoint, torch.device('cpu'))
    paths = sorted(Path('runs/transfer-19x19/replay').glob('*.sgf'), key=lambda p: (-p.stat().st_size, p.name))[:8]
    boards = [board for path in paths for board in positions(config, path)[0]]
    return model, config, np.stack([b.features() for b in boards]), np.asarray([b.legal_mask() for b in boards], bool), paths


def cpu_check(model, samples):
    original = deepcopy(model.state_dict())
    training = model.training
    requires_grad = [p.requires_grad for p in model.parameters()]
    records = []
    for layout in ('linear', 'channel_first'):
        for count in (1, 8, 16):
            network = (ExportNetwork(model, 19, count) if layout == 'linear'
                       else ChannelFirstNetwork(model, 19, count))
            inputs = torch.from_numpy(samples[np.arange(count) % len(samples)])
            with torch.inference_mode():
                expected = network(inputs)
                candidate = SearchOutputs(network)
                actual = candidate(inputs)
                traced = torch.jit.trace(candidate, inputs, check_trace=False)
                exported = traced(inputs)
            for a, b, c in zip(actual, expected, exported):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(c, b, rtol=0, atol=0)
            graph = traced.inlined_graph
            torch._C._jit_pass_dce(graph)
            text = str(graph)
            assert 'name="ownership"' not in text and 'name="moves"' not in text
            records.append({'layout': layout, 'batch': count, 'bitwise_equal': True,
                            'traced_bitwise_equal': True, 'unused_branches_removed': True})
    assert model.training == training
    assert [p.requires_grad for p in model.parameters()] == requires_grad
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    return {'records': records, 'training_model_unchanged': True}


def comparison(expected, actual, legal):
    errors = {key: float(np.max(np.abs(expected[key] - actual[key]))) for key in SEARCH_OUTPUT_NAMES}
    bitwise = all(np.array_equal(expected[k], actual[k]) for k in SEARCH_OUTPUT_NAMES)
    def masked(value):
        return softmax(np.where(legal, value, -np.inf))
    probability = {'policy': float(np.max(np.abs(masked(expected['policy_logits']) - masked(actual['policy_logits'])))),
                   'wdl': float(np.max(np.abs(softmax(expected['value_logits']) - softmax(actual['value_logits']))))}
    return {'max_absolute_errors': errors, 'max_probability_errors': probability,
            'bitwise_equal': bitwise,
            'numeric_gate_passed': max(probability.values()) <= .005 and errors['score_mean'] <= .003}


def micro(model, samples, masks, args, report, publish):
    runtime = DeviceRuntime(target=device_main)
    try:
        backends = {}
        for variant in ('six', 'three'):
            began = time.perf_counter()
            backend = ExperimentalBackend(model, variant, runtime, args.cache_dir)
            backends[variant] = backend
            backend.prepare(19)
            report['micro_prepare_seconds'][variant] = time.perf_counter() - began
            publish()
        for device in ('ane', 'gpu'):
            for count in (1, 8, 16):
                # Sweep the whole opening/midgame/endgame set in equal buckets.
                validations = []
                for start in range(0, len(samples), count):
                    inputs, legal = samples[start:start + count], masks[start:start + count]
                    outputs = {v: b.predict_device(device, inputs, output_names=SEARCH_OUTPUT_NAMES)
                               for v, b in backends.items()}
                    validations.append(comparison(outputs['six'], outputs['three'], legal))
                row = {'device': device, 'batch': count, 'samples': len(samples),
                       'comparisons': validations, 'seconds': {'six': [], 'three': []}}
                report['micro'].append(row)
                publish()
                if not all(v['numeric_gate_passed'] for v in validations):
                    raise RuntimeError('three-head export failed numerical gate')
                features = samples[np.arange(count) % len(samples)]
                for backend in backends.values():
                    for _ in range(2):
                        backend.predict_device(device, features, output_names=SEARCH_OUTPUT_NAMES)
                for repeat in range(args.repetitions):
                    for variant in (('six', 'three') if repeat % 2 == 0 else ('three', 'six')):
                        began = time.perf_counter()
                        backends[variant].predict_device(device, features, output_names=SEARCH_OUTPUT_NAMES)
                        row['seconds'][variant].append(time.perf_counter() - began)
                row['median_ms'] = {k: statistics.median(v) * 1000 for k, v in row['seconds'].items()}
                ratios = np.asarray(row['seconds']['six']) / row['seconds']['three']
                row['paired_median_speedup'] = float(np.median(ratios))
                row['ratio_range'] = [float(ratios.min()), float(ratios.max())]
                row['candidate_wins'] = int((ratios > 1).sum())
                print(json.dumps({'micro': {k: v for k, v in row.items() if k not in ('seconds', 'comparisons')}}), flush=True)
                publish()
        for backend in backends.values():
            backend.close()
    finally:
        runtime.close()
    assert all(not p.is_alive() for p in runtime.processes.values())


def prefix(models, config, phase, variant, ordered, workers, args):
    runtime = DeviceRuntime(target=device_main)
    evaluators = {}
    try:
        began = time.perf_counter()
        for key in (('selfplay',) if phase == 'selfplay' else ('candidate', 'baseline')):
            model = models['baseline' if key == 'selfplay' else key]
            evaluator = Evaluator(model, torch.device('cpu'))
            evaluator.backend = 'coreml'
            evaluator.coreml = ExperimentalBackend(model, variant, runtime, args.cache_dir)
            evaluators[key] = evaluator
            evaluator.prepare(19)
        prepare_seconds = time.perf_counter() - began
        context = multiprocessing.get_context('spawn')
        server = InferenceServer(evaluators, workers, context, 16, 2)
        costs = {device: statistics.mean(e.coreml._costs[19][device][16] for e in evaluators.values())
                 for device in ('ane', 'gpu')}
        if ordered:
            server._device_evaluators = dict(sorted(server._device_evaluators.items(), key=lambda item: costs[item[0]]))
        device_order = list(server._device_evaluators)
        with server, ProcessPoolExecutor(workers, mp_context=context, initializer=init_worker,
                initargs=(server.channels, config.to_dict(), phase, args.moves)) as pool:
            pids = set(pool.map(ready_worker, range(workers * 4)))
            began = time.perf_counter()
            games = list(pool.map(play, range(workers)))
            seconds = time.perf_counter() - began
        stats = server.stats()
        count = sum(v['positions'] for v in stats.values())
        return {'variant': variant, 'cost_order': ordered, 'workers': workers, 'phase': phase,
                'device_order': device_order, 'warmup_cost_seconds': costs,
                'seconds': seconds, 'prepare_seconds': prepare_seconds,
                'positions': count, 'positions_per_second': count / seconds,
                'moves': sum(len(game) for game in games), 'games': games,
                'inference': stats, 'worker_pids': sorted(pids)}
    finally:
        for evaluator in evaluators.values():
            evaluator.close()
        runtime.close()
        assert all(not p.is_alive() for p in runtime.processes.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['cpu', 'micro', 'prefix'], required=True)
    parser.add_argument('--checkpoint', default='runs/transfer-19x19/initial.pt')
    parser.add_argument('--candidate', default='runs/transfer-19x19/candidate-0013.pt')
    parser.add_argument('--cache-dir', default='runs/search-heads-experiment/coreml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--background-load', choices=['training-active', 'isolated'], required=True)
    parser.add_argument('--repetitions', type=int, default=15)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--moves', type=int, default=8)
    parser.add_argument('--workers', type=int, nargs='+', default=[8, 1])
    parser.add_argument('--variants', nargs='+', choices=['six', 'three', 'cost', 'combined'], default=['six', 'three', 'cost', 'combined'])
    parser.add_argument('--phases', nargs='+', choices=['selfplay', 'evaluation'], default=['selfplay', 'evaluation'])
    args = parser.parse_args()
    if min(args.repetitions, args.rounds, args.moves, *args.workers) < 1:
        parser.error('positive repetitions/rounds/moves/workers required')
    torch.set_num_threads(2)
    model, config, samples, masks, sgfs = fixture(args.checkpoint)
    assert config.board_size == 19 and config.search.simulations == 400 and config.search.batch_size == 16
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {'checkpoint': args.checkpoint, 'checkpoint_sha256': model_version(args.checkpoint),
              'sgfs': [str(p) for p in sgfs], 'samples': len(samples),
              'background_load': args.background_load, 'phase': args.phase, 'arguments': vars(args),
              'scope': 'Frozen-weight diagnostics and short evolving game prefixes; no full games or training-quality claim',
              'micro': [], 'micro_prepare_seconds': {}, 'prefix': [], 'completed': False}

    def publish():
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(destination)

    publish()
    if args.phase == 'cpu':
        report['cpu'] = cpu_check(model, samples)
    elif args.phase == 'micro':
        micro(model, samples, masks, args, report, publish)
    else:
        candidate, candidate_config, _ = load_checkpoint(args.candidate, torch.device('cpu'))
        assert candidate_config.model == config.model
        report['candidate_sha256'] = model_version(args.candidate)
        models = {'baseline': model, 'candidate': candidate}
        variants = {'six': ('six', False), 'three': ('three', False),
                    'cost': ('six', True), 'combined': ('three', True)}
        for workers in args.workers:
            for phase in args.phases:
                for repeat in range(args.rounds):
                    names = args.variants if repeat % 2 == 0 else args.variants[::-1]
                    for name in names:
                        print(json.dumps({'starting': name, 'phase': phase, 'workers': workers, 'repeat': repeat}), flush=True)
                        result = prefix(models, config, phase, *variants[name], workers, args)
                        result.update(name=name, repeat=repeat, processes_reaped=True)
                        report['prefix'].append(result)
                        publish()
                        print(json.dumps({k: v for k, v in result.items() if k not in ('games', 'inference', 'worker_pids')}), flush=True)
        assert model_version(args.candidate) == report['candidate_sha256']
    assert model_version(args.checkpoint) == report['checkpoint_sha256']
    report['completed'] = True
    publish()
    print(json.dumps({'completed': True, 'output': str(destination), 'phase': args.phase}), flush=True)


if __name__ == '__main__':
    main()
