"""Experimental bounded per-device service, with no cross-device barrier.

Each physical device owns exactly one in-flight job. Requests from different
models/geometries never share a forward. Results retain client/request IDs.
"""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
import threading
import time

import numpy as np

from transformer_go.coreml import OUTPUT_NAMES
from transformer_go.coreml_dual import DeviceRuntime, _predict, SEARCH_OUTPUT_NAMES
from transformer_go.inference import InferenceServer
from benchmarks.throughput import softmax


def experimental_device(connection, device):
    import torch
    torch.set_num_threads(1)
    registry = {}
    try:
        while True:
            sequence, operation, payload = connection.recv()
            try:
                if operation == 'load':
                    key, spec = payload
                    kind = spec['kind']
                    if kind == 'coreml':
                        from benchmarks.acceleration_variants import CoreMLPredictor
                        engine = CoreMLPredictor(spec['packages'], device)
                    else:
                        from transformer_go.checkpoint import load_checkpoint
                        from benchmarks.acceleration_variants import ExperimentalMLX
                        model, _, _ = load_checkpoint(spec['checkpoint'], torch.device('cpu'))
                        engine = ExperimentalMLX(model, 19, mode=spec['mode'])
                    sizes, costs = spec['sizes'], {}
                    for n in sizes:
                        features = np.zeros((n, 21, 19, 19), np.float32)
                        engine.predict(features)
                        began = time.perf_counter()
                        engine.predict(features)
                        costs[n] = time.perf_counter() - began
                    registry[key] = (engine, sizes)
                    result = costs
                elif operation == 'predict':
                    key, features, *requested = payload
                    names = requested[0] if requested else OUTPUT_NAMES
                    engine, sizes = registry[key]
                    if hasattr(engine, 'models'):
                        result = _predict(engine.models, features, names)
                    else:
                        parts, timings = [], []
                        for offset in range(0, len(features), max(sizes)):
                            chunk = features[offset:offset + max(sizes)]
                            n = next(s for s in sizes if s >= len(chunk))
                            inputs = np.zeros((n, *features.shape[1:]), np.float32) if n != len(chunk) else chunk
                            if n != len(chunk): inputs[:len(chunk)] = chunk
                            began = time.perf_counter()
                            values = engine.predict(inputs)
                            timings.append((n, len(chunk), time.perf_counter() - began))
                            if any(not np.isfinite(v).all() for v in values.values()):
                                raise RuntimeError('nonfinite MLX output')
                            parts.append({name: values[name][:len(chunk)] for name in names})
                        result = ({name: np.concatenate([p[name] for p in parts]) for name in names}, timings)
                elif operation == 'unload':
                    for key in payload: registry.pop(key, None)
                    result = None
                else:
                    raise ValueError(operation)
                connection.send((sequence, result, None))
            except Exception as error:
                connection.send((sequence, None, f'{type(error).__name__}: {error}'))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class IndependentRuntime(DeviceRuntime):
    def __init__(self, **kwargs):
        self.device_locks = {d: threading.Lock() for d in ('ane', 'gpu')}
        self.device_sequences = {d: 0 for d in ('ane', 'gpu')}
        super().__init__(target=kwargs.pop('target', experimental_device), **kwargs)

    def call_device(self, device, operation, payload, timeout=120):
        with self.device_locks[device]:
            if self.closed:
                raise RuntimeError('experimental device runtime closed')
            self.device_sequences[device] += 1
            sequence = self.device_sequences[device]
            connection, process = self.connections[device], self.processes[device]
            deadline = time.monotonic() + timeout
            try:
                connection.send((sequence, operation, payload))
                while time.monotonic() < deadline:
                    if connection.poll(min(.05, max(0, deadline - time.monotonic()))):
                        response_id, result, error = connection.recv()
                        if response_id != sequence:
                            raise RuntimeError('device sequence mismatch')
                        if error:
                            raise RuntimeError(f'{device}: {error}')
                        return result
                    if not process.is_alive():
                        raise RuntimeError(f'{device} exited: {process.exitcode}')
                raise TimeoutError(f'{device} {operation} timed out')
            except BaseException:
                self.close()
                raise


class DeviceEvaluator:
    def __init__(self, runtime, device, key):
        self.runtime, self.device, self.key = runtime, device, key
        self.positions = self.calls = 0
        self.physical_positions = 0
        self.predict_seconds = 0.0

    def evaluate_arrays(self, features, legal):
        outputs, timings = self.runtime.call_device(self.device, 'predict',
            (self.key, features, SEARCH_OUTPUT_NAMES))
        self.calls += 1
        self.positions += len(features)
        self.physical_positions += sum(t[0] for t in timings)
        self.predict_seconds += sum(t[2] for t in timings)
        policy = softmax(np.where(legal, outputs['policy_logits'], -np.inf)).astype(np.float32)
        wdl = softmax(outputs['value_logits'])
        return policy, (wdl[:, 2] - wdl[:, 0]).astype(np.float32), outputs['score_mean']

    def close(self):
        # Runtime ownership belongs to the enclosing experiment.
        pass


class AsyncDeviceServer(InferenceServer):
    def __init__(self, devices, workers, context, max_batch_size=64, max_wait_ms=2, device_batch_sizes=None):
        super().__init__(next(iter(devices.values())), workers, context, max_batch_size, max_wait_ms)
        self.devices = devices
        self.device_batch_sizes = {d: (device_batch_sizes or {}).get(d, max_batch_size) for d in devices}
        if any(n < 1 or n > max_batch_size for n in self.device_batch_sizes.values()):
            raise ValueError('device batch limits must be within the server limit')
        self.device_calls = {d: 0 for d in devices}
        self.overlap_dispatches = 0

    def _serve(self):
        pending, inflight = [], {}
        try:
            with ThreadPoolExecutor(max_workers=len(self.devices)) as executor:
                while not self.stopped.is_set():
                    # Deliver each completed device batch immediately.
                    for device, (future, batch, began) in list(inflight.items()):
                        if not future.done():
                            continue
                        outputs = future.result()
                        key = batch[0][2]
                        count = sum(len(r[3]) for r in batch)
                        if len(outputs) != 3 or any(len(a) != count for a in outputs):
                            raise ValueError('invalid asynchronous evaluator outputs')
                        stats = self._stats[key]
                        stats['requests'] += len(batch)
                        stats['calls'] += 1
                        stats['positions'] += count
                        stats['max_batch_size'] = max(stats['max_batch_size'], count)
                        stats['cross_client_batches'] += len({r[0] for r in batch}) > 1
                        stats['forward_seconds'] += time.perf_counter() - began
                        stats['batch_histogram'][count] += 1
                        offset = 0
                        for client, request, model, features, _ in batch:
                            n = len(features)
                            self.responses[client].put((model, request, tuple(np.asarray(a[offset:offset+n], np.float32) for a in outputs), None))
                            offset += n
                        del inflight[device]
                    try:
                        request = self.requests.get(timeout=.0005)
                        if request is None: break
                        pending.append((request, time.monotonic()))
                        while len(pending) < self.workers:
                            request = self.requests.get_nowait()
                            if request is None:
                                self.stopped.set()
                                break
                            pending.append((request, time.monotonic()))
                    except Empty:
                        pass
                    for device in self.devices:
                        if device in inflight or not pending:
                            continue
                        first, arrived = pending[0]
                        limit = self.device_batch_sizes[device]
                        identity = (first[2], first[3].shape[1:], first[4].shape[1:])
                        indices, count = [], 0
                        for i, (request, _) in enumerate(pending):
                            geometry = (request[2], request[3].shape[1:], request[4].shape[1:])
                            if geometry == identity and count + len(request[3]) <= limit:
                                indices.append(i)
                                count += len(request[3])
                        if count < limit and time.monotonic() - arrived < self.max_wait:
                            continue
                        batch = [pending[i][0] for i in indices]
                        selected = set(indices)
                        pending = [r for i, r in enumerate(pending) if i not in selected]
                        if not batch:
                            if all(len(first[3]) > cap for cap in self.device_batch_sizes.values()):
                                raise ValueError('request exceeds all device batch limits')
                            # A larger request can be handled by the other device.
                            continue
                        features = np.concatenate([r[3] for r in batch])
                        legal = np.concatenate([r[4] for r in batch])
                        began = time.perf_counter()
                        future = executor.submit(self.devices[device][identity[0]].evaluate_arrays, features, legal)
                        self.overlap_dispatches += bool(inflight)
                        inflight[device] = (future, batch, began)
                        self.device_calls[device] += 1
        except BaseException as error:
            self.error = f'{type(error).__name__}: {error}'
        finally:
            self.stopped.set()

    def stats(self):
        return {'models': super().stats(), 'device_calls': self.device_calls,
                'device_batch_sizes': self.device_batch_sizes,
                'overlap_dispatches': self.overlap_dispatches,
                'forward_time_semantics': 'sum of concurrent device RPC intervals, can exceed wall time',
                'devices': {d: {k: {n: getattr(e, n, None) for n in
                    ('positions', 'calls', 'physical_positions', 'predict_seconds')}
                    for k, e in models.items()} for d, models in self.devices.items()}}
