"""Two spawned Core ML runtimes share frozen snapshots across evaluators.

The parent owns request ordering; each device has exactly one in-flight job.
Only immutable package paths and CPU arrays cross the process boundary.
"""
import atexit
from collections import Counter
from contextlib import contextmanager, ExitStack
from multiprocessing.shared_memory import SharedMemory
import multiprocessing
import math
from multiprocessing.connection import wait
import threading
import time
import uuid
import weakref

import numpy as np

from .coreml import CoreMLBackend, OUTPUT_NAMES


_DEVICES = ('ane', 'gpu')
_SHARED = None
_SHARED_LOCK = threading.Lock()
SEARCH_OUTPUT_NAMES = ('policy_logits', 'value_logits', 'score_mean')


@contextmanager
def input_view(value):
    if isinstance(value, np.ndarray):
        yield value
        return
    memory = SharedMemory(name=value['shared_memory'])
    try:
        yield np.ndarray(tuple(value['shape']), dtype=np.float32, buffer=memory.buf)
    finally:
        memory.close()


def _predict(models, features, output_names=OUTPUT_NAMES):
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
        if output is None:
            output = {key: np.empty((len(features), *np.shape(values[key])[1:]), np.float32)
                      for key in output_names}
        for key in OUTPUT_NAMES:
            value = np.asarray(values[key], np.float32)
            if value.shape[0] != size or not np.isfinite(value).all():
                raise RuntimeError(f'invalid Core ML output: {key}')
            if key in output:
                output[key][start:start + len(chunk)] = value[:len(chunk)]
        timings.append((size, len(chunk), elapsed))
    return output, timings


def _device_main(connection, device):
    """Module-level entry point, safe with multiprocessing spawn."""
    registry = {}
    try:
        import coremltools as ct
        unit = ct.ComputeUnit.CPU_AND_NE if device == 'ane' else ct.ComputeUnit.CPU_AND_GPU
        while True:
            sequence, operation, payload = connection.recv()
            try:
                if operation == 'load':
                    key, packages, board_size, channels = payload
                    models, costs = {}, {}
                    for size, path in packages.items():
                        models[size] = ct.models.MLModel(path, compute_units=unit)
                        features = np.zeros((size, channels, board_size, board_size), np.float32)
                        _predict({size: models[size]}, features)
                        _, timing = _predict({size: models[size]}, features)
                        costs[size] = timing[0][2]
                    registry[key] = models
                    result = costs
                elif operation == 'predict':
                    key, features, *requested = payload
                    with input_view(features) as array:
                        result = _predict(registry[key], array, requested[0] if requested else OUTPUT_NAMES)
                elif operation == 'unload':
                    for key in payload:
                        registry.pop(key, None)
                    result = None
                else:
                    raise ValueError(f'unknown Core ML command {operation}')
                connection.send((sequence, result, None))
            except Exception as error:
                connection.send((sequence, None, f'{type(error).__name__}: {error}'))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class DeviceRuntime:
    """Shared pair with bounded RPC waits and explicit process teardown."""
    def __init__(self, *, target=_device_main, shared_inputs=False):
        self.lock = threading.RLock()
        self.device_locks = {d: threading.RLock() for d in _DEVICES}
        self.device_sequences = {d: 0 for d in _DEVICES}
        self.sequence = 0
        self.closed = False
        self.owners = set()
        self.shared_inputs = shared_inputs
        self._input_memory = {}
        self.connections, self.processes = {}, {}
        context = multiprocessing.get_context('spawn')
        try:
            for device in _DEVICES:
                parent, child = context.Pipe()
                process = context.Process(target=target, args=(child, device),
                                          name=f'coreml-{device}', daemon=True)
                process.start()
                child.close()
                self.connections[device], self.processes[device] = parent, process
        except BaseException:
            self.close()
            raise

    def call(self, operation, payloads, timeout=120):
        # Direct/bulk callers and per-device asynchronous callers share pipes.
        with ExitStack() as locks:
            for device in _DEVICES:
                if device in payloads:
                    locks.enter_context(self.device_locks[device])
            return self._call_serial(operation, payloads, timeout)

    def call_device(self, device, operation, payload, timeout=120):
        """One in-flight job per device; never waits for the other device."""
        with self.device_locks[device]:
            if self.closed:
                raise RuntimeError('dual Core ML runtime is closed')
            self.device_sequences[device] -= 1
            sequence = self.device_sequences[device]
            connection, process = self.connections[device], self.processes[device]
            deadline = time.monotonic() + timeout
            try:
                connection.send((sequence, operation, payload))
                while time.monotonic() < deadline:
                    if connection.poll(min(.05, max(0, deadline - time.monotonic()))):
                        try:
                            response_id, result, error = connection.recv()
                        except (EOFError, OSError) as error:
                            raise RuntimeError(f'Core ML {device} process disconnected') from error
                        if response_id != sequence:
                            raise RuntimeError('dual Core ML response sequence mismatch')
                        if error:
                            raise RuntimeError(f'Core ML {device} {operation} failed: {error}')
                        return result
                    if not process.is_alive():
                        raise RuntimeError(f'Core ML {device} process exited ({process.exitcode})')
                raise TimeoutError(f'Core ML {device} {operation} timed out')
            except BaseException:
                self.close()
                raise

    def _call_serial(self, operation, payloads, timeout=120):
        with self.lock:
            if self.closed:
                raise RuntimeError('dual Core ML runtime is closed')
            self.sequence += 1
            sequence = self.sequence
            deadline = time.monotonic() + timeout
            pending, results = set(payloads), {}
            try:
                for device, payload in payloads.items():
                    if operation == 'predict' and self.shared_inputs:
                        key, features, *requested = payload
                        memory = self._input_memory.get(device)
                        if memory is None or memory.size < features.nbytes:
                            if memory is not None:
                                del self._input_memory[device]
                                memory.close()
                                memory.unlink()
                            memory = SharedMemory(create=True, size=features.nbytes)
                            self._input_memory[device] = memory
                        np.ndarray(features.shape, np.float32, buffer=memory.buf)[:] = features
                        payload = (key, {'shared_memory': memory.name, 'shape': features.shape}, *requested)
                    self.connections[device].send((sequence, operation, payload))
                while pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f'dual Core ML {operation} timed out')
                    handles = [self.connections[d] for d in pending]
                    sentinels = [self.processes[d].sentinel for d in pending]
                    ready = wait(handles + sentinels, timeout=min(remaining, .25))
                    for device in tuple(pending):
                        connection, process = self.connections[device], self.processes[device]
                        if connection in ready:
                            try:
                                reply_id, result, error = connection.recv()
                            except (EOFError, OSError) as error:
                                raise RuntimeError(f"Core ML {device} process disconnected") from error
                            if reply_id != sequence:
                                raise RuntimeError('dual Core ML response sequence mismatch')
                            if error:
                                raise RuntimeError(f'Core ML {device} {operation} failed: {error}')
                            results[device] = result
                            pending.remove(device)
                        elif process.sentinel in ready or not process.is_alive():
                            raise RuntimeError(f'Core ML {device} process exited ({process.exitcode})')
                return results
            except BaseException:
                # Never keep half a failed request or silently switch devices.
                self.close()
                raise

    def release(self, owner, keys):
        with self.lock:
            self.owners.discard(owner)
            if not self.owners:
                self.close()
                return
        if not self.closed and keys:
            try:
                self.call('unload', {d: list(keys) for d in _DEVICES}, timeout=10)
            except Exception:
                self.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for connection in self.connections.values():
                connection.close()
            for process in self.processes.values():
                if process.is_alive():
                    process.terminate()
            for process in self.processes.values():
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2)
            for memory in self._input_memory.values():
                memory.close()
                memory.unlink()
            self._input_memory.clear()


def _acquire(owner):
    global _SHARED
    with _SHARED_LOCK:
        runtime = _SHARED() if _SHARED is not None else None
        if runtime is None or runtime.closed:
            runtime = DeviceRuntime()
            _SHARED = weakref.ref(runtime)
        runtime.owners.add(owner)
        return runtime


def _shutdown():
    runtime = _SHARED() if _SHARED is not None else None
    if runtime is not None:
        runtime.close()


atexit.register(_shutdown)


def choose_split(count, sizes, costs, *, minimize_work=False):
    """Minimize estimated finish time, considering single-device execution."""
    def estimate(device, n):
        full, tail = divmod(n, sizes[-1])
        return (full * costs[device][sizes[-1]] +
                (costs[device][next(s for s in sizes if s >= tail)] if tail else 0))
    # Avoid turning tiny root requests into two padded device calls.
    candidates = {0, count}
    if count >= 16:
        candidates.update(range(8, count - 7, 8))
    def objective(n):
        ane, gpu = estimate('ane', n), estimate('gpu', count - n)
        # When one device is the bottleneck, avoid assigning gratuitous padded
        # work to the other one merely because it has the same finish time.
        return (max(ane, gpu), ane + gpu if minimize_work else 0,
                0 if n in (0, count) else 1, n)
    return min(candidates, key=objective)


class DualCoreMLBackend(CoreMLBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The measured production pipeline uses <=16 rows on each device.
        self.device_batch_size = min(16, self.batch_size)
        self.batch_sizes = [n for n in self.batch_sizes if n <= self.device_batch_size]
        if not self.batch_sizes:
            self.batch_sizes = [self.device_batch_size]
        self.gpu_exporter = CoreMLBackend(self.model, self.device_batch_size, self.cache_dir,
                                         layout='linear', adaptive=len(self.batch_sizes) > 1)
        self._prepare_lock = threading.RLock()
        self._stats_lock = threading.RLock()
        self._owner = uuid.uuid4().hex
        self.runtime = None
        self._keys = {}
        self._costs = {}
        self._finalizer = None
        self._closed = False
        self._device_stats = {d: Counter() for d in _DEVICES}
        self._last_split = None

    def prepare(self, board_size):
        with self._prepare_lock:
            return self._prepare(board_size)

    def _prepare(self, board_size):
        if self._closed:
            raise RuntimeError('dual Core ML backend is closed')
        if board_size in self._keys:
            return
        if not 2 <= board_size <= 19:
            raise ValueError('board size must be in [2,19]')
        packages = {size: str(self.export_package(board_size, size).resolve()) for size in self.batch_sizes}
        gpu_packages = {size: str(self.gpu_exporter.export_package(board_size, size).resolve())
                        for size in self.batch_sizes}
        if self.runtime is None:
            self.runtime = _acquire(self._owner)
            self._finalizer = weakref.finalize(self, self.runtime.release, self._owner, self._keys.values())
        key = f'{self._owner}:{board_size}'
        payloads = {d: (key, paths, board_size, self.model.config.channels)
                    for d, paths in (('ane', packages), ('gpu', gpu_packages))}
        try:
            costs = self.runtime.call('load', payloads, timeout=900)
            self._keys[board_size], self._costs[board_size] = key, costs
        except BaseException:
            self.close()
            raise

    def predict_search(self, features):
        return self.predict(features, output_names=SEARCH_OUTPUT_NAMES)

    def estimate_device_seconds(self, device, board_size, count):
        """Prepared/online prediction cost, without compiling or dispatching."""
        with self._stats_lock:
            costs = self._costs.get(board_size, {}).get(device)
            if not costs or count < 1:
                return None
            full, tail = divmod(count, self.batch_sizes[-1])
            seconds = full * costs[self.batch_sizes[-1]]
            if tail:
                seconds += costs[next(size for size in self.batch_sizes if size >= tail)]
            return seconds if math.isfinite(seconds) and seconds > 0 else None

    def predict_device(self, device, features, *, output_names=OUTPUT_NAMES):
        features = np.asarray(features, np.float32)
        if (features.ndim != 4 or len(features) < 1 or features.shape[1] != self.model.config.channels
                or features.shape[2] != features.shape[3] or not 2 <= features.shape[2] <= 19):
            raise ValueError('Core ML inference expects nonempty [batch,21,N,N], N in [2,19]')
        self.prepare(features.shape[2])
        began = time.perf_counter()
        result, timings = self.runtime.call_device(device, 'predict',
            (self._keys[features.shape[2]], np.ascontiguousarray(features), output_names))
        with self._stats_lock:
            self._stats['async_dispatches'] += 1
            self._stats['input_bytes'] += features.nbytes
            self._stats['returned_bytes'] += sum(v.nbytes for v in result.values())
            self._stats['device_rpc_seconds'] += time.perf_counter() - began
            for physical, actual, elapsed in timings:
                old = self._costs[features.shape[2]][device][physical]
                self._costs[features.shape[2]][device][physical] = .8 * old + .2 * elapsed
                for stats in (self._stats, self._device_stats[device]):
                    stats['calls'] += 1
                    stats['positions'] += actual
                    stats['physical_positions'] += physical
                self._device_stats[device]['forward_seconds'] += elapsed
        return result

    def predict(self, features, *, output_names=OUTPUT_NAMES):
        features = np.asarray(features, dtype=np.float32)
        if (features.ndim != 4 or features.shape[0] < 1 or features.shape[1] != self.model.config.channels
                or features.shape[2] != features.shape[3] or not 2 <= features.shape[2] <= 19):
            raise ValueError('Core ML inference expects nonempty [batch,21,N,N], N in [2,19]')
        self.prepare(features.shape[2])
        # Serialize dispatch and EWMA updates even for direct multi-thread users.
        with ExitStack() as locks:
            for device in _DEVICES:
                locks.enter_context(self.runtime.device_locks[device])
            n, size = len(features), features.shape[2]
            split = choose_split(n, self.batch_sizes, self._costs[size])
            chunks = {'ane': features[:split], 'gpu': features[split:]}
            payloads = {d: (self._keys[size], np.ascontiguousarray(chunk), output_names)
                        for d, chunk in chunks.items() if len(chunk)}
            began = time.perf_counter()
            replies = self.runtime.call('predict', payloads)
            parts = [replies[d][0] for d in _DEVICES if d in replies]
            outputs = {key: np.concatenate([part[key] for part in parts]) for key in output_names}
            with self._stats_lock:
                self._last_split = {'ane': split, 'gpu': n - split}
                self._stats['input_bytes'] += features.nbytes
                self._stats['returned_bytes'] += sum(value.nbytes for part in parts for value in part.values())
                self._stats['dispatches'] += 1
                self._stats['parallel_dispatches'] += len(replies) == 2
                self._stats['wall_seconds'] += time.perf_counter() - began
                for device, (_, timings) in replies.items():
                    for physical, actual, elapsed in timings:
                        old = self._costs[size][device][physical]
                        self._costs[size][device][physical] = .8 * old + .2 * elapsed
                        for stats in (self._stats, self._device_stats[device]):
                            stats['calls'] += 1
                            stats['positions'] += actual
                            stats['physical_positions'] += physical
                        self._device_stats[device]['forward_seconds'] += elapsed
            return outputs

    def stats(self):
        with self._stats_lock:
            return {**super().stats(), 'execution': 'dual', 'last_split': self._last_split,
                'gpu_layout': 'linear', 'device_batch_size': self.device_batch_size,
                'central_scheduler': 'independent-device-queues',
                'devices': {d: dict(stats) for d, stats in self._device_stats.items()},
                'input_transport': 'shared_memory' if self.runtime and self.runtime.shared_inputs else 'pipe',
                'runtime_utilization_measured': False}

    def compute_plan_report(self, board_size):
        # Do not accidentally create a third runtime in the parent for reporting.
        return {'available': False, 'execution': 'dual',
                'reason': 'Use --coreml-execution ane for the single-device static compute plan',
                'compute_units': ['CPU_AND_NE', 'CPU_AND_GPU'], 'runtime_utilization_measured': False}

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None:
            self._finalizer()
        self.models.clear()
        self.gpu_exporter.close()


class CoreMLDeviceView:
    """Non-owning view; server owns the original evaluator and its runtime."""
    def __init__(self, backend, device):
        self.backend, self.device = backend, device

    def predict(self, features):
        return self.backend.predict_device(self.device, features)

    def predict_search(self, features):
        return self.backend.predict_device(self.device, features, output_names=SEARCH_OUTPUT_NAMES)

    def estimate_seconds(self, board_size, count):
        return self.backend.estimate_device_seconds(self.device, board_size, count)

    def close(self):
        pass
