"""Central model inference for spawned CPU search workers.

Each worker has one synchronous request in flight. Only CPU feature/mask
arrays cross process boundaries; boards and trees remain worker-local.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import count
import math
from queue import Empty, Queue
import threading
import time

import numpy as np


class EvaluationCancelled(RuntimeError):
    """A conclusive gate no longer needs this uncounted evaluation game."""


def validate_batching(max_batch_size, max_wait_ms):
    if (not isinstance(max_batch_size, int) or isinstance(max_batch_size, bool)
            or max_batch_size < 1 or not math.isfinite(max_wait_ms) or max_wait_ms < 0):
        raise ValueError("invalid inference batching limits")


class RemoteEvaluator:
    native_array_protocol = True

    def __init__(self, requests, responses, stopped, client_id, model_key,
                 max_batch_size, timeout=120.0, request_ids=None, cancelled=None):
        self.requests, self.responses, self.stopped = requests, responses, stopped
        self.client_id, self.model_key = client_id, model_key
        self.max_batch_size, self.timeout = max_batch_size, timeout
        self.request_ids = count(1) if request_ids is None else request_ids
        self.calls = self.positions = 0
        self.cancelled = cancelled

    def __call__(self, boards):
        features = np.stack([board.features() for board in boards])
        legal = np.asarray([board.legal_mask() for board in boards], dtype=bool)
        return self.evaluate_arrays(features, legal)

    def evaluate_arrays(self, features, legal):
        if len(features) == 0 or len(features) != len(legal):
            raise ValueError("inference requires matching nonempty features and legal masks")
        parts = []
        for start in range(0, len(features), self.max_batch_size):
            if self.cancelled is not None and self.cancelled.is_set():
                raise EvaluationCancelled("gatekeeper decision is conclusive; discarded game stopped")
            if self.stopped.is_set():
                raise RuntimeError("central inference service stopped")
            self.calls += 1
            request_id = next(self.request_ids)
            end = start + self.max_batch_size
            self.requests.put((self.client_id, request_id, self.model_key,
                               features[start:end], legal[start:end]))
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    response_key, response_id, outputs, error = self.responses.get(timeout=min(1.0, self.timeout))
                    break
                except Empty:
                    if self.stopped.is_set() or time.monotonic() >= deadline:
                        raise RuntimeError("central inference service stopped or timed out") from None
            if response_key != self.model_key or response_id != request_id:
                raise RuntimeError("central inference response sequence mismatch")
            if error is not None:
                raise RuntimeError(f"central inference failed: {error}")
            self.positions += len(features[start:end])
            parts.append(outputs)
        return parts[0] if len(parts) == 1 else tuple(np.concatenate([part[i] for part in parts]) for i in range(3))


def worker_evaluators(channels, model_keys, cancelled=None):
    requests, responses, ids, stopped, max_batch_size = channels
    # A dead service must not make worker exit wait for an unread queue pipe.
    requests.cancel_join_thread()
    client_id = ids.get(timeout=30)
    request_ids = count(1)
    return tuple(RemoteEvaluator(requests, responses[client_id], stopped, client_id, key,
                                 max_batch_size, request_ids=request_ids, cancelled=cancelled) for key in model_keys)


class InferenceServer:
    """Parent service groups requests by model and geometry.

    Dual Core ML uses independent device queues and <=16 rows per device.
    Other backends retain synchronous centralized batching.

    Use outside the process-pool context so inference stays alive until all
    running games have exited, including discarded gatekeeper games.
    """
    def __init__(self, evaluators, workers, context, max_batch_size=256, max_wait_ms=2.0,
                 *, report=None, phase=None):
        validate_batching(max_batch_size, max_wait_ms)
        if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
            raise ValueError("inference workers must be a positive integer")
        self.evaluators = evaluators
        self.workers, self.max_batch_size = workers, max_batch_size
        self.cuda_batching = any(getattr(e, "cuda", None) is not None for e in evaluators.values())
        self._device_evaluators = {}
        views = {key: evaluator.device_evaluators() if hasattr(evaluator, 'device_evaluators') else None
                 for key, evaluator in evaluators.items()}
        if views and all(views.values()):
            self.max_batch_size = min(max_batch_size, *(e.coreml.device_batch_size for e in evaluators.values()))
            self._device_evaluators = {d: {key: view[d] for key, view in views.items()} for d in ('ane', 'gpu')}
        self.device_batch_sizes = {d: self.max_batch_size for d in self._device_evaluators}
        self.device_calls = {d: 0 for d in self._device_evaluators}
        self.device_waits = 0
        self._model_device_calls = defaultdict(Counter)
        self.overlap_dispatches = 0
        self.max_wait = max_wait_ms / 1000
        self.requests = context.Queue()
        self.responses = [context.Queue() for _ in range(workers)]
        self.ids = context.Queue()
        for i in range(workers):
            self.ids.put(i)
        self.stopped = context.Event()
        self.thread = threading.Thread(target=self._serve, name="central-inference", daemon=True)
        self.error = None
        self.report, self.phase = report, phase
        self._stats = defaultdict(lambda: {"requests": 0, "calls": 0, "positions": 0,
                                           "max_batch_size": 0, "cross_client_batches": 0,
                                           "forward_seconds": 0.0, "batch_histogram": Counter()})

    @property
    def channels(self):
        return self.requests, self.responses, self.ids, self.stopped, self.max_batch_size

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopped.set()
        self.requests.put(None)
        self.thread.join()
        for queue in [self.requests, self.ids, *self.responses]:
            # At this point workers have exited. A crashed client may have
            # left an unread response; never wait for that pipe to drain.
            queue.cancel_join_thread()
            queue.close()
        for evaluator in self.evaluators.values():
            close = getattr(evaluator, "close", None)
            if close is not None:
                close()
        if self.error is not None and exc[0] is None:
            raise RuntimeError(f"central inference server failed: {self.error}")

    def stats(self):
        result = {}
        for key, values in self._stats.items():
            result[key] = {**values, "batch_histogram": dict(values["batch_histogram"]),
                           "mean_batch_size": values["positions"] / values["calls"] if values["calls"] else 0.0,
                           "positions_per_forward_second": values["positions"] / values["forward_seconds"]
                           if values["forward_seconds"] else 0.0}
            if self._device_evaluators:
                result[key].update(scheduler='independent-device-queues',
                    scheduler_wakeup='request-or-completion-event',
                    device_selection='estimated-completion-time',
                    server_device_waits=self.device_waits,
                    device_batch_sizes=dict(self.device_batch_sizes),
                    forward_time_semantics='sum of concurrent device RPC intervals; not wall time',
                    device_dispatches={d: self._model_device_calls[key][d] for d in self._device_evaluators},
                    server_overlap_dispatches=self.overlap_dispatches)
                caches = {d: self._device_evaluators[d][key].cache.stats() for d in self._device_evaluators
                          if self._device_evaluators[d][key].cache.capacity}
                if caches:
                    result[key]['device_caches'] = caches
            coreml = getattr(self.evaluators[key], "coreml", None)
            cuda = getattr(self.evaluators[key], "cuda", None)
            if cuda is not None:
                result[key]["cuda"] = {"hardware": cuda.hardware,
                                       "precision": cuda.settings.inference_precision,
                                       "compile": cuda.settings.compile_inference,
                                       "batch_sizes": cuda.settings.inference_batch_sizes,
                                       "prepare_seconds": cuda.prepare_seconds}
            if coreml is not None:
                result[key]["coreml"] = coreml.stats()
            cache = getattr(self.evaluators[key], "cache", None)
            if not self._device_evaluators and cache is not None and cache.capacity:
                result[key]["cache"] = cache.stats()
        return result

    def _forward(self, requests):
        try:
            key = requests[0][2]
            features = requests[0][3] if len(requests) == 1 else np.concatenate([request[3] for request in requests])
            legal = requests[0][4] if len(requests) == 1 else np.concatenate([request[4] for request in requests])
            started = time.perf_counter()
            outputs = self.evaluators[key].evaluate_arrays(features, legal)
            forward_seconds = time.perf_counter() - started
            if len(outputs) != 3 or any(len(value) != len(features) for value in outputs):
                raise ValueError("invalid central evaluator output shapes")
            stats = self._stats[key]
            stats["requests"] += len(requests)
            stats["calls"] += 1
            stats["positions"] += len(features)
            stats["max_batch_size"] = max(stats["max_batch_size"], len(features))
            stats["cross_client_batches"] += len({request[0] for request in requests}) > 1
            stats["forward_seconds"] += forward_seconds
            stats["batch_histogram"][len(features)] += 1
            offset = 0
            for client_id, request_id, _, batch, _ in requests:
                count = len(batch)
                result = tuple(np.asarray(value[offset:offset + count], dtype=np.float32)
                               for value in outputs)
                self.responses[client_id].put((key, request_id, result, None))
                offset += count
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            for client_id, request_id, key, *_ in requests:
                self.responses[client_id].put((key, request_id, None, message))

    def _serve(self):
        if self._device_evaluators:
            return self._serve_async()
        started = last_report = time.monotonic()
        try:
            while not self.stopped.is_set():
                first = self.requests.get()
                if first is None:
                    break
                pending = [first]
                rows = Counter({(first[2], first[3].shape[1:]): len(first[3])})
                deadline = time.monotonic() + self.max_wait
                # Bound collection by the number of clients, not total rows:
                # a full single-client batch should still drain peers fairly.
                while len(pending) < self.workers:
                    # Fast CUDA batches should not pay the entire collection
                    # window once a compatible batch is already full.
                    if self.cuda_batching and max(rows.values()) >= self.max_batch_size:
                        break
                    try:
                        remaining = deadline - time.monotonic()
                        request = (self.requests.get(timeout=remaining) if remaining > 0
                                   else self.requests.get_nowait())
                    except Empty:
                        break
                    if request is None:
                        break
                    pending.append(request)
                    rows[(request[2], request[3].shape[1:])] += len(request[3])
                groups = defaultdict(list)
                for request in pending:
                    _, _, key, features, legal = request
                    groups[(key, features.shape[1:], legal.shape[1:])].append(request)
                for requests in groups.values():
                    batch, size = [], 0
                    for request in requests:
                        count = len(request[3])
                        if batch and size + count > self.max_batch_size:
                            self._forward(batch)
                            batch, size = [], 0
                        batch.append(request)
                        size += count
                    if batch:
                        self._forward(batch)
                now = time.monotonic()
                if self.report is not None and now - last_report >= 30:
                    self.report({"event": "inference_progress", "phase": self.phase,
                                 "elapsed_seconds": now - started, "models": self.stats()})
                    last_report = now
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}"
        finally:
            self.stopped.set()

    def _estimate_batch_seconds(self, device, batch):
        key, features = batch[0][2:4]
        view = self._device_evaluators[device][key]
        coreml = getattr(view, 'coreml', None)
        estimate = getattr(coreml, 'estimate_seconds', None)
        if estimate is None:
            return None
        seconds = estimate(features.shape[2], sum(len(request[3]) for request in batch))
        return seconds if seconds is not None and math.isfinite(seconds) and seconds > 0 else None

    def _choose_device(self, batches, inflight, now, pending_count):
        """Prefer the earliest completion; never defer a backlog or stale job.

        batches contains compatible, ready batches for free AND busy devices.
        Unknown-cost evaluators retain insertion order and never cause waiting.
        """
        free = [device for device in batches if device not in inflight]
        if not free:
            return None, None
        costs = {device: self._estimate_batch_seconds(device, batch) for device, batch in batches.items()}
        device = min(free, key=lambda d: costs[d] if costs[d] is not None else math.inf)
        # More queued work should keep both devices occupied. Wait only when
        # this one batch accounts for ALL pending requests (including other
        # models/geometries); otherwise dispatch the oldest ready group now.
        if costs[device] is not None and len(batches[device]) == pending_count:
            waits = []
            for busy in batches:
                if busy not in inflight or costs[busy] is None:
                    continue
                future, running, began = inflight[busy]
                running_cost = self._estimate_batch_seconds(busy, running)
                if future.done() or running_cost is None:
                    continue
                remaining = running_cost - (now - began)
                # Once a job has exceeded its estimate, use the free device.
                # A hung/underestimated device cannot stall the other queue.
                if remaining > 0 and remaining + costs[busy] < costs[device]:
                    waits.append(remaining)
            if waits:
                return None, min(waits)
        return device, None

    def _serve_async(self):
        pending, inflight = [], {}
        flush_before = -math.inf
        # A local inbox wakes on either a worker request or a completed device
        # call. Blocking on the multiprocessing queue alone delays completion
        # delivery and refilling an idle device on every polling interval.
        inbox = Queue()

        def receive_requests():
            try:
                while not self.stopped.is_set():
                    request = self.requests.get()
                    inbox.put(('request', request))
                    if request is None:
                        return
            except BaseException as error:
                inbox.put(('error', error))

        def receive_event(event):
            kind, payload = event
            if kind == 'request':
                if payload is None:
                    self.stopped.set()
                else:
                    pending.append((payload, time.monotonic()))
            elif kind == 'error':
                raise payload
            # Completion events are wakeups; futures own results/errors.

        receiver = threading.Thread(target=receive_requests, name='inference-requests', daemon=True)
        receiver.start()
        started = last_report = time.monotonic()
        executor = ThreadPoolExecutor(max_workers=len(self._device_evaluators), thread_name_prefix="inference-device")
        try:
            while not self.stopped.is_set():
                try:
                    while True:
                        receive_event(inbox.get_nowait())
                except Empty:
                    pass
                if self.stopped.is_set():
                    break
                # Preserve eligibility for queued groups even when other
                # groups complete first and their clients leave the pool.
                waiting = len(pending) + sum(len(batch) for _, batch, _ in inflight.values())
                if waiting >= self.workers:
                    flush_before = time.monotonic()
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
                dispatch_wait = None
                while pending:
                    first, arrived = pending[0]
                    identity = (first[2], first[3].shape[1:], first[4].shape[1:])
                    batches, selections = {}, {}
                    for device, limit in self.device_batch_sizes.items():
                        indices, count = [], 0
                        for i, (request, _) in enumerate(pending):
                            geometry = (request[2], request[3].shape[1:], request[4].shape[1:])
                            if geometry == identity and count + len(request[3]) <= limit:
                                indices.append(i)
                                count += len(request[3])
                        if indices and (count == limit or arrived <= flush_before
                                        or time.monotonic() - arrived >= self.max_wait):
                            selections[device] = indices
                            batches[device] = [pending[i][0] for i in indices]
                    # Each worker has only one request in flight. If all are
                    # waiting here, no extra request can fill this batch until
                    # one finishes; do not spend the batching window idle.
                    if not batches:
                        if all(len(first[3]) > cap for cap in self.device_batch_sizes.values()):
                            raise ValueError('request exceeds all device batch limits')
                        if any(d not in inflight and len(first[3]) <= cap
                               for d, cap in self.device_batch_sizes.items()):
                            dispatch_wait = max(0, arrived + self.max_wait - time.monotonic())
                        break
                    device, dispatch_wait = self._choose_device(batches, inflight, time.perf_counter(), len(pending))
                    if device is None:
                        self.device_waits += dispatch_wait is not None
                        break
                    batch = batches[device]
                    selected = set(selections[device])
                    pending = [r for i, r in enumerate(pending) if i not in selected]
                    features = batch[0][3] if len(batch) == 1 else np.concatenate([r[3] for r in batch])
                    legal = batch[0][4] if len(batch) == 1 else np.concatenate([r[4] for r in batch])
                    began = time.perf_counter()
                    future = executor.submit(self._device_evaluators[device][identity[0]].evaluate_arrays, features, legal)
                    self.overlap_dispatches += bool(inflight)
                    inflight[device] = (future, batch, began)
                    future.add_done_callback(lambda _: inbox.put(('ready', None)))
                    self.device_calls[device] += 1
                    self._model_device_calls[identity[0]][device] += 1
                now = time.monotonic()
                if self.report is not None and now - last_report >= 30:
                    self.report({"event": "inference_progress", "phase": self.phase,
                                 "elapsed_seconds": now - started, "models": self.stats()})
                    last_report = now
                # Wake for a collection deadline or an estimated device
                # completion; otherwise wait for requests/completions/stop.
                timeout = dispatch_wait
                if self.report is not None:
                    report_wait = max(0, last_report + 30 - time.monotonic())
                    timeout = report_wait if timeout is None else min(timeout, report_wait)
                try:
                    receive_event(inbox.get(timeout=timeout))
                except Empty:
                    pass
        except BaseException as error:
            self.error = f'{type(error).__name__}: {error}'
            self.stopped.set()
            # Abort device RPCs before waiting for the executor on failure.
            for evaluator in self.evaluators.values():
                runtime = getattr(getattr(evaluator, 'coreml', None), 'runtime', None)
                if runtime is not None:
                    runtime.close()
                close = getattr(evaluator, 'close', None)
                if close is not None:
                    close()
        finally:
            self.stopped.set()
            self.requests.put(None)
            receiver.join()
            executor.shutdown(wait=True, cancel_futures=True)
