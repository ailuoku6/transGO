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
                 max_batch_size, timeout=120.0, request_ids=None, cancelled=None, shared_slots=None):
        self.requests, self.responses, self.stopped = requests, responses, stopped
        self.client_id, self.model_key = client_id, model_key
        self.max_batch_size, self.timeout = max_batch_size, timeout
        self.request_ids = count(1) if request_ids is None else request_ids
        self.calls = self.positions = 0
        self.cancelled = cancelled
        self.shared_slots = shared_slots
        self.shared_views = shared_slots.views(client_id) if shared_slots is not None else None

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
            batch, mask = features[start:end], legal[start:end]
            shared = self.shared_slots is not None and self.shared_slots.accepts(batch, mask)
            if shared:
                host, host_legal, _ = self.shared_views
                np.copyto(host[:len(batch)], batch)
                np.copyto(host_legal[:len(batch)], mask)
                self.requests.put((self.client_id, request_id, self.model_key, len(batch), None))
            else:
                self.requests.put((self.client_id, request_id, self.model_key, batch, mask))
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
            if shared:
                if outputs is not None:
                    raise RuntimeError("invalid shared inference response")
                data = self.shared_views[2][:len(batch)]
                # Retain ownership after the client reuses its slot.
                outputs = (data[:, :-2].copy(), data[:, -2].copy(), data[:, -1].copy())
            self.positions += len(features[start:end])
            parts.append(outputs)
        return parts[0] if len(parts) == 1 else tuple(np.concatenate([part[i] for part in parts]) for i in range(3))


def worker_evaluators(channels, model_keys, cancelled=None):
    requests, responses, ids, stopped, max_batch_size, *extra = channels
    shared_slots = extra[0] if extra else None
    # A dead service must not make worker exit wait for an unread queue pipe.
    requests.cancel_join_thread()
    client_id = ids.get(timeout=30)
    request_ids = count(1)
    return tuple(RemoteEvaluator(requests, responses[client_id], stopped, client_id, key,
                                 max_batch_size, request_ids=request_ids, cancelled=cancelled,
                                 shared_slots=shared_slots) for key in model_keys)


class InferenceServer:
    """Parent service groups requests by model and geometry.

    Dual Core ML uses independent device queues and <=16 rows per device.
    Other backends retain synchronous centralized batching.

    Use outside the process-pool context so inference stays alive until all
    running games have exited, including discarded gatekeeper games.
    """
    def __init__(self, evaluators, workers, context, max_batch_size=256, max_wait_ms=2.0,
                 *, report=None, phase=None, shared_memory=None, shared_geometry=None):
        validate_batching(max_batch_size, max_wait_ms)
        if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
            raise ValueError("inference workers must be a positive integer")
        self.evaluators = evaluators
        self._context = context
        self.workers, self.max_batch_size = workers, max_batch_size
        self.cuda_batching = any(getattr(e, "cuda", None) is not None for e in evaluators.values())
        self.shared_slots = None
        self._shared_pending = {}
        self.coreml_batching = bool(evaluators) and all(
            getattr(e, 'backend', None) == 'coreml' for e in evaluators.values())
        if shared_memory is None:
            shared_memory = any(getattr(getattr(getattr(e, 'cuda', None), 'settings', None),
                                        'shared_memory', False) for e in evaluators.values())
        if shared_memory:
            from .inference_ipc import SharedInferenceSlots
            if shared_geometry is None:
                geometries = {(e.model.config.channels, size, size) for e in evaluators.values()
                              if getattr(e, 'cuda', None) is not None for size in e.cuda.prepared_board_sizes}
                if len(geometries) != 1:
                    raise ValueError('shared inference requires one prepared geometry')
                shared_geometry = geometries.pop()
            # Bound host storage even when the GPU cap is much larger than
            # individual leaf requests. Larger requests use the queue path.
            self.shared_slots = SharedInferenceSlots(context, workers, min(max_batch_size, 32), shared_geometry)
        self._device_evaluators = {}
        views = {key: evaluator.device_evaluators() if hasattr(evaluator, 'device_evaluators') else None
                 for key, evaluator in evaluators.items()}
        if views and all(views.values()):
            self.max_batch_size = min(max_batch_size, *(e.coreml.device_batch_size for e in evaluators.values()))
            self._device_evaluators = {d: {key: view[d] for key, view in views.items()} for d in ('ane', 'gpu')}
        elif self.cuda_batching and any(getattr(e.cuda.settings, 'async_inference', False)
                                       for e in evaluators.values() if getattr(e, 'cuda', None) is not None):
            # A persistent CUDA executor lets the receiver drain worker queues
            # while the device is busy, preserving model/geometry isolation.
            self._device_evaluators = {'cuda': evaluators}
            depth = max(e.cuda.settings.inference_queue_depth for e in evaluators.values())
            if depth > 1 and not all(e.cuda.settings.process_inference for e in evaluators.values()):
                raise ValueError('CUDA inference prefetch requires process_inference')
            for index in range(1, depth):
                # Logical queue slots share one serialized GPU process. Queue
                # the next real batch while the current batch is executing.
                self._device_evaluators[f'cuda-queued-{index}'] = evaluators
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
        self._cuda_executor = None
        self.cuda_process = any(getattr(getattr(getattr(e, 'cuda', None), 'settings', None),
                                       'process_inference', False) for e in evaluators.values())
        if self.cuda_process and ('cuda' not in self._device_evaluators or self.shared_slots is None):
            raise ValueError('CUDA process inference requires asynchronous shared-memory inference')
        self.report, self.phase = report, phase
        self._stats = defaultdict(lambda: {"requests": 0, "calls": 0, "positions": 0,
                                           "max_batch_size": 0, "cross_client_batches": 0,
                                           "forward_seconds": 0.0, "batch_histogram": Counter()})

    def update_coreml_tail(self, remaining):
        """Only count games once no more can be submitted to these workers."""
        if not self.coreml_batching or self.max_wait <= 0 or remaining != 1:
            return
        # Each game has one synchronous request. No other client can fill
        # a partial batch after the penultimate game exits.
        self.max_wait = 0.0
        if self.report is not None:
            self.report({"event": f"{self.phase}_tail_batching", "pending_games": remaining,
                         "inference_wait_ms": 0.0})

    @property
    def channels(self):
        base = self.requests, self.responses, self.ids, self.stopped, self.max_batch_size
        return base if self.shared_slots is None else (*base, self.shared_slots)

    def _get_request(self, **kwargs):
        request = self.requests.get(**kwargs)
        if request is None or not isinstance(request[3], int):
            return request
        client, request_id, key, rows, marker = request
        if self.shared_slots is None or marker is not None or not 0 < rows <= self.shared_slots.rows:
            raise ValueError('invalid shared inference request')
        if client in self._shared_pending:
            raise ValueError('shared inference client already has a request in flight')
        features, legal, _ = self.shared_slots.views(client)
        self._shared_pending[client] = request_id
        return client, request_id, key, features[:rows], legal[:rows]

    def _respond(self, client, request_id, key, outputs, error):
        if self._shared_pending.get(client) == request_id:
            if error is None and outputs is not None:
                target = self.shared_slots.views(client)[2]
                n = len(outputs[0])
                target[:n, :-2] = outputs[0]
                target[:n, -2] = outputs[1]
                target[:n, -1] = outputs[2]
            del self._shared_pending[client]
            outputs = None
        self.responses[client].put((key, request_id, outputs, error))

    def __enter__(self):
        if self.cuda_process:
            from .cuda_process import CUDAProcessExecutor
            self._cuda_executor = CUDAProcessExecutor(self.evaluators, self._context, self.shared_slots)
        elif 'cuda' in self._device_evaluators:
            self._cuda_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inference-cuda')
            try:
                for evaluator in self.evaluators.values():
                    cuda = evaluator.cuda
                    for size in sorted(cuda.prepared_board_sizes):
                        self._cuda_executor.submit(cuda.prepare, size, cuda.settings.inference_batch_sizes,
                                                   force=True).result()
            except BaseException:
                self._cuda_executor.shutdown(wait=True, cancel_futures=True)
                self._cuda_executor = None
                raise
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
        if self.error is not None:
            raise RuntimeError(f"central inference server failed: {self.error}") from exc[1]

    def stats(self):
        result = {}
        for key, values in self._stats.items():
            result[key] = {**values, "batch_histogram": dict(values["batch_histogram"]),
                           "transport": "shared-memory-with-queue-fallback" if self.shared_slots else "queue",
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
                if self.cuda_process:
                    result[key].update(scheduler='single-cuda-process-prefetch',
                                       inference_queue_depth=len(self._device_evaluators),
                                       forward_time_semantics='sum of queued RPC intervals; not wall time')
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
                self._respond(client_id, request_id, key, result, None)
                offset += count
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            for client_id, request_id, key, *_ in requests:
                self._respond(client_id, request_id, key, None, message)

    def _serve(self):
        if self._device_evaluators:
            return self._serve_async()
        started = last_report = time.monotonic()
        try:
            while not self.stopped.is_set():
                first = self._get_request()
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
                    if self.coreml_batching:
                        # Single ANE invokes the same physical model repeatedly
                        # for a larger aggregate. A full bucket needs no padding.
                        cap = min(self.max_batch_size, self.evaluators[first[2]].coreml.batch_size)
                        if rows[(first[2], first[3].shape[1:])] % cap == 0:
                            break
                    try:
                        remaining = deadline - time.monotonic()
                        request = (self._get_request(timeout=remaining) if remaining > 0
                                   else self._get_request(block=False))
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
                    request = self._get_request()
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
        executor = self._cuda_executor or ThreadPoolExecutor(
            max_workers=len(self._device_evaluators), thread_name_prefix="inference-device")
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
                    if not self.cuda_process and (len(outputs) != 3 or any(len(a) != count for a in outputs)):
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
                        result = (outputs.get(client) if self.cuda_process else
                                  tuple(np.asarray(a[offset:offset+n], np.float32) for a in outputs))
                        self._respond(client, request, model, result, None)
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
                    # Dual Core ML has identical per-device caps. While the
                    # oldest partial group is collecting, let a full request
                    # run without resetting the older group's deadline.
                    if not batches and self.coreml_batching and len(pending) > 1:
                        for i, (request, _) in enumerate(pending):
                            if len(request[3]) == self.max_batch_size:
                                selections = {d: [i] for d in self.device_batch_sizes}
                                batches = {d: [request] for d in self.device_batch_sizes}
                                break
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
                    model_key = batch[0][2]
                    selected = set(selections[device])
                    pending = [r for i, r in enumerate(pending) if i not in selected]
                    began = time.perf_counter()
                    if self.cuda_process:
                        descriptors = [(client, request, key, len(features), None)
                                       if self._shared_pending.get(client) == request else
                                       (client, request, key, features, legal)
                                       for client, request, key, features, legal in batch]
                        future = executor.submit_batch(descriptors)
                    else:
                        features = batch[0][3] if len(batch) == 1 else np.concatenate([r[3] for r in batch])
                        legal = batch[0][4] if len(batch) == 1 else np.concatenate([r[4] for r in batch])
                        future = executor.submit(self._device_evaluators[device][model_key].evaluate_arrays, features, legal)
                    self.overlap_dispatches += bool(inflight)
                    inflight[device] = (future, batch, began)
                    future.add_done_callback(lambda _: inbox.put(('ready', None)))
                    self.device_calls[device] += 1
                    self._model_device_calls[model_key][device] += 1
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
