"""A dedicated main-thread CUDA owner with shared-memory batch descriptors."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from queue import Queue
import threading

_RUNTIMES = None
_SLOTS = None
_PREPARED = None


def initialize_cuda_process(models, device, settings, sizes, slots, preparation_queue):
    import torch
    from .model import PolicyValueNet
    from .cuda_runtime import CUDAInference
    global _RUNTIMES, _SLOTS, _PREPARED
    torch.set_num_threads(1)
    _SLOTS = [slots.views(i) for i in range(slots.workers)]
    _RUNTIMES = {}
    # This process owns CUDA on its main thread; no deferred executor warmup.
    settings = replace(settings, async_inference=False, process_inference=False)
    for key, (config, state, staged_value) in models.items():
        model = PolicyValueNet(config)
        model.load_state_dict(state)
        runtime = CUDAInference(model.to(device).eval(), device, settings, staged_value=staged_value)
        for size in sizes:
            runtime.prepare(size, settings.inference_batch_sizes)
        _RUNTIMES[key] = runtime
    _PREPARED = Queue(maxsize=settings.inference_queue_depth)

    def prepare_inputs():
        # CPU packing runs ahead of the CUDA owner. No graph/kernel is
        # captured or executed from this thread, and each staged batch owns
        # its pinned buffers until the main thread completes its readback.
        with torch.inference_mode():
            while True:
                descriptors = preparation_queue.get()
                if descriptors is None:
                    return
                try:
                    requests = decode_requests(descriptors)
                    runtime = _RUNTIMES[requests[0][2]]
                    count = sum(len(r[3]) for r in requests)
                    bucket = next(n for n in runtime.settings.inference_batch_sizes if n >= count)
                    shape = (bucket, *requests[0][3].shape[1:])
                    host = torch.empty(shape, dtype=torch.float32, pin_memory=True)
                    legal = torch.empty((bucket, requests[0][4].shape[1]), dtype=torch.bool, pin_memory=True)
                    offset = 0
                    for _, _, _, x, mask, _ in requests:
                        end = offset + len(x)
                        host[offset:end].copy_(torch.from_numpy(x))
                        legal[offset:end].copy_(torch.from_numpy(mask))
                        offset = end
                    host[count:].zero_()
                    legal[count:].fill_(True)
                    _PREPARED.put((requests, host, legal, count, None))
                except BaseException as error:
                    _PREPARED.put((None, None, None, None, error))

    threading.Thread(target=prepare_inputs, name='cuda-input-preparation', daemon=True).start()


def cuda_process_ready():
    return True


def decode_requests(descriptors):
    requests = []
    for client, request, key, features, legal in descriptors:
        if isinstance(features, int):
            count = features
            x, mask, _ = _SLOTS[client]
            requests.append((client, request, key, x[:count], mask[:count], True))
        else:
            requests.append((client, request, key, features, legal, False))
    return requests


def evaluate_prepared_batch():
    requests, host, legal, count, error = _PREPARED.get()
    if error is not None:
        raise error
    features = host.numpy()[:count]
    outputs = _RUNTIMES[requests[0][2]].evaluate(features, legal.numpy()[:count],
                                               pinned_inputs=(host, legal))
    if len(outputs) != 3 or any(len(value) != len(features) for value in outputs):
        raise ValueError('invalid CUDA process output shapes')
    raw, offset = {}, 0
    for client, request, _, features, _, shared in requests:
        n = len(features)
        if shared:
            target = _SLOTS[client][2]
            target[:n, :-2] = outputs[0][offset:offset+n]
            target[:n, -2] = outputs[1][offset:offset+n]
            target[:n, -1] = outputs[2][offset:offset+n]
        else:
            raw[client] = tuple(value[offset:offset+n].copy() for value in outputs)
        offset += n
    return raw


class CUDAProcessExecutor:
    def __init__(self, evaluators, context, slots):
        if slots is None:
            raise ValueError('CUDA process inference requires shared memory')
        first = next(iter(evaluators.values())).cuda
        models = {key: (e.model.config, {name: value.detach().cpu() for name, value in e.model.state_dict().items()},
                        e.cuda.staged_value)
                  for key, e in evaluators.items()}
        self.preparation_queue = context.Queue(maxsize=first.settings.inference_queue_depth)
        self.pool = ProcessPoolExecutor(1, mp_context=context, initializer=initialize_cuda_process,
                                       initargs=(models, first.device, first.settings,
                                                 sorted(first.prepared_board_sizes), slots, self.preparation_queue))
        try:
            self.pool.submit(cuda_process_ready).result()
        except BaseException:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.preparation_queue.cancel_join_thread()
            self.preparation_queue.close()
            raise

    def submit_batch(self, descriptors):
        self.preparation_queue.put(descriptors)
        return self.pool.submit(evaluate_prepared_batch)

    def shutdown(self, **kwargs):
        try:
            self.pool.shutdown(**kwargs)
        finally:
            self.preparation_queue.cancel_join_thread()
            self.preparation_queue.close()
