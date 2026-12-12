"""CUDA-only execution helpers. Importing this module never initializes CUDA.

The canonical model and checkpoints remain FP32. Execution choices are explicit
and failures (including compilation) are not silently converted to CPU/eager.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import time

import numpy as np
import torch

from .config import CUDAConfig


def cuda_hardware(device):
    device = torch.device(device)
    props = torch.cuda.get_device_properties(device)
    return {"name": props.name, "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory_bytes": props.total_memory, "torch_cuda": torch.version.cuda,
            "torch_arch_list": torch.cuda.get_arch_list()}


def configure_cuda(model, device, settings=None):
    settings = settings or CUDAConfig()
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("CUDA execution requires a CUDA device")
    torch.cuda.set_device(device)
    hardware = cuda_hardware(device)
    # RTX 5090 is sm_120. Old wheels can enumerate it and then fail at launch.
    if hardware["capability"][0] >= 12 and not any(
            arch.startswith(("sm_120", "compute_120")) for arch in hardware["torch_arch_list"]):
        raise RuntimeError("Blackwell GPU requires a PyTorch wheel with sm_120 support (CUDA 12.8+); install a current CUDA PyTorch build")
    torch.backends.cuda.matmul.allow_tf32 = settings.tf32
    torch.backends.cudnn.allow_tf32 = settings.tf32
    torch.backends.cudnn.benchmark = True
    # Two evaluation models times several static buckets exceed Dynamo's small
    # default per-code-object cache. Bound the cache explicitly instead of
    # accidentally hitting its limit and falling back to eager execution.
    import torch._dynamo.config as dynamo_config
    limit_name = "recompile_limit" if hasattr(dynamo_config, "recompile_limit") else "cache_size_limit"
    setattr(dynamo_config, limit_name, max(64, getattr(dynamo_config, limit_name)))
    for block in model.blocks:
        block.use_sdpa = settings.sdpa
    return hardware


def precision_dtype(precision, device):
    if precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("requested BF16 is unsupported by this CUDA GPU/build")
        return torch.bfloat16
    return {"fp32": torch.float32, "fp16": torch.float16}[precision]


def autocast_context(dtype):
    return nullcontext() if dtype == torch.float32 else torch.autocast("cuda", dtype=dtype)


def compile_callable(fn, enabled, mode):
    return torch.compile(fn, mode=mode, dynamic=False, fullgraph=True) if enabled else fn


def portable_optimizer_state(optimizer):
    """No CUDA storage or backend-specific Adam flags cross the disk boundary."""
    raw = optimizer.state_dict()
    state = {key: {name: value.detach().cpu().clone() if torch.is_tensor(value) else value
                   for name, value in fields.items()} for key, fields in raw["state"].items()}
    groups = deepcopy(raw["param_groups"])
    for group in groups:
        group.update(fused=None, foreach=None, capturable=False)
    return {"state": state, "param_groups": groups}


class CUDALearner:
    def __init__(self, model, config, optimizer_state=None, training_state=None):
        from .train import losses
        self.model, self.config = model, config
        self.device = next(model.parameters()).device
        self.device_label = str(self.device)
        settings = config.cuda
        self.hardware = configure_cuda(model, self.device, settings)
        self.dtype = precision_dtype(settings.train_precision, self.device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.lr,
                                           weight_decay=config.train.weight_decay,
                                           fused=settings.fused_adamw)
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
            # Loaded Mac/CPU groups must not turn off the requested CUDA optimizer.
            for group in self.optimizer.param_groups:
                group.update(fused=settings.fused_adamw, foreach=None, capturable=False)
            if settings.fused_adamw:
                for state in self.optimizer.state.values():
                    if "step" in state:
                        state["step"] = state["step"].to(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        if training_state and training_state.get("grad_scaler") and self.scaler.is_enabled():
            self.scaler.load_state_dict(training_state["grad_scaler"])
        # Geometry must exist before Dynamo sees forward; it is nonpersistent.
        model._geometry(torch.empty(1, config.model.channels, config.board_size,
                                    config.board_size, device=self.device))

        def forward_loss(batch):
            with autocast_context(self.dtype):
                output = model(batch["features"], batch["legal"])
            # Reductions, Gaussian/Student-t and legal policy masking stay FP32.
            output = {key: value.float() for key, value in output.items()}
            return losses(output, batch, config.train)

        self.forward_loss = compile_callable(forward_loss, settings.compile_train, settings.train_compile_mode)
        self.execution = {"precision": settings.train_precision, "compile": settings.compile_train,
                          "compile_mode": settings.train_compile_mode, "fused_adamw": settings.fused_adamw,
                          "sdpa": settings.sdpa, "tf32": settings.tf32,
                          "prefetch": settings.prefetch, "hardware": self.hardware}

    def step(self, batch):
        if self.config.cuda.compile_train and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.forward_loss(batch)
        self.scaler.scale(loss["total"]).backward()
        self.scaler.unscale_(self.optimizer)
        # One readback checks *all* losses and the gradient norm before updating.
        # Avoid a separate loss.item() + clip(error_if_nonfinite=True) synchronization.
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip,
                                              error_if_nonfinite=False, foreach=True)
        values = torch.stack([value.detach() for value in loss.values()] + [grad.detach()]).float().cpu()
        if not torch.isfinite(values).all():
            raise FloatingPointError("nonfinite CUDA loss or gradient norm; optimizer was not updated")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return dict(zip((*loss, "grad_norm"), values.tolist()))

    def sync_model(self):
        torch.cuda.synchronize(self.device)

    def state_dict(self):
        return portable_optimizer_state(self.optimizer)

    def training_state(self):
        return {"grad_scaler": self.scaler.state_dict()}

    def close(self):
        self.forward_loss = None
        self.optimizer = None
        self.model = self.scaler = None


class CUDABatches:
    """One bounded producer overlaps CPU sampling/augmentation and H2D with compute.

    Exactly `steps` batches are sampled in order on normal completion; aborting
    may have prepared one unused batch, and no checkpoint is saved on failure.
    Normal completion never consumes a hidden extra RNG draw. No full replay
    copy on the GPU, and no unbounded queue of pinned allocations.
    """
    def __init__(self, replay, rng, batch_size, steps, device, prefetch=True):
        self.replay, self.rng, self.batch_size = replay, rng, batch_size
        self.device, self.remaining = torch.device(device), steps
        self.prefetch = prefetch
        self.stream = torch.cuda.Stream(device=self.device) if prefetch else None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuda-batch") if prefetch else None
        self.future = self.pool.submit(self._stage) if prefetch and steps else None
        self.hosts = []

    def _stage(self):
        from .data import augment
        arrays = augment(self.replay.sample(self.rng, self.batch_size), self.rng, copy=False)
        host = {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in arrays.items()}
        if not self.prefetch:
            return {key: value.to(self.device) for key, value in host.items()}, None, None
        # Worker threads must select the requested GPU explicitly (also for cuda:1).
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            host = {key: value.pin_memory() for key, value in host.items()}
            batch = {key: value.to(self.device, non_blocking=True) for key, value in host.items()}
            event = torch.cuda.Event()
            event.record(self.stream)
        return batch, event, host

    def __iter__(self):
        return self

    def __next__(self):
        if self.remaining <= 0:
            raise StopIteration
        batch, event, host = self.future.result() if self.pool else self._stage()
        self.remaining -= 1
        if event is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(event)
            for value in batch.values():
                value.record_stream(current)
            self.hosts = [(e, h) for e, h in self.hosts if not e.query()]
            self.hosts.append((event, host))
        self.future = self.pool.submit(self._stage) if self.pool and self.remaining else None
        return batch

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        if self.stream:
            self.stream.synchronize()
        self.pool = self.stream = self.future = None
        self.hosts.clear()


class CUDAInference:
    """Single-device predictor with bounded, reusable batch/geometry buckets."""
    def __init__(self, model, device, settings=None):
        self.model, self.device = model, torch.device(device)
        self.settings = settings or CUDAConfig()
        self.hardware = configure_cuda(model, self.device, self.settings)
        self.dtype = precision_dtype(self.settings.inference_precision, self.device)
        self.runners = {}
        self.input_buffers = {}
        self.prepare_seconds = 0.0

    def _runner(self, board_size):
        if board_size not in self.runners:
            self.model.eval()
            self.model._geometry(torch.empty(1, self.model.config.channels, board_size, board_size,
                                              device=self.device))

            def predict(features):
                with autocast_context(self.dtype):
                    raw = self.model(features)
                # Search uses three heads; compiler can eliminate unused aux heads.
                return raw["policy_logits"].float(), raw["value_logits"].float(), raw["score_mean"].float()

            self.runners[board_size] = compile_callable(predict, self.settings.compile_inference,
                                                       self.settings.inference_compile_mode)
        return self.runners[board_size]

    @torch.inference_mode()
    def prepare(self, board_size, batch_sizes):
        started = time.perf_counter()
        for count in batch_sizes:
            features = np.zeros((count, self.model.config.channels, board_size, board_size), np.float32)
            legal = np.ones((count, board_size * board_size + 1), bool)
            self.evaluate(features, legal)
        torch.cuda.synchronize(self.device)
        self.prepare_seconds += time.perf_counter() - started

    @torch.inference_mode()
    def evaluate(self, features, legal):
        # The centralized service runs in a fresh host thread. Select the
        # correct device there too, including CUDA Graphs on cuda:1 and beyond.
        torch.cuda.set_device(self.device)
        size, count = features.shape[-1], len(features)
        cap = self.settings.inference_batch_sizes[-1]
        if count > cap:
            parts = [self.evaluate(features[start:start+cap], legal[start:start+cap])
                     for start in range(0, count, cap)]
            return tuple(np.concatenate([part[i] for part in parts]) for i in range(3))
        bucket = next(n for n in self.settings.inference_batch_sizes if n >= count)
        key = (size, bucket)
        if key not in self.input_buffers:
            shape = (bucket, self.model.config.channels, size, size)
            self.input_buffers[key] = (torch.empty(shape, pin_memory=True),
                                       torch.empty(shape, device=self.device))
        host, gpu = self.input_buffers[key]
        # Padding never affects other boards; no cross-board attention.
        if count < bucket:
            host[count:].zero_()
        host[:count].copy_(torch.from_numpy(np.ascontiguousarray(features)))
        gpu.copy_(host, non_blocking=True)
        # mark_step_begin avoids graph-owned outputs being reused across requests.
        if self.settings.compile_inference and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        policy, wdl, score = self._runner(size)(gpu)
        mask = torch.as_tensor(np.ascontiguousarray(legal), device=self.device, dtype=torch.bool)
        policy = policy[:count].masked_fill(~mask, float("-inf")).softmax(-1)
        wdl = wdl[:count].softmax(-1)
        # A single D2H transfer/synchronization for the entire search response.
        packed = torch.cat((policy, (wdl[:, 2]-wdl[:, 0])[:, None], score[:count, None]), dim=1).cpu().numpy()
        if not np.isfinite(packed).all():
            raise FloatingPointError("nonfinite CUDA search output")
        return (packed[:, :-2].copy(), packed[:, -2].copy(), packed[:, -1].copy())

    def close(self):
        torch.cuda.synchronize(self.device)
        self.runners.clear()
        self.input_buffers.clear()
