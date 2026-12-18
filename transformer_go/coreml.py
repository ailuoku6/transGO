"""Optional Apple Neural Engine inference via Core ML (CPU_AND_NE).

Only immutable inference snapshots are converted. Training is independent;
Core ML decides which supported operations actually execute on the ANE.
"""
from copy import deepcopy
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


OUTPUT_NAMES = ("policy_logits", "value_logits", "score_mean", "score_logvar",
                "ownership_logits", "moves_left")
EXPORT_VERSION = 1


def coreml_report():
    """Report eligibility, not evidence of actual Neural Engine execution."""
    try:
        version = importlib.metadata.version("coremltools")
    except importlib.metadata.PackageNotFoundError:
        version = None
    macos = platform.mac_ver()[0]
    eligible = (platform.system() == "Darwin" and platform.machine() == "arm64"
                and bool(macos) and int(macos.split(".")[0]) >= 13)
    return {"installed": version is not None, "version": version,
            "hardware_eligible": eligible, "compute_units": ["CPU_AND_NE", "CPU_AND_GPU"],
            "default_execution": "dual",
            "ane_execution_verified": False}


def require_coreml():
    status = coreml_report()
    if not status["hardware_eligible"]:
        raise RuntimeError("Core ML Neural Engine inference requires Apple Silicon and macOS 13+")
    try:
        import coremltools as ct
    except ImportError as error:
        raise RuntimeError("Core ML backend requires the optional dependency: "
                           "python -m pip install -e '.[coreml]'") from error
    return ct


class ExportNetwork(nn.Module):
    """Fixed geometry, with explicit, global-only SDPA, or chunked attention.

    Coordinates and local masks are constants for each exported board size.
    All learned weights and all six prediction heads match PolicyValueNet.
    Legal-move masking is applied on CPU after prediction, outside this graph.
    """
    def __init__(self, model, board_size, batch_size=1, *, attention="explicit"):
        super().__init__()
        if attention not in ("explicit", "sdpa_global", "chunked"):
            raise ValueError("invalid attention implementation")
        self.attention = attention
        self.net = deepcopy(model).cpu().float().eval().requires_grad_(False)
        self.board_size = board_size
        self.batch_size = batch_size
        self.tokens = board_size * board_size + 1
        d = self.net.config.width
        self.heads = self.net.config.heads
        self.head_dim = d // self.heads
        axis = torch.linspace(-1, 1, board_size)
        row, col = torch.meshgrid(axis, axis, indexing="ij")
        coords = torch.stack([row, col, (math.pi * row).sin(), (math.pi * row).cos(),
                              (math.pi * col).sin(), (math.pi * col).cos()], dim=-1).reshape(-1, 6)
        self.register_buffer("position", self.net.position(coords).detach())
        axis = torch.arange(board_size)
        row, col = torch.meshgrid(axis, axis, indexing="ij")
        points = torch.stack([row.flatten(), col.flatten()], dim=1)
        distant = (points[:, None] - points[None, :]).abs().amax(-1) > self.net.config.window // 2
        mask = torch.zeros(self.tokens, self.tokens, dtype=torch.bool)
        mask[:-1, :-1] = distant
        mask[-1, :-1] = True
        mask[:-1, -1] = True
        self.register_buffer("attention_bias", torch.zeros_like(mask, dtype=torch.float32).masked_fill(mask, -math.inf))

    def forward(self, features):
        batch = self.batch_size
        x = self.net.stem(self.net.masked_features(features)).flatten(2).transpose(1, 2) + self.position
        x = torch.cat([x, self.net.pass_token.expand(batch, -1, -1)], dim=1)
        for index, block in enumerate(self.net.blocks):
            h = block.norm1(x)
            q, k, v = F.linear(h, block.attention.in_proj_weight,
                               block.attention.in_proj_bias).chunk(3, dim=-1)
            q = q.reshape(batch, self.tokens, self.heads, self.head_dim).transpose(1, 2)
            k = k.reshape(batch, self.tokens, self.heads, self.head_dim).transpose(1, 2)
            v = v.reshape(batch, self.tokens, self.heads, self.head_dim).transpose(1, 2)
            bias = self.attention_bias if (index + 1) % self.net.config.global_every else None
            if self.attention == "chunked":
                parts = []
                for start in range(0, self.tokens, 64):
                    weights = (q[:, :, start:start + 64] * (self.head_dim ** -0.5)) @ k.transpose(-2, -1)
                    if bias is not None:
                        weights = weights + bias[start:start + 64]
                    parts.append(weights.softmax(-1) @ v)
                h = torch.cat(parts, dim=2)
            elif self.attention == "sdpa_global" and bias is None:
                # Masked native SDPA failed hardware parity on macOS 27.2:
                # CPU/ANE results behaved like unmasked attention. Keep local
                # layers explicit even though the MIL mask input is present.
                h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
            else:
                weights = (q * (self.head_dim ** -0.5)) @ k.transpose(-2, -1)
                if bias is not None:
                    weights = weights + bias
                h = weights.softmax(-1) @ v
            h = h.transpose(1, 2).reshape(batch, self.tokens, -1)
            x = x + block.attention.out_proj(h)
            a, b = block.up(block.norm2(x)).chunk(2, dim=-1)
            x = x + block.down(F.silu(a) * b)
        x = self.net.norm(x)
        pooled = self.net.pool(x)
        score = self.net.score(pooled)
        return (self.net.policy(x).squeeze(-1), self.net.value(pooled), score[:, 0],
                score[:, 1].clamp(-8, 8),
                self.net.ownership(x[:, :-1]).reshape(batch, self.board_size, self.board_size, 3),
                F.softplus(self.net.moves(pooled).squeeze(-1)))


class CoreMLBackend:
    def __init__(self, model, batch_size=16, cache_dir="runs/coreml", *, attention="explicit",
                 adaptive=False, layout="linear", split_projections=True):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("coreml_batch_size must be a positive integer")
        self.ct = require_coreml()
        if attention not in ("explicit", "sdpa_global", "chunked"):
            raise ValueError("invalid attention implementation")
        if attention == "sdpa_global" and int(platform.mac_ver()[0].split(".")[0]) < 15:
            raise RuntimeError("native Core ML SDPA requires macOS 15+")
        self.attention = attention
        if layout not in ("linear", "channel_first", "auto"):
            raise ValueError("invalid Core ML layout")
        if layout != "linear" and attention != "explicit":
            raise ValueError("channel-first layout requires explicit attention")
        self.layout = layout
        self.split_projections = split_projections
        # Never move or mutate the learner/shared PyTorch module itself.
        self.model = deepcopy(model).cpu().float().eval().requires_grad_(False)
        self.batch_size = batch_size
        self.batch_sizes = sorted({batch_size} | ({1} | {
            2 ** power for power in range(3, batch_size.bit_length()) if 2 ** power < batch_size
        } if adaptive else set()))
        self.cache_dir = Path(cache_dir)
        self.models = {}
        metadata = {"export_version": EXPORT_VERSION, "model": asdict(model.config),
                    "torch": str(torch.__version__), "coremltools": self.ct.__version__,
                    "batch_size": batch_size}
        for key, default in (("pooling", "mean"), ("sparse_local", False), ("move_hints", True)):
            if metadata["model"].get(key) == default:
                metadata["model"].pop(key)
        # Keep the original explicit graph's identity so its existing cache remains usable.
        if attention != "explicit":
            metadata["attention"] = attention
        if layout != "linear":
            metadata.update(layout=layout, layout_version=1)
        self._metadata = metadata
        self.fingerprint = self._fingerprint(batch_size)
        self._stats = Counter()

    def _fingerprint(self, batch_size):
        metadata = {**self._metadata, "batch_size": batch_size}
        if self.layout != "linear" and self.split_projections and batch_size == 64:
            metadata["split_projection_version"] = 1
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
        for name, tensor in sorted(self.model.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.contiguous().numpy().tobytes())
        return digest.hexdigest()

    def prepare(self, board_size):
        # Compile every usable shape before workers start their RPC timeouts.
        for batch_size in self.batch_sizes:
            self._load_model(board_size, batch_size)

    def export_package(self, board_size, batch_size):
        """Export without loading a device runtime in the parent process."""
        ct = self.ct
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = self.fingerprint if batch_size == self.batch_size else self._fingerprint(batch_size)
        package = self.cache_dir / f"{fingerprint}-{board_size}x{board_size}.mlpackage"
        if not package.exists():
            if self.layout == "channel_first" or (self.layout == "auto" and board_size == 19):
                from .coreml_layout import ChannelFirstNetwork
                # Only enable the shape measured with paired real-weight
                # forwards and spawned MCTS. Preserve other batch graphs.
                network = ChannelFirstNetwork(self.model, board_size, batch_size,
                    split_projections=self.split_projections and board_size == 19 and batch_size == 64).eval()
            else:
                network = ExportNetwork(self.model, board_size, batch_size, attention=self.attention).eval()
            example = torch.zeros(batch_size, self.model.config.channels, board_size, board_size)
            with torch.inference_mode():
                # ExportNetwork is fixed-shape and separately parity-tested.
                # Avoid two extra full forwards for the tracer's replay check.
                traced = torch.jit.trace(network, example, check_trace=False)
            converted = ct.convert(
                traced, convert_to="mlprogram",
                minimum_deployment_target=ct.target.macOS15 if self.attention == "sdpa_global" else ct.target.macOS13,
                inputs=[ct.TensorType(name="features", shape=example.shape, dtype=np.float32)],
                outputs=[ct.TensorType(name=name, dtype=np.float32) for name in OUTPUT_NAMES],
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True,
            )
            converted.short_description = "Transformer Go frozen inference snapshot; runtime selects compute devices"
            # Publish only complete packages; concurrent converters may share a cache.
            with TemporaryDirectory(prefix="export-", dir=self.cache_dir) as temporary:
                staged = Path(temporary) / "model.mlpackage"
                converted.save(str(staged))
                try:
                    staged.rename(package)
                except OSError:
                    if not package.is_dir():
                        raise
        return package

    def _load_model(self, board_size, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        key = board_size if batch_size == self.batch_size else (board_size, batch_size)
        if key in self.models:
            return self.models[key]
        ct = self.ct
        package = self.export_package(board_size, batch_size)
        try:
            compiled = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
        except Exception as error:
            raise RuntimeError(f"Core ML failed to load {package}; no PyTorch fallback: {error}") from error
        self.models[key] = compiled
        return compiled

    def close(self):
        self.models.clear()

    def stats(self):
        physical = self._stats["physical_positions"]
        return {**self._stats, "batch_sizes": self.batch_sizes, "layout": self.layout,
                "utilization": self._stats["positions"] / physical if physical else 0.0}

    def predict(self, features):
        features = np.asarray(features, dtype=np.float32)
        if (features.ndim != 4 or features.shape[0] < 1 or
                features.shape[1] != self.model.config.channels or
                features.shape[2] != features.shape[3] or not 2 <= features.shape[2] <= 19):
            raise ValueError("Core ML inference expects nonempty [batch,21,N,N], N in [2,19]")
        outputs = None
        for start in range(0, len(features), self.batch_size):
            chunk = features[start:start + self.batch_size]
            batch_size = next(size for size in self.batch_sizes if size >= len(chunk))
            model = (self._load_model(features.shape[2]) if batch_size == self.batch_size
                     else self._load_model(features.shape[2], batch_size))
            if len(chunk) == batch_size:
                padded = np.ascontiguousarray(chunk)
            else:
                padded = np.zeros((batch_size, *features.shape[1:]), dtype=np.float32)
                padded[:len(chunk)] = chunk
            try:
                result = model.predict({"features": padded})
            except Exception as error:
                raise RuntimeError(f"Core ML CPU_AND_NE prediction failed for {features.shape[2]}x{features.shape[2]} "
                                   f"(batch {batch_size}): {error}") from error
            if outputs is None:
                outputs = {name: np.empty((len(features), *np.shape(result[name])[1:]), dtype=np.float32)
                           for name in OUTPUT_NAMES}
            for name in OUTPUT_NAMES:
                value = np.asarray(result[name], dtype=np.float32)[:len(chunk)]
                if not np.isfinite(value).all():
                    raise RuntimeError("Core ML produced non-finite predictions")
                # Copy once into owned results, without per-chunk copy + concatenation.
                outputs[name][start:start + len(chunk)] = value
            self._stats["calls"] += 1
            self._stats["positions"] += len(chunk)
            self._stats["physical_positions"] += batch_size
        return outputs

    def compute_plan_report(self, board_size):
        """Static device preferences, never a claim about runtime utilization."""
        try:
            model = self._load_model(board_size)
            plan = self.ct.models.compute_plan.MLComputePlan.load_from_path(
                model.get_compiled_model_path(), compute_units=self.ct.ComputeUnit.CPU_AND_NE)
            counts = Counter()
            operators = {}
            estimated_costs = Counter()
            get_cost = getattr(plan, "get_estimated_cost_for_mlprogram_operation", None)
            costs_available = False
            labels = {"MLNeuralEngineComputeDevice": "neural_engine", "MLCPUComputeDevice": "cpu",
                      "MLGPUComputeDevice": "gpu"}

            def visit(block):
                nonlocal costs_available
                for operation in block.operations:
                    usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
                    name = type(usage.preferred_compute_device).__name__ if usage else "unknown"
                    device = labels.get(name, "unclassified")
                    counts[device] += 1
                    op_type = getattr(operation, "operator_name", "unknown")
                    operators.setdefault(op_type, Counter())[device] += 1
                    if get_cost is not None:
                        cost = get_cost(operation)
                        if cost is not None:
                            costs_available = True
                            estimated_costs[op_type] += cost.weight
                    for nested in operation.blocks:
                        visit(nested)

            for function in plan.model_structure.program.functions.values():
                visit(function.block)
            return {"available": True, "evidence": "static_compute_plan",
                    "preferred_operations": dict(counts),
                    "operators": {name: dict(devices) for name, devices in operators.items()},
                    "estimated_cost_weights": dict(estimated_costs) if costs_available else None,
                    "runtime_operator_latency_measured": False,
                    "attention": self.attention, "layout": self.layout,
                    "split_projections": self.layout != "linear" and self.split_projections
                                         and board_size == 19 and self.batch_size == 64,
                    "runtime_utilization_measured": False}
        except Exception as error:
            return {"available": False, "reason": str(error), "runtime_utilization_measured": False}
