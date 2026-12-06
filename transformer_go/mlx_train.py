"""Compiled MLX learner with a portable PyTorch AdamW checkpoint boundary.

Weights and moments keep PyTorch names and layouts. Only the execution backend
changes; checkpoint readers, Core ML exporters and replay sampling stay shared.
"""
from copy import deepcopy
import gc
import math

import numpy as np
import torch

from .mlx_model import MLXTrainingNetwork, mlx_losses


def validate_mlx(config):
    try:
        import mlx.core as mx
    except ImportError as error:
        raise RuntimeError("MLX training requires Apple Silicon and the optional dependency: pip install -e '.[mlx]'") from error
    if config.device not in ("auto", "mps", "cpu"):
        raise ValueError("MLX training supports device auto/mps (Metal) or cpu (reference only)")
    if config.device != "cpu" and not mx.metal.is_available():
        raise RuntimeError("MLX Metal GPU is unavailable; no automatic CPU fallback")
    return mx


class MLXLearner:
    def __init__(self, model, config, optimizer_state=None):
        self.mx = mx = validate_mlx(config)
        self.device = mx.cpu if config.device == "cpu" else mx.gpu
        self.device_label = "mlx-cpu" if config.device == "cpu" else "mlx-gpu"
        self.model = model
        # Use the same canonical parameter ordering and param-group defaults as
        # the existing trainer, without allocating a second set of moments.
        portable = torch.optim.AdamW(model.parameters(), lr=config.train.lr,
                                     weight_decay=config.train.weight_decay).state_dict()
        if optimizer_state is not None:
            portable = deepcopy(optimizer_state)
        self.group, step = self._validate_state(portable, model)
        with mx.stream(self.device):
            self.net = MLXTrainingNetwork(model, config.board_size)
            self.params = self.net.parameters(model)
            import mlx.optimizers as optim
            self.optimizer = optim.AdamW(
                learning_rate=self.group["lr"], weight_decay=self.group["weight_decay"],
                betas=self.group["betas"], eps=self.group["eps"], bias_correction=True)
            self.optimizer.init(self.params)
            self.optimizer.state["step"] = mx.array(step, mx.uint64)
            for name, key in zip(self.params, self.group["params"]):
                if key in portable["state"]:
                    state = portable["state"][key]
                    self.optimizer.state[name] = {
                        "m": mx.array(state["exp_avg"].detach().cpu().numpy()),
                        "v": mx.array(state["exp_avg_sq"].detach().cpu().numpy())}
            net, optimizer = self.net, self.optimizer
            def loss_fn(params, batch):
                metrics = mlx_losses(net(params, batch["features"], batch["legal"]), batch, config.train)
                return metrics["total"], metrics
            value_and_grad = mx.value_and_grad(loss_fn)
            def gradients(params, batch):
                (_, metrics), raw = value_and_grad(params, batch)
                clipped, norm = optim.clip_grad_norm(raw, config.train.grad_clip)
                return metrics, clipped, norm
            def update(params, grads):
                return optimizer.apply_gradients(grads, params)
            self.grad_fn = mx.compile(gradients)
            self.update_fn = mx.compile(update, inputs=optimizer.state, outputs=optimizer.state)
            mx.eval(self.params, optimizer.state)

    @staticmethod
    def _validate_state(portable, model):
        groups = portable["param_groups"]
        names = dict(model.named_parameters())
        if len(groups) != 1 or len(groups[0]["params"]) != len(names):
            raise ValueError("MLX requires the standard single-group AdamW checkpoint")
        group = groups[0]
        keys = group["params"]
        if len(set(keys)) != len(keys) or set(portable["state"]) - set(keys):
            raise ValueError("invalid AdamW parameter mapping")
        if group.get("param_names", list(names)) != list(names):
            raise ValueError("AdamW parameter names differ from model")
        if any(group.get(flag, False) for flag in ("amsgrad", "maximize", "differentiable", "capturable")):
            raise ValueError("unsupported AdamW options for MLX migration")
        if not all(math.isfinite(float(group[k])) and float(group[k]) >= 0 for k in ("lr", "eps", "weight_decay")):
            raise ValueError("invalid AdamW hyperparameters")
        if len(group["betas"]) != 2 or any(not 0 <= b < 1 for b in group["betas"]):
            raise ValueError("invalid AdamW betas")
        steps = set()
        for (name, param), key in zip(names.items(), keys):
            state = portable["state"].get(key)
            if state is None:
                steps.add(0)
                continue
            if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError(f"unsupported AdamW state for {name}")
            step = float(state["step"])
            if not math.isfinite(step) or step < 0 or step != int(step):
                raise ValueError("invalid AdamW step")
            steps.add(int(step))
            for field in ("exp_avg", "exp_avg_sq"):
                value = state[field]
                if value.shape != param.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                    raise ValueError(f"invalid AdamW {field} for {name}")
                if field == "exp_avg_sq" and (value < 0).any():
                    raise ValueError(f"negative AdamW second moment for {name}")
        if len(steps) != 1:
            raise ValueError("MLX requires identical AdamW steps for every parameter")
        return deepcopy(group), steps.pop()

    def step(self, arrays):
        mx = self.mx
        with mx.stream(self.device):
            batch = {key: mx.array(np.ascontiguousarray(value)) for key, value in arrays.items()}
            metrics, grads, norm = self.grad_fn(self.params, batch)
            mx.eval(metrics, grads, norm)
            values = {key: float(value) for key, value in metrics.items()}
            values["grad_norm"] = float(norm)
            if not all(math.isfinite(value) for value in values.values()):
                raise FloatingPointError("nonfinite MLX training loss or gradient norm")
            self.params = self.update_fn(self.params, grads)
            mx.eval(self.params, self.optimizer.state)
            mx.synchronize()
        return values

    def sync_model(self):
        """Copy final weights into the shared model for checkpoint/export/eval."""
        with self.mx.stream(self.device):
            state = {name: torch.from_numpy(np.array(value, copy=True)) for name, value in self.params.items()}
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("nonfinite MLX parameters")
        self.model.load_state_dict(state, strict=True)

    def state_dict(self):
        """Export ordinary AdamW state, loadable by both training backends."""
        with self.mx.stream(self.device):
            step = int(self.optimizer.state["step"])
            state = {}
            for name, key in zip(self.params, self.group["params"]):
                moments = self.optimizer.state[name]
                state[key] = {
                    "step": torch.tensor(float(step), dtype=torch.float32),
                    "exp_avg": torch.from_numpy(np.array(moments["m"], copy=True)),
                    "exp_avg_sq": torch.from_numpy(np.array(moments["v"], copy=True))}
        return {"state": state, "param_groups": [deepcopy(self.group)]}

    def close(self):
        # Release compiled closures and device storage before Core ML evaluation.
        self.grad_fn = self.update_fn = None
        self.params = self.optimizer = self.net = None
        gc.collect()
        self.mx.clear_cache()
