"""Differentiable FP32 MLX equivalent of PolicyValueNet and its training losses.

All parameters remain trainable, including position.weight and stem.weight.
The frozen inference probe intentionally cannot be used as a training model.
"""
import math

import numpy as np
import torch


class MLXTrainingNetwork:
    def __init__(self, model, size):
        import mlx.core as mx
        self.mx, self.size, self.config = mx, size, model.config
        with torch.no_grad():
            coords, mask = model._geometry(torch.zeros(1, 21, size, size))
        self.coords = mx.array(coords.cpu().numpy())
        self.bias = mx.array(np.where(mask.cpu().numpy(), -np.inf, 0).astype(np.float32))
        mx.eval(self.coords, self.bias)

    def parameters(self, model):
        return {name: self.mx.array(value.detach().cpu().numpy()) for name, value in model.named_parameters()}

    def __call__(self, p, features, legal):
        mx, cfg = self.mx, self.config
        b, d, h, t = features.shape[0], cfg.width, cfg.heads, self.size ** 2 + 1
        def linear(x, name): return x @ p[name + '.weight'].T + p[name + '.bias']
        def norm(x, name): return mx.fast.layer_norm(x, p[name + '.weight'], p[name + '.bias'], eps=1e-5)
        def silu(x): return x * mx.sigmoid(x)
        x = mx.conv2d(features.transpose(0, 2, 3, 1), p['stem.weight'].transpose(0, 2, 3, 1), padding=1)
        x = (x + p['stem.bias']).reshape(b, t - 1, d) + self.coords @ p['position.weight'].T
        x = mx.concatenate((x, mx.broadcast_to(p['pass_token'], (b, 1, d))), axis=1)
        for i in range(cfg.layers):
            name = f'blocks.{i}'
            y = norm(x, name + '.norm1')
            qkv = y @ p[name + '.attention.in_proj_weight'].T + p[name + '.attention.in_proj_bias']
            q, k, v = [part.reshape(b, t, h, d // h).transpose(0, 2, 1, 3)
                       for part in mx.split(qkv, 3, axis=-1)]
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // h) ** -.5,
                mask=None if (i + 1) % cfg.global_every == 0 else self.bias)
            x = x + linear(y.transpose(0, 2, 1, 3).reshape(b, t, d), name + '.attention.out_proj')
            a, c = mx.split(linear(norm(x, name + '.norm2'), name + '.up'), 2, axis=-1)
            x = x + linear(silu(a) * c, name + '.down')
        x = norm(x, 'norm')
        pooled = x.mean(axis=1)
        score = linear(pooled, 'score')
        moves = linear(pooled, 'moves').squeeze(-1)
        return {'policy_logits': mx.where(legal, linear(x, 'policy').squeeze(-1), -mx.inf),
                'value_logits': linear(silu(linear(pooled, 'value.0')), 'value.2'),
                'score_mean': score[:, 0], 'score_logvar': mx.clip(score[:, 1], -8, 8),
                'ownership_logits': linear(x[:, :-1], 'ownership').reshape(b, self.size, self.size, 3),
                'moves_left': mx.logaddexp(moves, mx.zeros_like(moves))}


def mlx_losses(outputs, batch, config):
    import mlx.core as mx
    def normalize(target):
        target = mx.maximum(target.astype(mx.float32), 0) * batch['legal']
        return target / mx.maximum(target.sum(axis=-1, keepdims=True), np.finfo(np.float32).eps)
    def logsoftmax(x): return x - mx.logsumexp(x, axis=-1, keepdims=True)
    def smoothed(labels, smoothing):
        target = (labels[..., None] == mx.arange(3)).astype(mx.float32)
        return target * (1 - smoothing) + smoothing / 3
    target = normalize(batch['policy'])
    logp = mx.where(batch['legal'], logsoftmax(outputs['policy_logits']), 0)
    main = -(target * logp).sum(axis=-1)
    soft = normalize(mx.maximum(target, 0. if config.preserve_policy_zeros else 1e-7) ** config.policy_soft_exponent)
    policy = ((main - config.policy_soft_weight * (soft * logp).sum(axis=-1)) /
              (1 + config.policy_soft_weight))
    if "policy_weight" in batch:
        weights = batch["policy_weight"]
        policy = (policy * weights).sum() / mx.maximum(weights.sum(), 1)
    else:
        policy = policy.mean()
    value = -(smoothed(batch['value'], config.value_label_smoothing) * logsoftmax(outputs['value_logits'])).sum(axis=-1).mean()
    mask = batch['aux_mask']
    denominator = mx.maximum(mask.sum(), 1)
    residual = outputs['score_mean'] - batch['score']
    logvar = mx.clip(outputs['score_logvar'], -8, 8)
    gaussian = .5 * (residual.square() * mx.exp(-logvar) + logvar + math.log(2 * math.pi))
    nu = config.score_student_t_df
    constant = math.lgamma(nu / 2) - math.lgamma((nu + 1) / 2) + .5 * math.log(nu * math.pi)
    robust = constant + .5 * logvar + .5 * (nu + 1) * mx.log1p(residual.square() / (nu * mx.exp(logvar)))
    score = (((1 - config.score_robust_weight) * gaussian + config.score_robust_weight * robust) * mask).sum() / denominator
    ownership = smoothed(batch['ownership'], config.ownership_label_smoothing)
    neutral = (1 - config.ownership_neutral_smoothing) * ownership + config.ownership_neutral_smoothing * mx.array([.5, 0, .5])
    ownership = mx.where((batch['ownership'] == 1)[..., None], neutral, ownership)
    ownership = -(ownership * logsoftmax(outputs['ownership_logits'])).sum(axis=-1).mean(axis=(1, 2))
    ownership = (ownership * mask).sum() / denominator
    difference = mx.abs(outputs['moves_left'] - batch['moves_left'])
    moves = (mx.where(difference < 1, .5 * difference.square(), difference - .5) * mask).sum() / denominator
    total = policy + value + config.score_weight * score + config.ownership_weight * ownership + config.moves_weight * moves
    return {'total': total, 'policy': policy, 'value': value, 'score': score, 'ownership': ownership, 'moves': moves}


def make_optimizer(config):
    import mlx.optimizers as optim
    return optim.AdamW(learning_rate=config.lr, weight_decay=config.weight_decay,
                       betas=[.9, .999], eps=1e-8, bias_correction=True)
