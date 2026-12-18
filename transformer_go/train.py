import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from .data import load_replay_window, augment
from .checkpoint import save_checkpoint, require_selfplay_origin
from .training_metrics import TrainingLog
from .config import from_dict, training_configs_match


def _normalize_policy(target, legal):
    """Project a policy target onto legal moves and renormalize it."""
    target = target.float().clamp_min(0.0) * legal
    return target / target.sum(-1, keepdim=True).clamp_min(torch.finfo(target.dtype).eps)


def _smoothed_one_hot(labels, classes, smoothing):
    target = F.one_hot(labels.long(), classes).to(dtype=torch.float32)
    return target * (1.0 - smoothing) + smoothing / classes


def _ownership_targets(labels, label_smoothing, neutral_smoothing):
    target = _smoothed_one_hot(labels, 3, label_smoothing)
    uncertain = torch.zeros_like(target)
    uncertain[..., 0] = 0.5
    uncertain[..., 2] = 0.5
    neutral_target = (1.0 - neutral_smoothing) * target + neutral_smoothing * uncertain
    return torch.where((labels == 1).unsqueeze(-1), neutral_target, target)


def _student_t_nll(residual, logvar, degrees_of_freedom):
    """A scale-aware heavy-tailed NLL for terminal score noise/outliers."""
    logvar = logvar.clamp(-8.0, 8.0)
    variance = torch.exp(logvar)
    normalization = (math.lgamma(degrees_of_freedom / 2.0) -
                     math.lgamma((degrees_of_freedom + 1.0) / 2.0) +
                     0.5 * math.log(degrees_of_freedom * math.pi))
    return (normalization + 0.5 * logvar +
            0.5 * (degrees_of_freedom + 1.0) * torch.log1p(
                residual.square() / (degrees_of_freedom * variance)))


def losses(outputs, batch, config):
    legal = batch["legal"].bool()
    target_policy = _normalize_policy(batch["policy"], legal)
    # 0 * -inf is NaN: explicitly zero masked log-probabilities before multiplication.
    logp = outputs["policy_logits"].log_softmax(-1).masked_fill(~legal, 0.0)
    policy_target_loss = -(target_policy * logp).sum(-1)
    # A fourth-root target is KataGo's low-visit policy auxiliary objective.
    floor = 0.0 if config.preserve_policy_zeros else 1.0e-7
    soft_target = _normalize_policy(target_policy.clamp_min(floor).pow(config.policy_soft_exponent), legal)
    policy_soft_loss = -(soft_target * logp).sum(-1)
    policy = ((policy_target_loss + config.policy_soft_weight * policy_soft_loss) /
              (1.0 + config.policy_soft_weight))
    if "policy_weight" in batch:
        weights = batch["policy_weight"].float()
        policy = (policy * weights).sum() / weights.sum().clamp_min(1)
    else:
        policy = policy.mean()

    value_target = _smoothed_one_hot(batch["value"], 3, config.value_label_smoothing)
    if config.future_weight and "future_wdl" in batch:
        soft = batch["future_wdl"] * (1-config.value_label_smoothing) + config.value_label_smoothing/3
        value_target = value_target.lerp(soft, config.future_weight)
    value_rows = -(value_target * F.log_softmax(outputs["value_logits"], dim=-1)).sum(-1)
    outcome = batch.get("outcome_weight")
    value = (value_rows.mean() if outcome is None else
             (value_rows * outcome).sum() / outcome.sum().clamp_min(1))
    mask = batch["aux_mask"]
    denominator = mask.sum().clamp_min(1)
    residual = outputs["score_mean"] - batch["score"]
    logvar = outputs["score_logvar"].clamp(-8.0, 8.0)
    gaussian = 0.5 * (residual.square() * torch.exp(-logvar) + logvar + math.log(2.0 * math.pi))
    robust = _student_t_nll(residual, logvar, config.score_student_t_df)
    score_samplewise = ((1.0 - config.score_robust_weight) * gaussian +
                        config.score_robust_weight * robust)
    score_mask = mask if outcome is None else mask * outcome
    score = (score_samplewise * score_mask).sum() / score_mask.sum().clamp_min(1)
    if config.consistency_weight:
        own = outputs["ownership_logits"].softmax(-1)
        implied = (own[...,2]-own[...,0]).mean((1,2)) + batch["features"][:,19,0,0]
        penalty = (outputs["score_mean"]-implied).square()
        score = score + config.consistency_weight * (penalty*score_mask).sum()/score_mask.sum().clamp_min(1)

    ownership_target = _ownership_targets(
        batch["ownership"].long(),
        config.ownership_label_smoothing,
        config.ownership_neutral_smoothing,
    )
    ownership_logp = F.log_softmax(outputs["ownership_logits"], dim=-1)
    ownership_per_point = -(ownership_target * ownership_logp).sum(-1)
    ownership_per_sample = ownership_per_point.mean((1, 2))
    ownership = (ownership_per_sample * mask).sum() / denominator
    moves = (F.smooth_l1_loss(outputs["moves_left"], batch["moves_left"], reduction="none")*mask).sum()/denominator
    total = policy+value+config.score_weight*score+config.ownership_weight*ownership+config.moves_weight*moves
    return {"total": total, "policy": policy, "value": value, "score": score, "ownership": ownership, "moves": moves}


def validate_training_backend(config):
    if config.train.backend == "mlx":
        from .mlx_train import validate_mlx
        validate_mlx(config)
    elif config.train.backend != "torch":
        raise ValueError("training backend must be torch or mlx")


def training_model_device(config, device=None):
    # MLX owns Metal storage; keep the checkpoint/export model on CPU.
    if config.train.backend == "mlx":
        return torch.device("cpu")
    if device is None:
        from .runtime import select_device
        return select_device(config.device)
    return device


def train(config, model, device, directory, output, steps=100, resume=None, report=print,
          *, metrics_dir=None, iteration=None):
    if steps < 1 or config.train.batch_size < 1 or config.train.replay_positions < 1:
        raise ValueError("invalid training budget")
    if resume is not None:
        require_selfplay_origin(resume)
        if not training_configs_match(from_dict(resume["config"]), config):
            raise ValueError("resume checkpoint configuration differs from requested config")
    validate_training_backend(config)
    load_started = time.perf_counter()
    replay = load_replay_window(directory, config.board_size, config.train.replay_positions,
                                distinct_games=config.train.distinct_games,
                                stratified_replay=config.train.stratified_replay)
    replay.configure_training(config)
    replay_load_seconds = time.perf_counter() - load_started
    rng = np.random.default_rng(config.seed)
    learner = None
    start = 0
    if resume is not None:
        start = resume["step"]
        if resume.get("numpy_rng"):
            rng.bit_generator.state = json.loads(resume["numpy_rng"])
        torch.set_rng_state(resume["torch_rng"])
    model.train()
    batches = None
    if config.train.backend == "mlx":
        from .mlx_train import MLXLearner
        learner = MLXLearner(model, config, resume.get("optimizer") if resume else None)
        optimizer = learner
    elif device.type == "cuda":
        from .cuda_runtime import CUDALearner, CUDABatches
        if resume is not None and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], device)
        learner = CUDALearner(model, config, resume.get("optimizer") if resume else None,
                              resume.get("training_state") if resume else None)
        optimizer = learner
        batches = CUDABatches(replay, rng, config.train.batch_size, steps, device, config.cuda.prefetch)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay)
        if resume is not None and resume.get("optimizer") is not None:
            optimizer.load_state_dict(resume["optimizer"])
    metrics = {}
    if metrics_dir is None:
        metrics_dir = Path(output).parent / "training" / Path(output).stem
    log = TrainingLog(metrics_dir, output, start, steps, iteration)
    try:
        for step in range(start+1, start+steps+1):
            step_started = time.perf_counter()
            batch = (next(batches) if batches is not None else
                     augment(replay.sample(rng, config.train.batch_size), rng, copy=False))
            if learner is not None:
                metrics = learner.step(batch)
            else:
                batch = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                outputs = model(batch["features"].float(), batch["legal"])
                loss = losses(outputs, batch, config.train)
                if not torch.isfinite(loss["total"]):
                    raise FloatingPointError("nonfinite training loss")
                loss["total"].backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                values = torch.stack([v.detach() for v in loss.values()] + [grad.detach()]).cpu().tolist()
                metrics = dict(zip((*loss, "grad_norm"), values))
            metrics.update(step=step, positions=len(replay),
                           device=learner.device_label if learner else str(device),
                           training_backend=config.train.backend,
                           step_seconds=time.perf_counter() - step_started,
                           replay_load_seconds=replay_load_seconds, replay_bytes=replay.nbytes)
            if learner is not None and hasattr(learner, "execution"):
                metrics["cuda_execution"] = learner.execution
            log.record(metrics)
            if step == start+1 or step % 10 == 0 or step == start+steps:
                report(metrics)
        if learner is not None:
            learner.sync_model()
        # Join the producer before serializing sampling RNG state.
        if batches is not None:
            batches.close()
        training_state = learner.training_state() if hasattr(learner, "training_state") else None
        save_checkpoint(output, model, config, start+steps, optimizer, rng, training_state=training_state)
        metrics["sampling"] = {
            "games": int((replay.draw_counts>0).sum()),
            "max_draws": int(replay.draw_counts.max()),
            "median_draws": float(np.median(replay.draw_counts)),
            "outcomes": sum(replay.outcome_counts.values()) if replay.outcome_cap else steps*config.train.batch_size,
        }
        if replay.outcome_cap:
            families = {}
            for index, chunk in enumerate(replay.chunks):
                if not replay.draw_counts[index]:
                    continue
                family = chunk.family or index
                row = families.setdefault(family, {
                    "draws": 0,
                    "outcomes_per_phase": [replay.outcome_counts.get((family, phase), 0) for phase in range(3)],
                })
                row["draws"] += int(replay.draw_counts[index])
            path = log.directory / "outcomes.json"
            path.write_text(json.dumps(families, indent=2))
            metrics["sampling"]["family_counts_path"] = str(path)
        metrics["summary"] = log.finish(metrics, {
            "future_weight": config.train.future_weight,
            "outcome_per_phase": config.train.outcome_per_phase,
            "consistency_weight": config.train.consistency_weight,
            "policy": 1.0, "value": 1.0, "score": config.train.score_weight,
            "ownership": config.train.ownership_weight, "moves": config.train.moves_weight,
            "policy_soft_weight": config.train.policy_soft_weight,
            "policy_soft_exponent": config.train.policy_soft_exponent,
            "value_label_smoothing": config.train.value_label_smoothing,
            "ownership_label_smoothing": config.train.ownership_label_smoothing,
            "ownership_neutral_smoothing": config.train.ownership_neutral_smoothing,
            "score_robust_weight": config.train.score_robust_weight,
            "score_student_t_df": config.train.score_student_t_df})
        report(metrics["summary"])
    finally:
        log.close()
        if batches is not None:
            batches.close()
        if learner is not None:
            learner.close()
    return metrics
