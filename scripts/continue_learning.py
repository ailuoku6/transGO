"""Fork a completed self-play iteration without touching the source run."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.config import load_config, training_configs_match
from transformer_go.pipeline import selfplay_iteration_seed


def extend_network(payload, saved, config):
    """Zero-init added inputs and pooling projections, preserving AdamW moments by name."""
    from transformer_go.model import PolicyValueNet
    old, new = saved.model, config.model
    if old.channels != new.channels and (old.channels,new.channels) != (21,31):
        raise ValueError("only 21 to 31 channel expansion supported")
    if old.pooling != new.pooling and old.pooling != "mean":
        raise ValueError("cannot drop a trained pooling projection")
    old_net = PolicyValueNet(old)
    old.move_hints = new.move_hints
    old.channels, old.pooling, old.sparse_local = new.channels, new.pooling, new.sparse_local
    if old != new:
        raise ValueError("incompatible backbone")
    new_net = PolicyValueNet(new)
    weights = payload["model"]
    optimizer = payload.get("optimizer")
    states = {}
    if optimizer:
        if len(optimizer["param_groups"]) != 1:
            raise ValueError("expected single AdamW group")
        group = optimizer["param_groups"][0]
        keys = group["params"]
        names = list(dict(old_net.named_parameters()))
        if len(keys) != len(names) or group.get("param_names",names) != names:
            raise ValueError("unknown optimizer ordering")
        states = {name:optimizer["state"][k] for name,k in zip(names,keys) if k in optimizer["state"]}
    def expanded(value, shape):
        if value.shape == shape:
            return value
        result = value.new_zeros(shape)
        result[:,:value.shape[1]] = value
        return result
    updated = {}
    for i,(name,param) in enumerate(new_net.named_parameters()):
        weights[name] = expanded(weights[name],param.shape) if name in weights else torch.zeros_like(param)
        if states:
            if name in states:
                state = states[name]
                for field in ("exp_avg","exp_avg_sq"):
                    state[field] = expanded(state[field],param.shape)
            else:
                state = {"step":next(iter(states.values()))["step"].clone(),
                         "exp_avg":torch.zeros_like(param),"exp_avg_sq":torch.zeros_like(param)}
            updated[i] = state
    if optimizer:
        optimizer["state"] = updated
        group["params"] = list(range(len(weights)))
        if "param_names" in group:
            group["param_names"] = list(dict(new_net.named_parameters()))


def migrate(path, target, expected, config, step=None):
    path, target = Path(path), Path(target)
    if model_version(path) != expected:
        raise ValueError(f"checkpoint digest mismatch for {path}")
    _, saved, payload = load_checkpoint(path, "cpu", selfplay_only=True)
    if model_version(path) != expected:
        raise ValueError(f"checkpoint changed while loading {path}")
    if step is not None and (payload["step"] != step or payload.get("optimizer") is None):
        raise ValueError("missing optimizer or incorrect learner step")
    saved.train.replay_positions = config.train.replay_positions
    saved.train.stratified_replay = config.train.stratified_replay
    if config.train.batch_size < 1:
        raise ValueError("invalid training batch size")
    saved.train.batch_size = config.train.batch_size
    saved.train.distinct_games = config.train.distinct_games
    saved.train.preserve_policy_zeros = config.train.preserve_policy_zeros
    for field in ("score_weight", "outcome_per_phase", "future_weight", "future_steps",
                  "validation_positions", "consistency_weight"):
        setattr(saved.train, field, getattr(config.train, field))
    for field in ("staged_value","value_temperatures","fast_probability","fast_visits","winning_pass",
                  "opening_halving", "random_opening_probability",
                  "tail_passes","tail_margin","tail_fast_probability","fork_probability","fpu_reduction","score_scale","relative_score"):
        setattr(saved.search, field, getattr(config.search, field))
    if saved.model != config.model:
        extend_network(payload, saved, config)
    if saved.train.backend != config.train.backend or not training_configs_match(saved, config):
        raise ValueError("incompatible training configuration")
    payload["config"] = config.to_dict()
    torch.save(payload, target)
    _, restored, check = load_checkpoint(target, "cpu", selfplay_only=True)
    if restored != config or check["step"] != payload["step"]:
        raise ValueError("failed to verify migrated checkpoint")
    return dict(source=path.name, source_sha256=expected, sha256=model_version(target),
                step=payload["step"])


def fork_run(source, output, config, iteration):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source in output.parents:
        raise ValueError("choose a new directory outside the source run")
    marker = source / f"iteration-{iteration:04d}.json"
    record = json.loads(marker.read_text())
    if record["iteration"] != iteration or record["training"]["status"] != "completed":
        raise ValueError("expected a completed iteration")
    candidate = source / f"candidate-{iteration:04d}.pt"
    best = source / "best.pt"
    if model_version(best) != record["best_sha256"]:
        best = next((p for p in sorted(source.glob("candidate-*.pt"), reverse=True)
                     if model_version(p) == record["best_sha256"]), None)
        if best is None:
            raise ValueError("historical best checkpoint unavailable")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".learning-") as directory:
        root = Path(directory)
        learner_info = migrate(candidate, root / "learner.pt", record["candidate_sha256"],
                               config, record["training"]["end_step"])
        best_info = migrate(best, root / "best.pt", record["best_sha256"], config)
        replay = root / "replay"
        replay.mkdir()
        cutoff = selfplay_iteration_seed(config.seed, iteration + 1)
        copied = 0
        for path in (source / "replay").glob("*.npz"):
            with np.load(path, allow_pickle=False) as shard:
                meta = json.loads(str(shard["metadata"]))
            if meta["seed"] >= cutoff:
                continue
            if meta["source"] != "selfplay" or meta["board_size"] != config.board_size:
                raise ValueError(f"incompatible replay shard {path}")
            shutil.copy2(path, replay)
            if path.with_suffix(".sgf").exists():
                shutil.copy2(path.with_suffix(".sgf"), replay)
            copied += 1
        if not copied:
            raise ValueError("no historical replay")
        # Keep the original record as a boundary marker, including its original hashes.
        shutil.copy2(marker, root)
        manifest = dict(source=str(source), iteration=iteration, learner=learner_info,
                        best=best_info, replay_games=copied, config=config.to_dict())
        (root / "config.yaml").write_text(json.dumps(config.to_dict(),indent=2))
        (root / "continuation.json").write_text(json.dumps(manifest, indent=2))
        root.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iteration", required=True, type=int)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(fork_run(args.source, args.output, load_config(args.config), args.iteration)))
