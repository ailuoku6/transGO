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


def migrate(path, target, expected, config, step=None):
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
    saved.search.staged_value = config.search.staged_value
    saved.search.fast_probability = config.search.fast_probability
    saved.search.fast_visits = config.search.fast_visits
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
