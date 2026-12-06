#!/usr/bin/env python3
"""Initialize a new self-play run from compatible checkpoint model weights."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
import yaml

from transformer_go.checkpoint import load_checkpoint, model_version, save_checkpoint
from transformer_go.config import load_config
from transformer_go.runtime import seed_all


def initialize_transfer(source, config_path, output):
    source = Path(source).expanduser().resolve()
    config_path = Path(config_path).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output must be a new directory: {output}")
    config = load_config(config_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".initialize-transfer-", dir=output.parent) as temporary:
        staging = Path(temporary)
        snapshot = staging / "source.pt"
        # Read one open file, even if a running 9x9 loop atomically replaces best.pt.
        with source.open("rb") as reader, snapshot.open("xb") as writer:
            source_stat = os.fstat(reader.fileno())
            shutil.copyfileobj(reader, writer)
            after_stat = os.fstat(reader.fileno())
        if (source_stat.st_size, source_stat.st_mtime_ns) != (after_stat.st_size, after_stat.st_mtime_ns):
            raise RuntimeError("source checkpoint changed in place during snapshot")
        source_sha256 = model_version(snapshot)
        model, previous, payload = load_checkpoint(snapshot, torch.device("cpu"), selfplay_only=True)
        if previous.model != config.model:
            raise ValueError("source and target model configurations must match")
        seed_all(config.seed)
        save_checkpoint(staging / "initial.pt", model, config, step=0)
        restored, saved, initial = load_checkpoint(staging / "initial.pt", torch.device("cpu"), selfplay_only=True)
        if saved.to_dict() != config.to_dict() or initial["step"] != 0 or initial["optimizer"] is not None:
            raise RuntimeError("initial checkpoint configuration/reset verification failed")
        if not all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items()):
            raise RuntimeError("model weights changed during initialization")
        for name in ("best.pt", "learner.pt"):
            shutil.copyfile(staging / "initial.pt", staging / name)
        (staging / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
        manifest = {
            "schema_version": 1,
            "initialization": "checkpoint_weight_transfer",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_checkpoint": str(source),
            "source_sha256": source_sha256,
            "source_step": payload["step"],
            "source_board_size": previous.board_size,
            "source_training_origin": payload["training_origin"],
            "target_config_path": str(config_path),
            "target_config": config.to_dict(),
            "target_step": 0,
            "optimizer_reset": True,
            "replay_copied": False,
            "initial_checkpoint": "initial.pt",
            "initial_sha256": model_version(staging / "initial.pt"),
        }
        (staging / "initialization.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        snapshot.unlink()
        # Exclusive creation prevents resetting an existing run, including an empty one.
        output.mkdir(exist_ok=False)
        for artifact in staging.iterdir():
            artifact.rename(output / artifact.name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="new directory; existing paths are refused")
    args = parser.parse_args()
    print(json.dumps(initialize_transfer(args.source, args.config, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
