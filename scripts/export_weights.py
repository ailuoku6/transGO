#!/usr/bin/env python3
"""Export a lossless, inference-only checkpoint and its provenance."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory

import torch
import yaml

from transformer_go.checkpoint import load_checkpoint, model_version


def export_weights(source, output, *, board_size=9, evaluation=None):
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output must be a new directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-weights-", dir=output.parent) as temporary:
        staging = Path(temporary)
        snapshot = staging / "source.pt"
        # A running loop can atomically replace best.pt: snapshot one open file.
        with source.open("rb") as reader, snapshot.open("xb") as writer:
            before = os.fstat(reader.fileno())
            shutil.copyfileobj(reader, writer)
            after = os.fstat(reader.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("source checkpoint changed in place during snapshot")
        source_hash = model_version(snapshot)
        model, config, payload = load_checkpoint(snapshot, torch.device("cpu"), selfplay_only=True)
        if config.board_size != board_size:
            raise ValueError(f"expected {board_size}x{board_size} checkpoint, got {config.board_size}")
        if not all(torch.isfinite(value).all() for value in payload["model"].values()):
            raise ValueError("source checkpoint contains nonfinite model weights")
        # Keep the original config/software/step; do not generate new RNG state,
        # cast to FP16, quantize, or carry optimizer/training state into a release.
        release = {key: payload[key] for key in (
            "schema_version", "config", "step", "training_origin", "software", "model")}
        release["artifact_type"] = "inference_weights"
        weight_path = staging / "model.pt"
        torch.save(release, weight_path)
        restored, saved, _ = load_checkpoint(weight_path, torch.device("cpu"), selfplay_only=True)
        if saved.to_dict() != config.to_dict():
            raise RuntimeError("export changed configuration")
        for name, value in model.state_dict().items():
            actual = restored.state_dict()[name]
            if value.dtype != actual.dtype or not torch.equal(value, actual):
                raise RuntimeError(f"export changed model tensor: {name}")
        (staging / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
        manifest = {
            "schema_version": 1,
            "artifact_type": "inference_weights",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": "model.pt",
            "sha256": model_version(weight_path),
            "bytes": weight_path.stat().st_size,
            "source": {"filename": source.name, "sha256": source_hash,
                       "bytes": before.st_size, "step": payload["step"],
                       "training_origin": payload["training_origin"], "software": payload["software"]},
            "board_size": config.board_size,
            "komi": config.komi,
            "rules": config.rules,
            "parameters": sum(value.numel() for value in model.parameters()),
            "tensor_count": len(release["model"]),
            "dtypes": sorted({str(value.dtype) for value in release["model"].values()}),
            "optimizer_included": False,
            "rng_included": False,
            "validation": {"all_weights_finite": True, "all_tensors_exactly_equal": True,
                           "config_equal": True, "weights_only_load": True},
            "export_software": {"torch": str(torch.__version__), "python": platform.python_version()},
        }
        if evaluation:
            report = json.loads(Path(evaluation).read_text())
            if (not report["promoted"] or report["candidate_sha256"] != source_hash or
                    report["best_sha256"] != source_hash or
                    report["training"]["end_step"] != payload["step"]):
                raise ValueError("evaluation does not identify this promoted checkpoint")
            # Retain the match evidence without machine-specific absolute paths.
            evidence = {key: report[key] for key in (
                "iteration", "promoted", "candidate_sha256", "baseline_sha256",
                "promotion_policy", "required_candidate_win_prop", "min_moves", "score_utility")}
            evidence["evaluation"] = {key: value for key, value in report["evaluation"].items()
                                      if key != "sgf_dir"}
            (staging / "evaluation.json").write_text(json.dumps(evidence, indent=2) + "\n")
            manifest["evaluation"] = "evaluation.json"
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        snapshot.unlink()
        artifacts = sorted(staging.iterdir())
        (staging / "SHA256SUMS").write_text("".join(
            f"{model_version(path)}  {path.name}\n" for path in artifacts))
        output.mkdir(exist_ok=False)
        for artifact in staging.iterdir():
            artifact.rename(output / artifact.name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True, help="new release directory; existing paths are refused")
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--evaluation", help="matching promoted iteration JSON, checked against source SHA-256")
    args = parser.parse_args()
    print(json.dumps(export_weights(args.source, args.output, board_size=args.board_size,
                                    evaluation=args.evaluation), indent=2))


if __name__ == "__main__":
    main()
