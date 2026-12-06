"""Compare Core ML attention graphs on the same immutable weights and inputs.

Run on Apple Silicon outside hardware-restricted sandboxes. Alternating the
two graphs limits order bias; concurrent training still affects timings.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

from transformer_go._native import Board
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.search import Evaluator, search
from transformer_go.sgf import parse


def device_operations(backend, size):
    """Static per-operator mapping, not measured runtime utilization."""
    try:
        ct = backend.ct
        model = backend._load_model(size)
        plan = ct.models.compute_plan.MLComputePlan.load_from_path(
            model.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
        counts = defaultdict(Counter)

        def visit(block):
            for op in block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                device = type(usage.preferred_compute_device).__name__ if usage else "unknown"
                counts[op.operator_name][device] += 1
                for nested in op.blocks:
                    visit(nested)

        for function in plan.model_structure.program.functions.values():
            visit(function.block)
        return {key: dict(value) for key, value in counts.items()}
    except Exception as error:
        return {"error": str(error)}


def softmax(array):
    values = np.exp(array - array.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model, config, payload = load_checkpoint(args.checkpoint, torch.device("cpu"))
    size = config.board_size
    board = Board(size, config.komi, config.rules)
    boards = [board]
    if args.sgf:
        for node in parse(Path(args.sgf).read_text())[1:]:
            point = node["B" if "B" in node else "W"][0]
            action = size * size if not point else (ord(point[1]) - 97) * size + ord(point[0]) - 97
            board = board.play(action)
            if board.move_number in (100, 200, 300) and not board.terminal():
                boards.append(board)
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              "checkpoint": str(Path(args.checkpoint).resolve()),
              "checkpoint_sha256": model_version(args.checkpoint), "step": payload["step"],
              "model": config.to_dict(), "macos": platform.mac_ver()[0],
              "torch": str(torch.__version__), "repetitions": args.repetitions,
              "compute_units": "CPU_AND_NE", "records": [],
              "limitation": "Concurrent user training may contend for ANE; no training is stopped."}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    for batch_size in args.batches:
        samples = np.stack([board.features() for board in boards])
        indices = np.arange(batch_size) % len(boards)
        features = samples[indices]
        with torch.inference_mode():
            reference = {key: value.numpy()[indices] for key, value in model(torch.from_numpy(samples)).items()}
        backends = {}
        records = {}
        baseline = None
        for attention in args.attention:
            record = {"attention": attention, "batch_size": batch_size}
            report["records"].append(record)
            try:
                start = time.perf_counter()
                backend = CoreMLBackend(model, batch_size, args.cache_dir, attention=attention)
                backends[attention] = backend
                backend._load_model(size)
                outputs = backend.predict(features)
                if attention == "explicit":
                    baseline = outputs
                record["startup_seconds"] = time.perf_counter() - start
                record["max_abs_errors"] = {key: float(np.max(np.abs(outputs[key] - reference[key])))
                                            for key in OUTPUT_NAMES}
                record["max_probability_errors"] = {
                    key: float(np.max(np.abs(softmax(outputs[key]) - softmax(reference[key]))))
                    for key in ("policy_logits", "value_logits", "ownership_logits")}
                if baseline is not None:
                    record["vs_explicit_max_abs_errors"] = {
                        key: float(np.max(np.abs(outputs[key] - baseline[key]))) for key in OUTPUT_NAMES}
                    record["vs_explicit_probability_errors"] = {
                        key: float(np.max(np.abs(softmax(outputs[key]) - softmax(baseline[key]))))
                        for key in ("policy_logits", "value_logits", "ownership_logits")}
                    record["parity_passed"] = (
                        max(record["vs_explicit_probability_errors"].values()) <= 0.005
                        and record["vs_explicit_max_abs_errors"]["score_mean"] <= 0.003
                        and record["vs_explicit_max_abs_errors"]["moves_left"] <= 0.003)
                record["static_operator_devices"] = device_operations(backend, size)
                for _ in range(2):
                    backend.predict(features)
                record["predict_seconds"] = []
                records[attention] = record
                print(json.dumps({"ready": attention, **record}), flush=True)
            except Exception as error:
                backends.pop(attention, None)
                record["error"] = str(error)
                print(json.dumps(record), flush=True)
            publish()
        for repeat in range(args.repetitions):
            order = list(backends) if repeat % 2 == 0 else list(reversed(backends))
            for attention in order:
                start = time.perf_counter()
                backends[attention].predict(features)
                records[attention]["predict_seconds"].append(time.perf_counter() - start)
        for attention, backend in backends.items():
            record = records[attention]
            record["median_predict_seconds"] = statistics.median(record["predict_seconds"])
            record["positions_per_second"] = batch_size / record["median_predict_seconds"]
            evaluator = Evaluator(model, torch.device("cpu"))
            evaluator.backend, evaluator.coreml = "coreml", backend
            start = time.perf_counter()
            evaluator.evaluate_arrays(features, np.ones((batch_size, size * size + 1), dtype=bool))
            record["evaluator_seconds"] = time.perf_counter() - start
            if args.search:
                # Same 400-visit protocol, independent trees and deterministic seeds.
                record["search_seconds"] = []
                for _ in range(3):
                    start = time.perf_counter()
                    result = search(boards[0], evaluator, config.search, seed=42,
                                    min_moves=150, score_utility=0.05)
                    record["search_seconds"].append(time.perf_counter() - start)
                record["search_simulations"] = result["simulations"]
            print(json.dumps({"completed": attention, **record}), flush=True)
        publish()
    report["validation_passed"] = all(row.get("parity_passed", False) and "error" not in row
                                      for row in report["records"])
    publish()
    return report["validation_passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sgf")
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--attention", nargs="+", choices=("explicit", "sdpa_global", "chunked"),
                        default=["explicit", "sdpa_global"])
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--cache-dir", default="runs/coreml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not args.attention or args.attention[0] != "explicit":
        parser.error("--attention must start with explicit to establish the numerical baseline")
    if args.repetitions < 3 or any(batch < 1 for batch in args.batches):
        parser.error("use at least 3 repetitions and positive batch sizes")
    if not run(args):
        raise SystemExit("Core ML comparison failed numerical validation; inspect the JSON report")


if __name__ == "__main__":
    main()
