"""Isolated CUDA batch/precision/compiler tuning, with optional real MCTS prefixes.

Never writes model weights or replay. Each trial has a fresh process so a failed
compile/OOM cannot contaminate later trials. Reports include numerical gates,
startup cost, end-to-end transfer time, peak VRAM and all failures.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

from transformer_go.config import from_dict, load_config


def choose_trial(rows, fraction=0.95):
    valid = [row for row in rows if row.get("status") == "ok" and row.get("validation", {}).get("passed")]
    if not valid:
        return None
    peak = max(row["positions_per_second"] for row in valid)
    # Prefer a smaller, lower-latency batch near the throughput plateau.
    return min((row for row in valid if row["positions_per_second"] >= peak * fraction),
               key=lambda row: (row["batch"], row["median_seconds"]))


def synthetic_batch(config, count):
    from transformer_go._native import Board
    size = config.board_size
    board = Board(size, config.komi, config.rules)
    return {"features": np.repeat(board.features()[None], count, 0),
            "legal": np.repeat(np.asarray(board.legal_mask(), bool)[None], count, 0),
            "policy": np.full((count, size*size+1), 1/(size*size+1), np.float32),
            "value": np.arange(count, dtype=np.int64) % 3,
            "score": np.zeros(count, np.float32),
            "ownership": np.ones((count, size, size), np.int64),
            "moves_left": np.ones(count, np.float32), "aux_mask": np.ones(count, np.float32)}


def validate_network(model, config, arrays, precision):
    from transformer_go.cuda_runtime import autocast_context, precision_dtype
    model.eval()
    features = torch.from_numpy(arrays["features"][:16]).to(config.device)
    legal = torch.from_numpy(arrays["legal"][:16]).to(config.device)
    with torch.inference_mode():
        # Independent FP32 MHA reference, with TF32 off, preserving local masks.
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for block in model.blocks:
            block.use_sdpa = False
        reference = model(features, legal)
        for block in model.blocks:
            block.use_sdpa = config.cuda.sdpa
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        with autocast_context(precision_dtype(precision, torch.device(config.device))):
            candidate = model(features, legal)
        errors = {}
        for name in ("policy_logits", "value_logits", "ownership_logits"):
            a, b = candidate[name].float().softmax(-1), reference[name].float().softmax(-1)
            errors[name] = float((a-b).abs().max())
        for name in ("score_mean", "score_logvar", "moves_left"):
            errors[name] = float((candidate[name].float()-reference[name]).abs().max())
    passed = (all(np.isfinite(list(errors.values()))) and
              max(errors[name] for name in ("policy_logits", "value_logits", "ownership_logits")) <= .005
              and errors["score_mean"] <= .003 and errors["score_logvar"] <= .02
              and errors["moves_left"] <= .003)
    return {"passed": bool(passed), "max_abs_errors": errors,
            "scope": "bounded forward check; not long-run strength or gradient equivalence"}


def validate_gradients(learner, arrays):
    """Validate the compiled production loss/backward before timing updates."""
    from transformer_go.train import losses
    batch = {key: torch.from_numpy(value[:16]).to(learner.device) for key, value in arrays.items()}
    reference = deepcopy(learner.model).train()
    for block in reference.blocks:
        block.use_sdpa = False
    tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    reference_loss = losses(reference(batch["features"], batch["legal"]), batch, learner.config.train)
    reference_loss["total"].backward()
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32, cudnn_tf32
    learner.optimizer.zero_grad(set_to_none=True)
    actual = learner.forward_loss(batch)
    actual["total"].backward()
    expected = torch.cat([p.grad.flatten() for p in reference.parameters()]).float()
    candidate = torch.cat([p.grad.flatten() for p in learner.model.parameters()]).float()
    relative = float(torch.linalg.vector_norm(candidate-expected) / torch.linalg.vector_norm(expected).clamp_min(1e-8))
    cosine = float(torch.nn.functional.cosine_similarity(candidate, expected, dim=0))
    errors = {name: abs(float(actual[name])-float(reference_loss[name])) for name in actual}
    result = {"relative_l2_error": relative, "cosine": cosine, "loss_abs_errors": errors,
              "passed": bool(np.isfinite(relative) and np.isfinite(cosine) and relative <= .05 and cosine >= .99
                             and all(np.isfinite(list(errors.values()))))}
    learner.optimizer.zero_grad(set_to_none=True)
    del reference, actual, reference_loss, expected, candidate
    return result


_PREFIX = None


def init_prefix(channels, raw, phase, moves, ready=None):
    from transformer_go.inference import worker_evaluators
    global _PREFIX
    torch.set_num_threads(1)
    keys = ("selfplay",) if phase == "selfplay" else ("candidate", "baseline")
    _PREFIX = (worker_evaluators(channels, keys), from_dict(raw), phase, moves)
    if ready is not None:
        ready.wait(timeout=180)


def prefix_job(index):
    from transformer_go._native import Board
    from transformer_go.search import SearchSession, search, choose_action
    from transformer_go.exploration import selfplay_temperature
    from transformer_go.evaluate import gatekeeper_temperature
    evaluators, config, phase, moves = _PREFIX
    board = Board(config.board_size, config.komi, config.rules)
    sessions = [SearchSession() for _ in evaluators]
    rng = np.random.default_rng(config.seed + index * 1000)
    played = 0
    for move in range(moves):
        key = 0 if phase == "selfplay" else (move + index) % 2
        result = search(board, evaluators[key], config.search, seed=int(rng.integers(2**31)),
                        noise=phase == "selfplay", session=sessions[key], score_utility=.05,
                        shaped_noise=phase == "selfplay", policy_correction=phase == "selfplay")
        temperature = (selfplay_temperature(move, board.size, "katago", config.search.temperature_moves)
                       if phase == "selfplay" else gatekeeper_temperature(move, board.size))
        policy = result["selection_policy"] if phase == "selfplay" else result["visits"]
        action = choose_action(policy, temperature, rng)
        board = board.play(action)
        for session in sessions:
            session.advance(action)
        played += 1
        if board.terminal():
            break
    return played


def worker_trial(spec):
    if spec.get("cpu_affinity") is not None:
        os.sched_setaffinity(0, set(spec["cpu_affinity"]))
    from transformer_go.checkpoint import load_checkpoint
    from transformer_go.cuda_runtime import CUDALearner, CUDABatches, CUDAInference, configure_cuda
    from transformer_go.model import PolicyValueNet
    from transformer_go.data import ReplayWindow, load_replay_window
    from transformer_go.runtime import seed_all
    config = from_dict(spec["config"])
    config.train.backend = "torch"
    count, precision, mode = spec["batch"], spec["precision"], spec["compile_mode"]
    config.cuda.train_precision = config.cuda.inference_precision = precision
    config.cuda.compile_train = config.cuda.compile_inference = mode != "eager"
    if mode != "eager":
        config.cuda.train_compile_mode = config.cuda.inference_compile_mode = mode
    # Search produces variable batches. Retain intermediate production buckets
    # so a 32-row request is not padded to a 128/256-row tuning cap.
    config.cuda.inference_batch_sizes = sorted({1, count, *[n for n in (8, 16, 32, 64, 128, 256, 512) if n <= count]})
    seed_all(config.seed)
    device = torch.device(config.device)
    if spec.get("checkpoint"):
        model, saved, _ = load_checkpoint(spec["checkpoint"], device)
        if saved.model != config.model or saved.board_size != config.board_size:
            raise ValueError("benchmark checkpoint model/board differs from requested config")
    else:
        model = PolicyValueNet(config.model).to(device)
    hardware = configure_cuda(model, device, config.cuda)
    replay = (load_replay_window(spec["data"], config.board_size, config.train.replay_positions)
              if spec.get("data") else ReplayWindow([synthetic_batch(config, max(count, 32))]))
    validation_arrays = replay.sample(np.random.default_rng(config.seed), min(count, 16))
    validation = validate_network(model, config, validation_arrays, precision)
    row = {"status": "ok", "kind": spec["kind"], "batch": count, "precision": precision,
           "compile_mode": mode, "hardware": hardware, "validation": validation,
           "real_replay": bool(spec.get("data"))}
    if not validation["passed"]:
        return {**row, "status": "validation_failed"}
    times = []
    startup = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    if spec["kind"] == "train":
        config.train.batch_size = count
        model.train()
        learner = CUDALearner(model, config)
        row["validation"]["gradients"] = validate_gradients(learner, validation_arrays)
        if not row["validation"]["gradients"]["passed"]:
            learner.close()
            row["validation"]["passed"] = False
            return {**row, "status": "validation_failed"}
        source = CUDABatches(replay, np.random.default_rng(config.seed), count,
                             spec["warmup"] + spec["repetitions"], device, config.cuda.prefetch)
        try:
            for index in range(spec["warmup"] + spec["repetitions"]):
                started = time.perf_counter()
                learner.step(next(source))
                torch.cuda.synchronize(device)
                if index >= spec["warmup"]:
                    times.append(time.perf_counter() - started)
                else:
                    row["startup_seconds"] = time.perf_counter() - startup
        finally:
            source.close()
            learner.close()
    elif spec["kind"] == "inference":
        backend = CUDAInference(model.eval(), device, config.cuda)
        arrays = replay.sample(np.random.default_rng(config.seed), count)
        # Compare actual compiled/padded/split search results against FP32 MHA.
        actual = backend.evaluate(arrays["features"], arrays["legal"])
        with torch.inference_mode():
            for block in model.blocks:
                block.use_sdpa = False
            tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            expected = model(torch.from_numpy(arrays["features"]).to(device),
                             torch.from_numpy(arrays["legal"]).to(device))
            p, w = expected["policy_logits"].softmax(-1), expected["value_logits"].softmax(-1)
            expected = (p.cpu().numpy(), (w[:, 2]-w[:, 0]).cpu().numpy(), expected["score_mean"].cpu().numpy())
            for block in model.blocks:
                block.use_sdpa = config.cuda.sdpa
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32, cudnn_tf32
        error = [float(np.max(np.abs(a-b))) for a, b in zip(actual, expected)]
        row["validation"]["compiled_search_errors"] = error
        if not all(np.isfinite(error)) or error[0] > .005 or error[1] > .005 or error[2] > .003:
            backend.close()
            row["validation"]["passed"] = False
            return {**row, "status": "validation_failed"}
        for index in range(spec["warmup"] + spec["repetitions"]):
            started = time.perf_counter()
            backend.evaluate(arrays["features"], arrays["legal"])
            if index >= spec["warmup"]:
                times.append(time.perf_counter() - started)
            else:
                row["startup_seconds"] = time.perf_counter() - startup
        backend.close()
    else:
        from transformer_go.inference import InferenceServer
        from transformer_go.search import Evaluator
        phase = spec["phase"]
        keys = ("selfplay",) if phase == "selfplay" else ("candidate", "baseline")
        evaluators = {key: Evaluator(deepcopy(model), device, cuda_config=config.cuda) for key in keys}
        for evaluator in evaluators.values():
            evaluator.prepare(config.board_size)
        row["startup_seconds"] = time.perf_counter() - startup
        context = multiprocessing.get_context("spawn")
        server = InferenceServer(evaluators, spec["workers"], context, count, spec["wait_ms"])
        with server:
            # Asynchronous CUDA warmup runs in its persistent executor. Keep
            # that startup outside the measured search for every candidate.
            row["startup_seconds"] = time.perf_counter() - startup
            search_epoch_start = time.time()
            started = time.perf_counter()
            ready = context.Barrier(spec["workers"] + 1) if spec.get('exclude_worker_startup') else None
            worker_startup = 0.0
            with ProcessPoolExecutor(spec["workers"], mp_context=context,
                                     initializer=init_prefix,
                                     initargs=(server.channels, config.to_dict(), phase, spec["moves"], ready)) as pool:
                # Include process startup: this is not a kernel-only metric.
                if ready is not None:
                    futures = [pool.submit(prefix_job, i) for i in range(spec['workers'])]
                    ready.wait(timeout=180)
                    worker_startup = time.perf_counter() - started
                    search_epoch_start = time.time()
                    started = time.perf_counter()
                    moves = sum(future.result() for future in futures)
                else:
                    moves = sum(pool.map(prefix_job, range(spec["workers"])))
            elapsed = time.perf_counter() - started
            search_epoch_end = time.time()
        positions = sum(stats["positions"] for stats in server.stats().values())
        return {**row, "phase": phase, "workers": spec["workers"], "wait_ms": spec["wait_ms"],
                "seconds": elapsed, "moves": moves, "moves_per_second": moves / elapsed,
                "median_seconds": elapsed, "positions_per_second": positions / elapsed,
                "search_epoch_start": search_epoch_start, "search_epoch_end": search_epoch_end,
                "worker_startup_seconds": worker_startup,
                "positions_per_second_with_startup": positions / (elapsed + worker_startup),
                "inference": server.stats(), "note": "short prefixes, not full games or long-run strength"}
    row.update(median_seconds=statistics.median(times), times=times,
               positions_per_second=count/statistics.median(times),
               peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return row


def run_isolated(spec, timeout):
    process = subprocess.Popen([sys.executable, "-m", "benchmarks.cuda_tune", "--worker-spec", json.dumps(spec)],
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        lines = [line[len("CUDA_RESULT "):] for line in stdout.splitlines() if line.startswith("CUDA_RESULT ")]
        if process.returncode == 0 and lines:
            return json.loads(lines[-1])
        return {"status": "error", "kind": spec["kind"], "batch": spec["batch"],
                "precision": spec["precision"], "compile_mode": spec["compile_mode"],
                "error": (stderr or stdout)[-6000:]}
    except subprocess.TimeoutExpired:
        # Kill only this trial's new process group, including its MCTS workers.
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return {"status": "timeout", "kind": spec["kind"], "batch": spec["batch"],
                "precision": spec["precision"], "compile_mode": spec["compile_mode"]}
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-spec", help=argparse.SUPPRESS)
    parser.add_argument("--config", default="configs/cuda-19x19.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--data", help="existing selfplay replay; read only")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kinds", nargs="+", choices=("train", "inference"), default=["train", "inference"])
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "bf16", "fp16"), default=["bf16", "fp32"])
    parser.add_argument("--compile-modes", nargs="+", choices=("eager", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"), default=["eager", "default"])
    parser.add_argument("--train-batches", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--inference-batches", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=15)
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per isolated trial")
    parser.add_argument("--search-workers", nargs="*", type=int, default=[], help="also scan real MCTS prefixes for both model-routing phases")
    parser.add_argument("--wait-ms", nargs="+", type=float, default=[0, .5, 1, 2])
    parser.add_argument("--moves", type=int, default=16)
    parser.add_argument("--output", default="runs/cuda-tune/report.json")
    args = parser.parse_args()
    if args.worker_spec:
        print("CUDA_RESULT " + json.dumps(worker_trial(json.loads(args.worker_spec)), allow_nan=False), flush=True)
        return
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable: run this benchmark on the target NVIDIA Linux machine")
    if (args.warmup < 1 or args.repetitions < 3 or args.timeout < 1 or args.moves < 1 or
            any(n < 1 for n in args.train_batches + args.inference_batches + args.search_workers) or
            any(not np.isfinite(n) or n < 0 for n in args.wait_ms)):
        parser.error("positive batches/workers/budgets and >=3 repetitions required")
    config = load_config(args.config)
    config.device, config.train.backend = args.device, "torch"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"torch": str(torch.__version__), "config": config.to_dict(), "trials": [],
              "limitations": "local optimum among tested settings; numerical gates are bounded; no strength guarantee",
              "checkpoint": args.checkpoint, "data": args.data}
    if args.checkpoint:
        from transformer_go.checkpoint import model_version
        report["checkpoint_sha256"] = model_version(args.checkpoint)

    def publish():
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(output)

    def trial(spec):
        result = run_isolated(spec, args.timeout)
        report["trials"].append(result)
        publish()
        print(json.dumps(result), flush=True)
        return result

    base = {"config": config.to_dict(), "checkpoint": args.checkpoint, "data": args.data,
            "warmup": args.warmup, "repetitions": args.repetitions}
    for kind in args.kinds:
        batches = (sorted(set(args.train_batches + [config.train.batch_size])) if kind == "train"
                   else args.inference_batches)
        for batch, precision, mode in itertools.product(batches, args.precisions, args.compile_modes):
            trial({**base, "kind": kind, "batch": batch, "precision": precision, "compile_mode": mode})
    report["best_microbenchmarks"] = {kind: choose_trial([row for row in report["trials"] if row["kind"] == kind])
                                        for kind in args.kinds}
    tuned = deepcopy(config)
    # Keep effective training batch/LR/steps unchanged in the runnable config.
    same_budget = choose_trial([row for row in report["trials"]
                                if row["kind"] == "train" and row["batch"] == config.train.batch_size])
    for kind, best in (("train", same_budget), ("inference", report["best_microbenchmarks"].get("inference"))):
        if best:
            setattr(tuned.cuda, kind + "_precision", best["precision"])
            setattr(tuned.cuda, "compile_" + kind, best["compile_mode"] != "eager")
            if best["compile_mode"] != "eager":
                setattr(tuned.cuda, kind + "_compile_mode", best["compile_mode"])
    inference_best = report["best_microbenchmarks"].get("inference")
    if inference_best:
        cap = inference_best["batch"]
        tuned.cuda.inference_batch_sizes = sorted({1, *[n for n in (8, 16, *args.inference_batches) if n <= cap]})
    for phase in ("selfplay", "evaluation"):
        if args.search_workers and inference_best:
            for workers, wait, cap in itertools.product(args.search_workers, args.wait_ms,
                                                       sorted({max(16, inference_best["batch"] // 2), inference_best["batch"]})):
                trial({**base, "config": tuned.to_dict(), "kind": "search", "phase": phase,
                       "batch": cap, "precision": tuned.cuda.inference_precision,
                       "compile_mode": tuned.cuda.inference_compile_mode if tuned.cuda.compile_inference else "eager",
                       "workers": workers, "wait_ms": wait, "moves": args.moves})
    report["search_recommendations"] = {}
    for phase in ("selfplay", "evaluation"):
        rows = [row for row in report["trials"] if row["kind"] == "search" and row.get("phase") == phase and row["status"] == "ok"]
        if rows:
            report["search_recommendations"][phase] = max(rows, key=lambda row: row["moves_per_second"])
    report["training_same_budget"] = same_budget
    report["completed"] = True
    usable = (("train" not in args.kinds or same_budget is not None) and
              ("inference" not in args.kinds or inference_best is not None))
    report["validated_scopes"] = args.kinds
    report["usable"] = usable
    if not usable:
        publish()
        raise SystemExit("a requested scope has no validated configuration at the original learning budget; inspect report errors")
    report["tuned_config"] = str(output.with_name("tuned.yaml"))
    output.with_name("tuned.yaml").write_text(yaml.safe_dump(tuned.to_dict(), sort_keys=False))
    publish()


if __name__ == "__main__":
    main()
