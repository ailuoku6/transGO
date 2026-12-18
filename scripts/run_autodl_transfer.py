"""Resume a copied partial gatekeeper match, then continue the CUDA loop.

Existing counted SGFs are replayed as recorded results, with their original
metadata preserved. Only missing games are computed. No training is repeated
for a candidate whose learner checkpoint and completed summary already exist.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import torch
import numpy as np

from transformer_go import evaluate as evaluation
from transformer_go import actors
from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.config import SearchConfig, load_config, training_configs_match
from transformer_go.exploration import exploration_settings
from transformer_go.gating import GATEKEEPER_PROTOCOL, validate_gating_options
from transformer_go.pipeline import atomic_copy, run_pipeline, should_promote
from transformer_go.pipeline import selfplay_iteration_seed, validate_eval_every, write_iteration_record
from transformer_go.training_metrics import append_loss_history
from transformer_go.selfplay import MAX_ATTEMPTS_PER_GAME
from transformer_go.runtime import seed_all
from transformer_go.sgf import parse


_REAL_GAME = evaluation._evaluation_game_task
_REAL_RECORDER = evaluation._EvaluationRecorder
_CACHE = None
_REAL_ACTOR = actors._actor_game_task
_REAL_RESERVATION = actors.reserve_seed_block
_SELFPLAY_REUSE = None
_SELFPLAY_MANIFEST = None


def cached_or_real_actor(output, seed, min_moves=0, score_utility=0.0,
                         selfplay_policy='legacy', seeds_reserved=False):
    global _SELFPLAY_MANIFEST
    manifest = os.environ.get('TRANSFORMER_GO_SELFPLAY_RESUME')
    if manifest:
        if _SELFPLAY_MANIFEST is None:
            _SELFPLAY_MANIFEST = json.loads(Path(manifest).read_text())
        offset = seed - _SELFPLAY_MANIFEST['new_seed_block']
        if offset >= 0 and offset % MAX_ATTEMPTS_PER_GAME == 0:
            index = offset // MAX_ATTEMPTS_PER_GAME
            paths = _SELFPLAY_MANIFEST['paths']
            if index < len(paths):
                return [paths[index]], [{'event': 'selfplay_game_reused', 'path': paths[index]}]
    return _REAL_ACTOR(output, seed, min_moves, score_utility, selfplay_policy, seeds_reserved)


def reserve_with_selfplay_reuse(directory, count, minimum_seed=0):
    base = _REAL_RESERVATION(directory, count, minimum_seed)
    if _SELFPLAY_REUSE is not None and _SELFPLAY_REUSE.get('armed'):
        manifest = Path(_SELFPLAY_REUSE['manifest'])
        manifest.write_text(json.dumps({**_SELFPLAY_REUSE, 'new_seed_block': base}, indent=2))
        os.environ['TRANSFORMER_GO_SELFPLAY_RESUME'] = str(manifest)
        _SELFPLAY_REUSE['armed'] = False
        report({'event': 'selfplay_resume', 'iteration': _SELFPLAY_REUSE['iteration'],
                'reused_games': len(_SELFPLAY_REUSE['paths']), 'new_seed_block': base})
    else:
        os.environ.pop('TRANSFORMER_GO_SELFPLAY_RESUME', None)
    return base


def prepare_selfplay_reuse(root, config, args):
    index = max((int(p.stem.split('-')[1]) for p in root.glob('iteration-*.json')), default=0) + 1
    first = selfplay_iteration_seed(config.seed, index)
    version = model_version(root / 'best.pt')
    expected_exploration = exploration_settings(config, 'katago')
    manifest = root / '.autodl-selfplay-resume.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    explicit, active_block = {}, first
    if previous and previous['iteration'] == index:
        if previous['best_sha256'] != version:
            raise ValueError('pending selfplay recovery model changed')
        explicit = {Path(path).name: i for i, path in enumerate(previous['paths'])}
        active_block = previous['new_seed_block']
    found = {}
    for path in (root / 'replay').glob('*.npz'):
        with np.load(path, allow_pickle=False) as shard:
            meta = json.loads(str(shard['metadata']))
        seed = meta.get('seed', -1)
        if path.name in explicit:
            game = explicit[path.name]
        elif active_block <= seed < active_block + args.games * MAX_ATTEMPTS_PER_GAME:
            game = (seed - active_block) // MAX_ATTEMPTS_PER_GAME
        else:
            continue
        if (meta.get('source') != 'selfplay' or meta.get('model_version') != version
                or meta.get('board_size') != config.board_size or meta.get('komi') != config.komi
                or meta.get('rules') != config.rules or (not isinstance(meta.get('search'), dict)
                or {**vars(SearchConfig()), **meta['search']} != config.to_dict()['search'])
                or meta.get("tree_reuse", True) != config.search.reuse_tree(args.score_utility)
                or meta.get("future_steps") != (config.train.future_steps if config.train.future_weight else None)
                or meta.get('min_moves') != args.min_moves or meta.get('score_utility') != args.score_utility
                or meta.get('exploration') != expected_exploration or not path.with_suffix('.sgf').exists()):
            raise ValueError('partial selfplay metadata differs from the resumed protocol')
        if game in found:
            raise ValueError('duplicate completed game in pending selfplay')
        found[game] = str(path.resolve())
    if not found:
        return None
    if explicit and not set(explicit).issubset({Path(path).name for path in found.values()}):
        raise ValueError('a previously completed selfplay shard is missing')
    return {'iteration': index, 'paths': [found[i] for i in sorted(found)], 'armed': True,
            'games': args.games, 'best_sha256': version, 'old_seed_minimum': first,
            'manifest': str((root / '.autodl-selfplay-resume.json').resolve())}


def read_prefix(directory):
    result = {}
    paths = sorted(Path(directory).glob("game-*.sgf"))
    for number, path in enumerate(paths, 1):
        nodes = parse(path.read_text())
        root = nodes[0]
        meta = json.loads(root["C"][0])
        if meta["game"] != number:
            raise ValueError("recovery SGFs must be a contiguous counted prefix")
        size = int(root["SZ"][0])
        actions, comments = [], []
        for index, node in enumerate(nodes[1:]):
            move = node["B" if index % 2 == 0 else "W"][0]
            actions.append(size * size if not move else
                           (ord(move[1])-97) * size + ord(move[0])-97)
            comments.append(node.get("C", [""])[0])
        score_text = root["RE"][0]
        score = (float(score_text[2:]) * (1 if score_text[0] == "B" else -1)
                 if score_text.startswith(("B+", "W+")) else 0.0)
        color = 1 if meta["candidate_color"] == "black" else -1
        key = (color, meta["game_seed"])
        if key in result:
            raise ValueError("duplicate recovery game")
        result[key] = {"outcome": meta["outcome"], "forced_scored": meta["forced_scored"],
                       "moves": len(actions), "actions": actions, "score": score,
                       "move_comments": comments, "recovered_sgf": str(path.resolve()),
                       "recovery_metadata": meta}
    return result


def cached_or_real_game(color, seed, score_utility, max_moves, temperature=None):
    global _CACHE
    if _CACHE is None:
        _CACHE = read_prefix(os.environ["TRANSFORMER_GO_RESUME_PREFIX"])
    return _CACHE[(color, seed)] if (color, seed) in _CACHE else _REAL_GAME(
        color, seed, score_utility, max_moves, temperature)


class PreservingRecorder(_REAL_RECORDER):
    def save(self, game, number, candidate_color, seed):
        if "recovered_sgf" in game and self.directory is not None:
            target = self.directory / f"game-{number:04d}.sgf"
            shutil.copyfile(game["recovered_sgf"], target)
            return {"sgf_path": str(target), "recovered_from": game["recovered_sgf"]}
        return super().save(game, number, candidate_color, seed)


def report(event):
    if (_SELFPLAY_REUSE is not None and isinstance(event, dict)
            and event.get('iteration') == _SELFPLAY_REUSE['iteration']
            and 'training' in event and 'evaluation' in event):
        event['selfplay_recovery'] = {'reused_games': len(_SELFPLAY_REUSE['paths']),
                                     'manifest': _SELFPLAY_REUSE['manifest'],
                                     'timing_scope': 'selfplay and iteration times measure only the resumed remainder'}
        write_iteration_record(Path(_SELFPLAY_REUSE['manifest']).parent, event)
    print(json.dumps(event, allow_nan=False), flush=True)


def compatible_search(settings, config, score_utility):
    search = config.search
    if (settings["simulations"] != search.simulations
            or settings.get("staged_value", False) != search.staged_value
            or settings.get("tree_reuse", True) != search.reuse_tree(score_utility)):
        return False
    if "search_options" in settings:
        options = settings["search_options"]
        return isinstance(options, dict) and {
            "opening_halving": False, "random_opening_probability": 0., **options
        } == config.to_dict()["search"]
    # Older SGFs predate these switches and cannot certify a non-default run.
    defaults = SearchConfig()
    return all(getattr(search, k) == getattr(defaults, k) for k in
               ("value_temperatures", "winning_pass", "fpu_reduction", "score_scale", "relative_score", "opening_halving"))


def recoverable_prefix(directory, config, args, seed, candidate_name, baseline_name):
    matches = list(directory.glob("match-*"))
    matches = [(p, read_prefix(p)) for p in matches]
    matches = [(p, games) for p, games in matches if games]
    if not matches:
        return None, {}
    prefix, games = max(matches, key=lambda item: len(item[1]))
    schedule = evaluation._evaluation_schedule(args.eval_games, seed)
    if list(games) != schedule[:len(games)]:
        raise ValueError("saved evaluation seed/color schedule differs")
    for game in games.values():
        meta = game["recovery_metadata"]
        settings = meta["play_settings"]
        if (meta["candidate"] != candidate_name or meta["baseline"] != baseline_name
                or meta["match_seed"] != seed or meta["score_utility"] != args.score_utility
                or not compatible_search(settings, config, args.score_utility)
                or settings["board_size"] != config.board_size
                or settings["komi"] != config.komi or settings["rules"] != config.rules
                or settings["max_moves"] != 1600):
            raise ValueError("saved evaluation model/protocol differs")
    return prefix, games


def recover_pending(root, config, args):
    index = max((int(p.stem.split("-")[1]) for p in root.glob("iteration-*.json")), default=0) + 1
    candidate, best, learner = (root / f"candidate-{index:04d}.pt", root / "best.pt", root / "learner.pt")
    if not candidate.exists():
        return
    summaries = list((root / "training" / f"iteration-{index:04d}").glob("*/summary.json"))
    summaries = [json.loads(p.read_text()) for p in summaries]
    summaries = [s for s in summaries if s.get("status") == "completed"]
    if len(summaries) != 1:
        raise ValueError("expected exactly one completed pending training summary")
    training = summaries[0]
    if training["steps"] != args.steps:
        raise ValueError("pending candidate training step budget differs")
    _, saved, payload = load_checkpoint(candidate, torch.device("cpu"), selfplay_only=True)
    if not training_configs_match(saved, config) or payload["step"] != training["end_step"]:
        raise ValueError("pending training metadata/checkpoint mismatch")
    baseline_sha, candidate_sha = model_version(best), model_version(candidate)
    if candidate_sha != model_version(learner):
        # A completed candidate can be durable before the learner copy is published.
        _, previous_config, previous = load_checkpoint(learner, torch.device("cpu"), selfplay_only=True)
        if not training_configs_match(previous_config, config) or previous["step"] + 1 != training["start_step"]:
            raise ValueError("pending candidate differs from learner continuation")
        atomic_copy(candidate, learner)
    append_loss_history(root / "training-loss.csv", training)
    seed = config.seed + index * 100000 + 50000
    candidate_name = f"{candidate.name} sha256={candidate_sha}"
    baseline_name = f"best.pt sha256={baseline_sha}"
    directory = root / "evaluation" / f"iteration-{index:04d}"
    prefix, games = recoverable_prefix(directory, config, args, seed, candidate_name, baseline_name)
    # Finish a match started before a restart, even if the new cadence skips this index.
    result = None
    elapsed = 0.0
    if index % args.eval_every == 0 or prefix is not None:
        report({"event": "resume_pending_evaluation", "iteration": index,
                "reused_games": len(games), "training_step": payload["step"]})
        if prefix is not None:
            os.environ["TRANSFORMER_GO_RESUME_PREFIX"] = str(prefix.resolve())
            evaluation._evaluation_game_task = cached_or_real_game
            evaluation._EvaluationRecorder = PreservingRecorder
        started = time.perf_counter()
        try:
            result = evaluation.evaluate_parallel(
                config, candidate, best, args.eval_games, args.eval_workers, report,
                required_candidate_win_prop=args.required_candidate_win_prop,
                score_utility=args.score_utility, seed=seed,
                device=torch.device(config.device), inference_batch_size=args.batch_size,
                inference_wait_ms=args.wait_ms, evaluator_options={"cuda_config": config.cuda},
                sgf_dir=directory, candidate_name=candidate_name, baseline_name=baseline_name)
        finally:
            if prefix is not None:
                evaluation._evaluation_game_task = _REAL_GAME
                evaluation._EvaluationRecorder = _REAL_RECORDER
                os.environ.pop("TRANSFORMER_GO_RESUME_PREFIX", None)
        elapsed = time.perf_counter() - started
        if prefix is not None:
            result["recovery"] = {"reused_games": len(games), "source": str(prefix),
                                  "note": "original SGFs retain original backend metadata; remaining games use CUDA"}
    promoted = result is not None and should_promote(result, args.required_candidate_win_prop)
    if promoted:
        atomic_copy(candidate, best)
    record = {"iteration": index, "candidate": str(candidate), "promoted": promoted,
              "training": training, "training_backend": training["training_backend"],
              "selfplay_policy": "katago", "exploration": exploration_settings(config, "katago"),
              "best_sha256": model_version(best), "evaluation": result, "min_moves": args.min_moves,
              "score_utility": args.score_utility, "promotion_policy": GATEKEEPER_PROTOCOL,
              "required_candidate_win_prop": args.required_candidate_win_prop, "eval_seed": seed if result is not None else None,
              "eval_every": args.eval_every, "evaluation_status": "completed" if result is not None else "skipped",
              "baseline_sha256": baseline_sha, "candidate_sha256": candidate_sha,
              "selfplay_workers": args.selfplay_workers, "eval_workers": args.eval_workers,
              "inference_batch_size": args.batch_size, "inference_wait_ms": args.wait_ms,
              "inference_backend": "torch", "tree_reuse": config.search.reuse_tree(args.score_utility),
              "phase_seconds": {"selfplay": None, "training": None, "evaluation": elapsed},
              "iteration_seconds": None, "resume_seconds": elapsed,
              "timing_note": "full pre-interruption wall times unavailable; resume_seconds measures remaining evaluation"}
    write_iteration_record(root, record)
    report({"event": "pending_iteration_completed", "iteration": index, "promoted": promoted,
            "resume_seconds": elapsed})


def main():
    global _SELFPLAY_REUSE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="runs/transfer-19x19")
    parser.add_argument("--selfplay-workers", type=int, required=True)
    parser.add_argument("--eval-workers", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--wait-ms", type=float, default=.5)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=1, metavar="N",
                        help="evaluate on absolute iterations divisible by N (default: 1)")
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--required-candidate-win-prop", type=float, default=.55)
    parser.add_argument("--min-moves", type=int, default=180)
    parser.add_argument("--score-utility", type=float, default=.05)
    parser.add_argument('--resume-selfplay', action='store_true', help='reuse validated completed games from an interrupted selfplay phase')
    parser.add_argument('--cpu-affinity', type=int, nargs='+', help='Linux CPU IDs for this run and its children')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=int, help="additional completed loop iterations")
    budget.add_argument("--target-iteration", type=int, help="stop at this absolute iteration (default: 100)")
    args = parser.parse_args()
    validate_eval_every(args.eval_every)
    validate_gating_options(args.eval_games, args.required_candidate_win_prop)
    if args.cpu_affinity:
        os.sched_setaffinity(0, set(args.cpu_affinity))
    root = Path(args.output)
    config = load_config(args.config)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".autodl-training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seed_all(config.seed)
        before = max((int(p.stem.split("-")[1]) for p in root.glob("iteration-*.json")), default=0)
        recover_pending(root, config, args)
        if args.resume_selfplay and (root / "best.pt").is_file():
            _SELFPLAY_REUSE = prepare_selfplay_reuse(root, config, args)
            if _SELFPLAY_REUSE:
                actors.reserve_seed_block = reserve_with_selfplay_reuse
                actors._actor_game_task = cached_or_real_actor
        latest = max((int(p.stem.split("-")[1]) for p in root.glob("iteration-*.json")), default=0)
        remaining = (args.iterations - (latest - before) if args.iterations is not None
                     else (args.target_iteration or 100) - latest)
        if remaining <= 0:
            report({"event": "training_target_already_completed", "iteration": latest})
            return
        report({"event": "cuda_training_loop_start", "config": config.to_dict(),
                "args": vars(args), "remaining_iterations": remaining})
        run_pipeline(config, torch.device(config.device), root, iterations=remaining,
                     selfplay_games=args.games, train_steps=args.steps, eval_games=args.eval_games,
                     eval_every=args.eval_every,
                     promote_threshold=args.required_candidate_win_prop,
                     min_moves=args.min_moves, score_utility=args.score_utility, selfplay_workers=args.selfplay_workers,
                     eval_workers=args.eval_workers, inference_batch_size=args.batch_size,
                     inference_wait_ms=args.wait_ms, selfplay_policy="katago",
                     evaluator_options={"cuda_config": config.cuda}, report=report)


if __name__ == "__main__":
    main()
