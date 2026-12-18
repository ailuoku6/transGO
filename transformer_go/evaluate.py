import math
import json
from pathlib import Path
from tempfile import mkdtemp
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import multiprocessing
import numpy as np
from ._native import Board
from .config import from_dict
from .style import GameStyle, summarize
from .checkpoint import load_checkpoint
from .runtime import select_inference_device
from .search import search, choose_action, SearchSession
from .search import Evaluator
from .inference import InferenceServer, worker_evaluators, validate_batching
from .gating import (DEFAULT_GATING_GAMES, GATEKEEPER_PROTOCOL,
                     gatekeeper_decision, validate_gating_options)
from .sgf import dumps as sgf_dumps
from .gtp import to_coord


_EVAL_STATE = None


def wilson_interval(wins, games, z=1.96):
    p = wins/games
    center = (p+z*z/(2*games))/(1+z*z/games)
    radius = z*math.sqrt(p*(1-p)/games+z*z/(4*games*games))/(1+z*z/games)
    return max(0, center-radius), min(1, center+radius)


def gatekeeper_temperature(move_number, board_size):
    """KataGo gatekeeper1.cfg: early=0.5, late=0.2, half-life=19.

    Search::interpolateEarly scales the half-life by board width / 19.
    This reproduces that schedule on our square boards.
    """
    return 0.2 + 0.3 * 0.5 ** (move_number / board_size)


def _play_evaluation_game(config, candidate, baseline, candidate_color, seed,
                          score_utility, max_moves, temperature=None, *, opening=(), candidate_search=None):
    board = Board(config.board_size, config.komi, config.rules)
    rng = np.random.default_rng(seed)
    candidate_tree, baseline_tree = SearchSession(), SearchSession()
    style = GameStyle() if config.train.monitor_style else None
    actions, move_comments = [], []
    stats = {side: dict(new_visits=0, depth_sum=0, max_depth=0, proven_passes=0)
             for side in ("candidate", "baseline")}
    for action in opening:
        board = board.play(action)
        actions.append(action)
        move_comments.append("fixed opening")
    if board.terminal() or len(opening) >= max_moves:
        raise ValueError("opening must leave a playable game")
    for _ in range(len(opening), max_moves):
        evaluator = candidate if board.to_play == candidate_color else baseline
        session = candidate_tree if board.to_play == candidate_color else baseline_tree
        settings = candidate_search if candidate_search is not None and board.to_play == candidate_color else config.search
        result = search(board, evaluator, settings, seed=int(rng.integers(2**31)),
                        noise=False, min_moves=0, score_utility=score_utility, session=session)
        if candidate_search is not None:
            row = stats["candidate" if board.to_play == candidate_color else "baseline"]
            row["new_visits"] += result["new_simulations"]
            row["depth_sum"] += result["new_depth_sum"]
            row["max_depth"] = max(row["max_depth"], result["new_max_depth"])
            row["proven_passes"] += int(result.get("proven_pass", False))
        move_temperature = (gatekeeper_temperature(board.move_number, board.size)
                            if temperature is None else temperature)
        decision = result.get("decision_policy", result["visits"])
        action = choose_action(decision, move_temperature, rng)
        top = int(np.argmax(decision))
        top_point = to_coord(top, board.size)
        actions.append(int(action))
        move_comments.append(
            f"temperature={move_temperature:.6g}; MCTS top={top_point}; "
            f"top visits={int(result['visits'][top])}; "
            f"chosen visits={int(result['visits'][action])}; "
            f"chosen is top={bool(decision[action] == decision[top])}")
        previous, board = board, board.play(action)
        if style is not None:
            style.observe(previous, board, result)
        candidate_tree.advance(action)
        baseline_tree.advance(action)
        if board.terminal():
            break
    forced_scored = not board.terminal()
    no_result = board.no_result()
    # Board.result() scores a copy using KataGo BoardHistory::endAndScoreGameNow,
    # matching gatekeeper's handling of a game that reaches maxMovesPerGame.
    winner = 0.0 if no_result else board.result() * candidate_color
    outcome = "no_result" if no_result else ("win" if winner > 0 else ("loss" if winner < 0 else "draw"))
    extra = {}
    if style is not None:
        absolute = None if no_result else winner * candidate_color
        extra["style"] = {"candidate": style.finish(absolute, candidate_color),
                          "baseline": style.finish(absolute, -candidate_color)}
    return {**extra, "outcome": outcome, "forced_scored": forced_scored, "moves": board.move_number,
            "actions": actions, "score": None if no_result else board.score(),
            "move_comments": move_comments, "search_stats": stats}


class _EvaluationRecorder:
    """Export only counted games, in the parent's deterministic result order."""

    def __init__(self, directory, config, settings, seed, score_utility,
                 candidate_name, baseline_name):
        self.directory = None
        if directory is not None:
            root = Path(directory)
            root.mkdir(parents=True, exist_ok=True)
            # A rerun of the same iteration/seed must not replace old records.
            self.directory = Path(mkdtemp(prefix=f"match-{seed}-", dir=root))
        self.config = config
        self.metadata = {"kind": "evaluation", "match_seed": seed,
                         "score_utility": score_utility, "play_settings": settings,
                         "candidate": str(candidate_name), "baseline": str(baseline_name)}

    def summary(self):
        return {"sgf_dir": str(self.directory)} if self.directory is not None else {}

    def save(self, game, number, candidate_color, seed):
        if self.directory is None:
            return {}
        candidate, baseline = self.metadata["candidate"], self.metadata["baseline"]
        black, white = ((candidate, baseline) if candidate_color == 1 else (baseline, candidate))
        metadata = {**self.metadata, "game": number, "game_seed": seed,
                    "candidate_color": "black" if candidate_color == 1 else "white",
                    "outcome": game["outcome"], "forced_scored": game["forced_scored"],
                    "termination": ("move_limit" if game["forced_scored"] else
                                    "no_result" if game["outcome"] == "no_result" else "normal")}
        if "style" in game:
            metadata["style"] = game["style"]
        path = self.directory / f"game-{number:04d}.sgf"
        text = sgf_dumps(
            self.config.board_size, self.config.komi, game["actions"],
            score=game["score"], rules=self.config.rules,
            result="Void" if game["outcome"] == "no_result" else None,
            black_name=black, white_name=white,
            comment=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            move_comments=game["move_comments"])
        temporary = path.with_suffix(".sgf.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
        return {"sgf_path": str(path)}


def _load_evaluation_models(raw, candidate_path, baseline_path, requested_device=None,
                            evaluator_options=None):
    """Load and validate both networks once in the parent process."""
    config = from_dict(raw)
    requested = config.device if requested_device is None else str(requested_device)
    options = dict(evaluator_options or {})
    if options.get("backend", "torch") == "torch":
        options.setdefault("cuda_config", config.cuda)
    device = select_inference_device(requested, options.get("backend", "torch"))
    candidate, candidate_config, _ = load_checkpoint(candidate_path, device, selfplay_only=True)
    baseline, baseline_config, _ = load_checkpoint(baseline_path, device, selfplay_only=True)
    candidate_raw = candidate_config.to_dict()
    baseline_raw = baseline_config.to_dict()
    requested_raw = config.to_dict()
    # Device, optimizer and training hyperparameters are runtime choices for
    # evaluation.  The two networks must share their architecture, and the
    # requested board size must match their dynamic output geometry.
    if (candidate_raw["model"] != baseline_raw["model"] or
            candidate_raw["board_size"] != baseline_raw["board_size"]):
        raise ValueError("candidate and baseline checkpoint configurations differ")
    if (candidate_raw["model"] != requested_raw["model"] or
            candidate_raw["board_size"] != requested_raw["board_size"]):
        raise ValueError("evaluation checkpoint configuration differs from requested config")
    options.setdefault("staged_value", config.search.calibration)
    evaluators = {"candidate": Evaluator(candidate, device, **options),
                  "baseline": Evaluator(baseline, device, **options)}
    try:
        for evaluator in evaluators.values():
            evaluator.prepare(config.board_size)
    except BaseException:
        for evaluator in evaluators.values():
            evaluator.close()
        raise
    return evaluators


def _init_evaluation_worker(raw, channels, cancelled=None):
    global _EVAL_STATE
    import torch
    torch.set_num_threads(1)
    candidate, baseline = worker_evaluators(channels, ("candidate", "baseline"), cancelled)
    _EVAL_STATE = (from_dict(raw), candidate, baseline)


def _evaluation_game_task(candidate_color, seed, score_utility, max_moves, temperature=None):
    if _EVAL_STATE is None:
        raise RuntimeError("evaluation worker was not initialized")
    config, candidate, baseline = _EVAL_STATE
    return _play_evaluation_game(config, candidate, baseline, candidate_color, seed,
                                 score_utility, max_moves, temperature)


def _validate_evaluation_args(config, games, score_utility, required_candidate_win_prop,
                              seed, max_moves, temperature=None):
    validate_gating_options(games, required_candidate_win_prop)
    if not math.isfinite(score_utility) or score_utility < 0:
        raise ValueError("score_utility must be finite and nonnegative")
    if not isinstance(max_moves, int) or isinstance(max_moves, bool) or max_moves < 1:
        raise ValueError("max_moves must be a positive integer")
    seed = config.seed if seed is None else seed
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("evaluation seed must be a nonnegative integer")
    if temperature is not None:
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if required_candidate_win_prop is not None:
            raise ValueError("temperature override is for diagnostic matches, not gatekeeper promotion")
    return seed


def _evaluation_schedule(games, seed):
    """Build the deterministic color/seed schedule before starting workers."""
    rng = np.random.default_rng(seed)
    schedule = []
    colors = None
    for g in range(games):
        if g % 2 == 0:
            colors = rng.permutation([1, -1]).tolist()
        schedule.append((colors[g % 2], int(rng.integers(2**31))))
    return schedule


def _play_settings(config, max_moves, temperature=None, score_utility=0.):
    return {"board_size": config.board_size, "komi": config.komi, "rules": config.rules,
            "max_moves": max_moves, "opening": "empty",
            "temperature_early": 0.5 if temperature is None else temperature,
            "temperature_late": 0.2 if temperature is None else temperature,
            "temperature_halflife_19x19": 19 if temperature is None else None,
            "temperature_override": temperature,
            "move_selection": "opening-halving-then-visits" if config.search.opening_halving else
                              "visit-argmax" if temperature == 0 else "visit-temperature-sampling",
            "simulations": config.search.simulations,
            "staged_value": config.search.staged_value,
            "search_options": config.to_dict()["search"],
            "root_noise": False, "tree_reuse": config.search.reuse_tree(score_utility),
            "search_budget": "retained-plus-new-edge-visits"}


def _record_style(styles, game):
    style = game.get("style") or game.get("recovery_metadata", {}).get("style")
    if style:
        styles.append(style)


def _match_style(config, styles, played, report):
    if not config.train.monitor_style:
        return {}
    summary = {side: summarize([s[side] for s in styles]) for side in ("candidate", "baseline")}
    summary["missing_games"] = played - len(styles)
    report({"event": "evaluation_style", **summary})
    return {"style": summary}


def _finish_evaluation(config, games, seed, required_candidate_win_prop, score_utility,
                       max_moves, report, play_game, *, sgf_dir=None, temperature=None,
                       candidate_name="candidate", baseline_name="baseline"):
    """Run and aggregate a match; ``play_game`` is called with schedule entries."""
    gating = required_candidate_win_prop is not None
    target = games * required_candidate_win_prop if gating else None
    settings = _play_settings(config, max_moves, temperature, score_utility)
    recorder = _EvaluationRecorder(sgf_dir, config, settings, seed, score_utility,
                                   candidate_name, baseline_name)
    report({"event": "evaluation_start", "games": games, "seed": seed,
            "protocol": (GATEKEEPER_PROTOCOL if gating else "full-match-v2"
                         if temperature is None else "diagnostic-fixed-temperature-v1"),
            "required_candidate_win_prop": required_candidate_win_prop,
            "target_points": target, "score_utility": score_utility,
            "play_settings": settings, **recorder.summary()})
    styles = []
    wins = losses = draws = no_results = forced_scored = 0
    decision = "pending" if gating else None
    stop_reason = "max_games"
    schedule = _evaluation_schedule(games, seed)
    for g, (candidate_color, game_seed) in enumerate(schedule):
        game = play_game(candidate_color, game_seed)
        _record_style(styles, game)
        outcome = game["outcome"]
        if outcome not in ("win", "loss", "draw", "no_result"):
            raise ValueError("invalid evaluation outcome")
        wins += outcome == "win"
        losses += outcome == "loss"
        draws += outcome == "draw"
        no_results += outcome == "no_result"
        forced_scored += int(game["forced_scored"])
        played = g + 1
        recording = recorder.save(game, played, candidate_color, game_seed)
        points = wins + 0.5 * (draws + no_results)
        if gating:
            decision = gatekeeper_decision(points, played, games, required_candidate_win_prop)
        report({"event": "evaluation_game", "game": played, "games": games,
                "wins": wins, "losses": losses, "draws": draws, "no_results": no_results,
                "truncated": forced_scored, "forced_scored": forced_scored,
                "candidate_points": points, "baseline_points": played - points,
                "target_points": target, "decision": decision,
                "candidate_color": "black" if candidate_color == 1 else "white",
                "game_seed": game_seed, "moves": game["moves"], "outcome": outcome,
                "game_forced_scored": game["forced_scored"], **recording})
        if gating and decision != "pending" and played < games:
            stop_reason = ("candidate_reached_target" if decision == "accepted"
                           else "candidate_cannot_reach_target")
            report({"event": "evaluation_stopped", "game": played, "games": games,
                    "decision": decision, "reason": stop_reason,
                    "candidate_points": points, "target_points": target})
            break
    rate = points / played
    interval = wilson_interval(points, played)
    elo = 400*math.log10(rate/(1-rate)) if 0 < rate < 1 else None
    return {**_match_style(config, styles, played, report), "games": games, "played": played, "completed": played,
            "wins": wins, "losses": losses, "draws": draws, "no_results": no_results,
            "truncated": forced_scored, "forced_scored": forced_scored,
            "candidate_points": points, "baseline_points": played - points,
            "winrate": rate, "confidence95": interval, "elo_difference": elo,
            "seed": seed, "play_settings": settings, **recorder.summary(),
            "early_stopped": played < games, "stop_reason": stop_reason,
            "gating": {"protocol": GATEKEEPER_PROTOCOL,
                       "required_candidate_win_prop": required_candidate_win_prop,
                       "target_points": target, "decision": decision} if gating else None}


def evaluate(config, candidate, baseline, games=DEFAULT_GATING_GAMES, report=print, score_utility=0.0,
             *, required_candidate_win_prop=None, seed=None, max_moves=1600, sgf_dir=None,
             temperature=None, candidate_name="candidate", baseline_name="baseline"):
    """Play a full measurement match, or a gatekeeper match with early stopping.

    Colors are shuffled in pairs, like KataGo MatchPairer. Games start empty
    and use randomized visit-based selection without root Dirichlet noise.
    Board size/rules/komi and the search engine remain this project's config.
    Set required_candidate_win_prop to enable gatekeeper decisions. Wilson
    intervals and Elo are descriptive only, especially after early stopping.
    sgf_dir saves counted games in a unique match directory. temperature=0
    selects the visit argmax for a diagnostic match; overrides cannot gate.
    """
    seed = _validate_evaluation_args(config, games, score_utility,
                                     required_candidate_win_prop, seed, max_moves, temperature)
    return _finish_evaluation(
        config, games, seed, required_candidate_win_prop, score_utility, max_moves, report,
        lambda candidate_color, game_seed: _play_evaluation_game(
            config, candidate, baseline, candidate_color, game_seed, score_utility, max_moves, temperature),
        sgf_dir=sgf_dir, temperature=temperature,
        candidate_name=candidate_name, baseline_name=baseline_name,
    )


def evaluate_parallel(config, candidate_path, baseline_path, games=DEFAULT_GATING_GAMES,
                      workers=2, report=print, score_utility=0.0, *,
                      required_candidate_win_prop=None, seed=None, max_moves=1600,
                      device=None, inference_batch_size=256, inference_wait_ms=2.0,
                      sgf_dir=None, temperature=None, candidate_name=None, baseline_name=None,
                      evaluator_options=None):
    """Evaluate in spawned processes while aggregating in deterministic order.

    Workers immediately receive another game when one completes. Results are
    still counted in schedule order so gatekeeper decisions and SGF numbering
    are deterministic. A gatekeeper decision stops further submissions; games
    already running do not affect ``played`` or promotion.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 2:
        raise ValueError("parallel evaluation requires workers >= 2")
    validate_batching(inference_batch_size, inference_wait_ms)
    seed = _validate_evaluation_args(config, games, score_utility,
                                     required_candidate_win_prop, seed, max_moves, temperature)
    schedule = _evaluation_schedule(games, seed)
    worker_count = min(games, workers)
    gating = required_candidate_win_prop is not None
    target = games * required_candidate_win_prop if gating else None
    settings = _play_settings(config, max_moves, temperature, score_utility)
    settings["workers"] = worker_count
    settings["scheduler"] = "spawn-process-work-queue"
    settings["inference"] = "central-batched"
    settings["inference_backend"] = (evaluator_options or {}).get("backend", "torch")
    if settings["inference_backend"] == "coreml":
        settings["coreml_execution"] = (evaluator_options or {}).get("coreml_execution", "dual")
    settings["inference_batch_size"] = inference_batch_size
    settings["inference_wait_ms"] = inference_wait_ms
    recorder = _EvaluationRecorder(
        sgf_dir, config, settings, seed, score_utility,
        candidate_path if candidate_name is None else candidate_name,
        baseline_path if baseline_name is None else baseline_name)
    report({"event": "evaluation_start", "games": games, "seed": seed,
            "protocol": (GATEKEEPER_PROTOCOL if gating else "full-match-v2"
                         if temperature is None else "diagnostic-fixed-temperature-v1"),
            "required_candidate_win_prop": required_candidate_win_prop,
            "target_points": target, "score_utility": score_utility,
            "play_settings": settings, **recorder.summary()})
    styles = []
    wins = losses = draws = no_results = forced_scored = 0
    decision = "pending" if gating else None
    stop_reason = "max_games"
    played = 0
    points = 0.0
    evaluators = _load_evaluation_models(config.to_dict(), candidate_path, baseline_path, device,
                                        evaluator_options)
    from contextlib import ExitStack
    with ExitStack() as resources:
        for evaluator in evaluators.values():
            resources.callback(evaluator.close)
        context = multiprocessing.get_context("spawn")
        cancelled = context.Event()
        with InferenceServer(evaluators, worker_count, context,
                             inference_batch_size, inference_wait_ms,
                             report=report, phase="evaluation") as server, ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=context,
            initializer=_init_evaluation_worker,
            initargs=(config.to_dict(), server.channels, cancelled),
        ) as pool:
            next_submit = 0
            next_count = 0
            completed_results = {}
            pending = {}

            def submit_next():
                nonlocal next_submit
                if next_submit >= games:
                    return
                color, game_seed = schedule[next_submit]
                future = pool.submit(_evaluation_game_task, color, game_seed,
                                     score_utility, max_moves, temperature)
                pending[future] = next_submit
                next_submit += 1

            for _ in range(worker_count):
                submit_next()

            while pending:
                # Once every game is submitted, this count can only decrease.
                # Count unfinished futures, including games blocked on inference.
                if next_submit == games:
                    server.update_coreml_tail(len(pending))
                if (server.cuda_process and server.max_wait > 0 and next_submit == games
                        and len(pending) <= config.cuda.evaluation_zero_wait_max_games):
                    server.max_wait = 0.0
                    report({"event": "evaluation_tail_batching", "pending_games": len(pending),
                            "inference_wait_ms": 0.0})
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda item: pending[item]):
                    index = pending.pop(future)
                    completed_results[index] = future.result()

                while next_count in completed_results:
                    candidate_color, game_seed = schedule[next_count]
                    game = completed_results.pop(next_count)
                    _record_style(styles, game)
                    outcome = game["outcome"]
                    if outcome not in ("win", "loss", "draw", "no_result"):
                        raise ValueError("invalid evaluation outcome")
                    wins += outcome == "win"
                    losses += outcome == "loss"
                    draws += outcome == "draw"
                    no_results += outcome == "no_result"
                    forced_scored += int(game["forced_scored"])
                    played += 1
                    recording = recorder.save(game, played, candidate_color, game_seed)
                    points = wins + 0.5 * (draws + no_results)
                    if gating:
                        decision = gatekeeper_decision(points, played, games,
                                                       required_candidate_win_prop)
                    report({"event": "evaluation_game", "game": played, "games": games,
                            "wins": wins, "losses": losses, "draws": draws,
                            "no_results": no_results, "truncated": forced_scored,
                            "forced_scored": forced_scored, "candidate_points": points,
                            "baseline_points": played - points, "target_points": target,
                            "decision": decision,
                            "candidate_color": "black" if candidate_color == 1 else "white",
                            "game_seed": game_seed, "moves": game["moves"],
                            "outcome": outcome, "game_forced_scored": game["forced_scored"],
                            **recording})
                    if gating and decision != "pending" and played < games:
                        stop_reason = ("candidate_reached_target" if decision == "accepted"
                                       else "candidate_cannot_reach_target")
                        report({"event": "evaluation_stopped", "game": played, "games": games,
                                "decision": decision, "reason": stop_reason,
                                "candidate_points": points, "target_points": target})
                        break
                    next_count += 1
                    if gating and decision != "pending":
                        break

                if gating and decision != "pending":
                    # Future.cancel() cannot stop a game that has already started.
                    # These games are excluded by the existing deterministic gate;
                    # let their next neural request unwind the native search.
                    cancelled.set()
                    for future in pending:
                        future.cancel()
                    break

                for _ in range(len(done)):
                    submit_next()
        rate = points / played
        interval = wilson_interval(points, played)
        elo = 400*math.log10(rate/(1-rate)) if 0 < rate < 1 else None
        return {**_match_style(config, styles, played, report), "games": games, "played": played, "completed": played,
                "wins": wins, "losses": losses, "draws": draws, "no_results": no_results,
                "truncated": forced_scored, "forced_scored": forced_scored,
                "candidate_points": points, "baseline_points": played - points,
                "winrate": rate, "confidence95": interval, "elo_difference": elo,
                "seed": seed, "play_settings": settings, **recorder.summary(),
                "inference": server.stats(),
                "early_stopped": played < games, "stop_reason": stop_reason,
                "gating": {"protocol": GATEKEEPER_PROTOCOL,
                           "required_candidate_win_prop": required_candidate_win_prop,
                           "target_points": target, "decision": decision} if gating else None}
