from dataclasses import replace
from pathlib import Path
import numpy as np
from ._native import Board
from .search import search, choose_action, SearchSession
from .data import write_shard
from .sgf import dumps
from .exploration import validate_profile, selfplay_temperature, exploration_settings
from .seed_ledger import reserve_seed_block

MAX_ATTEMPTS_PER_GAME = 10


def validate_min_moves(board_size, min_moves, max_moves=None):
    limit = 4*board_size*board_size+100 if max_moves is None else max_moves
    if not isinstance(min_moves, int) or isinstance(min_moves, bool) or min_moves < 0:
        raise ValueError("min_moves must be a nonnegative integer")
    if min_moves > 0 and min_moves+2 > limit:
        raise ValueError(f"min_moves must be <= {limit-2} to leave room for two ending passes")


def play_game(config, evaluator, seed, model_version="untrained", max_moves=None, min_moves=0,
              score_utility=0.0, selfplay_policy="katago"):
    validate_min_moves(config.board_size, min_moves, max_moves)
    validate_profile(selfplay_policy)
    rng = np.random.default_rng(seed)
    board = Board(config.board_size, config.komi, config.rules)
    records, actions = [], []
    session = SearchSession()
    max_moves = 4*board.size*board.size+100 if max_moves is None else max_moves
    early_forced_passes = 0
    removed_mass, raw_tail_mass, target_tail_mass = [], [], []
    # Keep the legacy RNG sequence unchanged with mixed budgets disabled.
    fast = None
    weights = []
    if config.search.fast_probability:
        fast = replace(config.search, simulations=config.search.fast_visits, fast_probability=0.)
    for t in range(max_moves):
        cheap = fast is not None and rng.random() < config.search.fast_probability
        weights.append(0.0 if cheap else 1.0)
        result = search(board, evaluator, fast if cheap else config.search, seed=int(rng.integers(2**31)), noise=True,
                        min_moves=min_moves, score_utility=score_utility, session=session,
                        shaped_noise=selfplay_policy == "katago", policy_correction=selfplay_policy == "katago")
        temperature = selfplay_temperature(t, board.size, selfplay_policy, config.search.temperature_moves)
        target = np.asarray(result["selection_policy"], dtype=np.float64)
        action = choose_action(target, temperature, rng)
        tail = np.asarray(result["visits"]) == 1
        raw_tail_mass.append(float(np.asarray(result["policy"])[tail].sum()))
        target_tail_mass.append(float(target[tail].sum()))
        removed_mass.append(1.0 - sum(result["selection_weights"]) / result["simulations"])
        if action == board.size*board.size and t < min_moves:
            early_forced_passes += 1
        # Temperature affects actual moves only; do not sharpen the training target.
        records.append((board.features(), board.legal_mask(), target, board.to_play))
        actions.append(action)
        board = board.play(action)
        session.advance(action)
        if board.terminal():
            break
    if not board.terminal() or board.no_result():
        return None  # Never manufacture final score/ownership from a truncated game.
    n = board.size
    formal = board.formal_result()
    own = np.asarray(formal["ownership"], dtype=np.int8).reshape(n, n)
    winner, score = float(formal["winner"]), float(formal["score_black"])
    data = {
        "features": np.stack([r[0] for r in records]).astype(np.float32),
        "legal": np.asarray([r[1] for r in records], dtype=bool),
        "policy": np.asarray([r[2] for r in records], dtype=np.float32),
        "value": np.asarray([int(winner*r[3])+1 for r in records], dtype=np.int64),
        "score": np.asarray([score*r[3]/(n*n) for r in records], dtype=np.float32),
        "ownership": np.stack([(own*r[3]+1).astype(np.int64) for r in records]),
        "moves_left": np.asarray([(len(records)-i)/(n*n) for i in range(len(records))], dtype=np.float32),
        "aux_mask": np.ones(len(records), dtype=np.float32),
    }
    meta = {"source": "selfplay", "board_size": n, "komi": config.komi, "rules": config.rules,
            "seed": seed, "model_version": model_version, "search": config.to_dict()["search"],
            "score_black": score, "moves": len(records), "min_moves": min_moves,
            "dead_stones": int(np.asarray(formal["dead_stones"], dtype=np.int8).sum()),
            "adjudication_engine": formal["adjudication_engine"],
            "score_utility": score_utility,
            "tree_reuse": True, "search_budget": "retained-plus-new-edge-visits",
            "exploration": exploration_settings(config, selfplay_policy),
            "policy_correction_stats": {"mean_removed_visit_mass": float(np.mean(removed_mass)),
                                        "mean_raw_single_visit_mass": float(np.mean(raw_tail_mass)),
                                        "mean_target_single_visit_mass": float(np.mean(target_tail_mass))},
            "early_forced_passes": early_forced_passes}
    if fast is not None:
        # A reused tree may already exceed the cheap cap. Conservatively
        # supervise policy only on explicitly requested full searches.
        data["policy_weight"] = np.asarray(weights, dtype=np.float32)
        meta["full_search_moves"] = int(sum(weights))
    return data, meta, dumps(n, config.komi, actions, score, config.rules)


def generate(config, evaluator, directory, games=1, seed=None, model_version="untrained", report=print,
             min_moves=0, score_utility=0.0, selfplay_policy="katago", *, _seeds_reserved=False):
    if games < 1:
        raise ValueError("games must be positive")
    validate_min_moves(config.board_size, min_moves)
    validate_profile(selfplay_policy)
    requested_seed = config.seed if seed is None else seed
    if _seeds_reserved:
        if type(requested_seed) is not int or requested_seed < 0:
            raise ValueError("reserved seed must be a nonnegative integer")
        base_seed = requested_seed
    else:
        base_seed = reserve_seed_block(directory, games * MAX_ATTEMPTS_PER_GAME, requested_seed)
    completed, attempts = [], 0
    while len(completed) < games and attempts < games*MAX_ATTEMPTS_PER_GAME:
        game_seed = base_seed + attempts
        attempts += 1
        result = play_game(config, evaluator, game_seed, model_version, min_moves=min_moves,
                           score_utility=score_utility, selfplay_policy=selfplay_policy)
        if result is None:
            report({"event": "truncated_game_discarded", "seed": game_seed})
            continue
        data, meta, sgf = result
        path = write_shard(directory, data, meta)
        path.with_suffix(".sgf").write_text(sgf)
        completed.append(path)
        report({"event": "game_completed", "path": str(path), "moves": meta["moves"],
                "score_black": meta["score_black"], "min_moves": min_moves,
                "score_utility": score_utility,
                "selfplay_policy": selfplay_policy, "policy_correction_stats": meta["policy_correction_stats"],
                "early_forced_passes": meta["early_forced_passes"]})
    if len(completed) < games:
        raise RuntimeError("too many truncated games: increase search quality/max moves before training")
    return completed
