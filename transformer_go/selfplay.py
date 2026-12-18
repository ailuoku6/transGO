from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from ._native import Board
from .search import search, choose_action, SearchSession
from .data import write_shard
from .style import GameStyle
from .opening import random_opening
from .sgf import dumps, parse
from .exploration import validate_profile, selfplay_temperature, exploration_settings
from .seed_ledger import reserve_seed_block

MAX_ATTEMPTS_PER_GAME = 10


def validate_min_moves(board_size, min_moves, max_moves=None):
    limit = 4*board_size*board_size+100 if max_moves is None else max_moves
    if not isinstance(min_moves, int) or isinstance(min_moves, bool) or min_moves < 0:
        raise ValueError("min_moves must be a nonnegative integer")
    if min_moves > 0 and min_moves+2 > limit:
        raise ValueError(f"min_moves must be <= {limit-2} to leave room for two ending passes")


class TailBudget:
    """Require repeated passes by the same leader, checked against legal terminal scores."""
    def __init__(self, search_config):
        self.cfg = search_config
        self.count = self.side = 0

    def after_move(self, board):
        """Update exactly once after each real move, including a replayed prefix."""
        if not self.cfg.tail_passes or board.last_move != board.size**2 or board.terminal():
            return
        passer = -board.to_play
        end = board.play(board.size**2) if board.legal(board.size**2) else None
        leading = (end is not None and end.terminal() and not end.no_result()
                   and end.score() * passer > self.cfg.tail_margin)
        if not leading or self.side != passer:
            self.count = 0
        self.side = passer
        self.count += int(leading)

    @property
    def active(self):
        return self.cfg.tail_passes > 0 and self.count >= self.cfg.tail_passes


def future_targets(values, players, winners, steps):
    # Convert each later search's pure W-L to this player's perspective.
    # If a horizon reaches the terminal, use the actual outcome, including draws.
    result = np.zeros((len(values), 3), np.float32)
    terminal = np.eye(3, dtype=np.float32)[winners]
    for k in steps:
        if k < len(values):
            v = np.clip(values[k:] * players[k:] * players[:-k], -1, 1)
            result[:-k, 0] += (1-v)/2
            result[:-k, 2] += (1+v)/2
        result[-k:] += terminal[-k:]
    return result / len(steps)


def fork_opening(config, directory, seed):
    """Replay a previous independent mainline, never sampling unfinished peer games."""
    if not config.search.fork_probability:
        return [], None
    rng = np.random.default_rng([seed, 7129])
    if rng.random() >= config.search.fork_probability:
        return [], None
    # Standard pipeline uses one million seed ids per iteration.
    cutoff = seed // 1_000_000 * 1_000_000
    from hashlib import blake2b
    def rank(path):
        return blake2b(f"{seed}/{path.stem}".encode(),digest_size=16).digest()
    for path in sorted(Path(directory).glob("*.sgf"), key=rank):
        if not path.with_suffix(".npz").exists():
            continue
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
        if (meta["source"] != "selfplay" or meta["seed"] >= cutoff or meta.get("prefix_moves") or meta.get("fork_parent")
                or meta["board_size"] != config.board_size or meta["rules"] != config.rules
                or meta["komi"] != config.komi or meta["moves"] < 8):
            continue
        nodes = parse(path.read_text())[1:]
        if len(nodes) != meta["moves"]:
            raise ValueError("inconsistent fork parent")
        # Bias towards genuine competing variations, retaining support for
        # every midgame position and replaying the full history for superko.
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            policy = z["policy"]
        candidates = np.arange(len(nodes)//4, len(nodes)//2+1)
        spread = 1.05 - policy[candidates].max(axis=1)
        length = int(rng.choice(candidates, p=spread/spread.sum()))
        actions = []
        for i, node in enumerate(nodes[:length]):
            point = node["W" if i%2 else "B"][0]
            actions.append(config.board_size**2 if not point else
                           (ord(point[1])-97)*config.board_size + ord(point[0])-97)
        return actions, meta["game_id"]
    return [], None


def play_game(config, evaluator, seed, model_version="untrained", max_moves=None, min_moves=0,
              score_utility=0.0, selfplay_policy="katago", *, opening=(), parent=None):
    validate_min_moves(config.board_size, min_moves, max_moves)
    validate_profile(selfplay_policy)
    opening_kind = None
    if not opening and not parent:
        opening, opening_kind = random_opening(config, seed)
    rng = np.random.default_rng(seed)
    board = Board(config.board_size, config.komi, config.rules)
    records, actions = [], list(opening)
    budget = TailBudget(config.search)
    for action in opening:
        board = board.play(action)
        budget.after_move(board)
    style = GameStyle() if config.train.monitor_style else None
    wins = []
    tail_moves = proven = new_visits = 0
    session = SearchSession()
    max_moves = 4*board.size*board.size+100 if max_moves is None else max_moves
    early_forced_passes = 0
    removed_mass, raw_tail_mass, target_tail_mass = [], [], []
    # Keep the legacy RNG sequence unchanged with mixed budgets disabled.
    fast = None
    weights = []
    if config.search.fast_probability or config.search.tail_passes:
        fast = replace(config.search, simulations=config.search.fast_visits, fast_probability=0., tail_passes=0)
    for t in range(len(opening), max_moves):
        in_tail = budget.active
        probability = config.search.tail_fast_probability if in_tail else config.search.fast_probability
        cheap = bool(probability and rng.random() < probability)
        if t == 0 and config.search.opening_halving:
            cheap = False  # Keep the full budget and a supervised empty-board target.
        tail_moves += int(in_tail)
        weights.append(0.0 if cheap else 1.0)
        result = search(board, evaluator, fast if cheap else config.search, seed=int(rng.integers(2**31)), noise=True,
                        min_moves=min_moves, score_utility=score_utility, session=session,
                        shaped_noise=selfplay_policy == "katago", policy_correction=selfplay_policy == "katago")
        if config.train.future_weight:
            wins.append(result["win_value"])
        if result.get("proven_pass"):
            weights[-1] = 1.
            proven += 1
        new_visits += result.get("new_simulations", result["simulations"])
        temperature = selfplay_temperature(t, board.size, selfplay_policy, config.search.temperature_moves)
        target = np.asarray(result["selection_policy"], dtype=np.float64)
        action = choose_action(result.get("decision_policy", target), temperature, rng)
        tail = np.asarray(result["visits"]) == 1
        raw_tail_mass.append(float(np.asarray(result["policy"])[tail].sum()))
        target_tail_mass.append(float(target[tail].sum()))
        removed_mass.append(1.0 - sum(result["selection_weights"]) / result["simulations"])
        if action == board.size*board.size and t < min_moves:
            early_forced_passes += 1
        # Temperature affects actual moves only; do not sharpen the training target.
        records.append((board.features(), board.legal_mask(), target, board.to_play))
        actions.append(action)
        previous, board = board, board.play(action)
        if style is not None:
            style.observe(previous, board, result)
        budget.after_move(board)
        session.advance(action)
        if board.terminal():
            break
    if not records or not board.terminal() or board.no_result():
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
        # Prefix moves are in the SGF only. The first training row is already
        # at ply len(opening), and the last row has one move remaining.
        "moves_left": (len(actions) - np.arange(len(opening), len(actions), dtype=np.float32)) / (n*n),
        "aux_mask": np.ones(len(records), dtype=np.float32),
    }
    meta = {"source": "selfplay", "board_size": n, "komi": config.komi, "rules": config.rules,
            "seed": seed, "model_version": model_version, "search": config.to_dict()["search"],
            "score_black": score, "moves": len(records), "min_moves": min_moves,
            "dead_stones": int(np.asarray(formal["dead_stones"], dtype=np.int8).sum()),
            "adjudication_engine": formal["adjudication_engine"],
            "score_utility": score_utility,
            "tree_reuse": config.search.reuse_tree(score_utility), "search_budget": "retained-plus-new-edge-visits",
            "exploration": exploration_settings(config, selfplay_policy),
            "policy_correction_stats": {"mean_removed_visit_mass": float(np.mean(removed_mass)),
                                        "mean_raw_single_visit_mass": float(np.mean(raw_tail_mass)),
                                        "mean_target_single_visit_mass": float(np.mean(target_tail_mass))},
            "early_forced_passes": early_forced_passes}
    if style is not None:
        meta["style"] = style.finish(winner)
    if opening:
        meta["prefix_moves"] = len(opening)
        if parent:
            meta["fork_parent"] = parent
        else:
            meta["opening_kind"] = opening_kind or "fixed"
    meta.update(tail_moves=tail_moves, proven_passes=proven, new_visits=new_visits)
    if config.train.future_weight:
        data["future_wdl"] = future_targets(np.asarray(wins), np.array([r[3] for r in records]),
                                             data["value"], config.train.future_steps)
        meta["future_steps"] = config.train.future_steps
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
        branch = {}
        if config.search.fork_probability:
            opening, parent = fork_opening(config, directory, game_seed)
            branch = dict(opening=opening, parent=parent)
        result = play_game(config, evaluator, game_seed, model_version, min_moves=min_moves,
                           score_utility=score_utility, selfplay_policy=selfplay_policy, **branch)
        if result is None:
            report({"event": "truncated_game_discarded", "seed": game_seed})
            continue
        data, meta, sgf = result
        path = write_shard(directory, data, meta)
        path.with_suffix(".sgf").write_text(sgf)
        completed.append(path)
        report({**({"style": meta["style"]} if "style" in meta else {}),
                "event": "game_completed", "path": str(path), "moves": meta["moves"],
                "score_black": meta["score_black"], "min_moves": min_moves,
                "score_utility": score_utility, "full_search_moves": meta.get("full_search_moves",meta["moves"]),
                "tail_moves": meta.get("tail_moves",0), "fork_parent": meta.get("fork_parent"),
                "opening_kind": meta.get("opening_kind"), "prefix_moves": meta.get("prefix_moves", 0),
                "new_visits": meta.get("new_visits"), "proven_passes": meta.get("proven_passes",0),
                "selfplay_policy": selfplay_policy, "policy_correction_stats": meta["policy_correction_stats"],
                "early_forced_passes": meta["early_forced_passes"]})
    if len(completed) < games:
        raise RuntimeError("too many truncated games: increase search quality/max moves before training")
    return completed
