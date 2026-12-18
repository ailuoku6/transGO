"""Read-only playing style diagnostics. No extra network calls or sampling."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .opening import geometry


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class GameStyle:
    """Count the actual line only. Never treat a forced pass as a policy prediction."""
    def __init__(self):
        self.counts = {1: Counter(), -1: Counter()}
        self.atari_run = {1: 0, -1: 0}
        self.passed = False

    def _opening(self, ply, action, result):
        # Attribute whole-game opening statistics to the first player. Ignore
        # fixed/random prefixes and branches, whose first ply is unobserved.
        c = self.counts[1]
        if ply and not c["opening_games"]:
            return
        _, masks = geometry()
        if ply == 0:
            c["opening_games"] = 1
            for name, points in masks.items():
                c["first_" + name] = int(action in points)
            if result and "base_priors" in result:
                c["opening_searches"] = 1
                c["opening_depth"] = result["new_depth_sum"] / result["new_simulations"]
                c["opening_corner_visits"] = sum(result["visits"][i] for i in masks["corner"])
                for stage, key in (("prior", "base_priors"), ("visit", "policy"),
                                   ("policy", "selection_policy")):
                    p = np.asarray(result[key], dtype=float)
                    for name, points in masks.items():
                        c[f"opening_{name}_{stage}"] = float(p[points].sum())
                    nz = p[p > 0]
                    c[f"opening_{stage}_entropy"] = float(-nz @ np.log(nz))
        if not c["entered_corner"] and action in masks["corner"]:
            c["entered_corner"] = 1
            c["first_corner_move"] = ply + 1
        if ply < 20:
            c["opening_moves"] += 1
            c["outer_moves"] += int(action in masks["outer_two_lines"])
        if ply == 19:
            c["observed_20"] = 1
            c["empty_corners_20"] = 1 - c["entered_corner"]

    def observe(self, before, after, result=None):
        player = before.to_play
        action = after.last_move
        if before.size == 19:
            self._opening(before.move_number, action, result)
        c = self.counts[player]
        c["moves"] += 1
        c["after_pass"] += int(self.passed)
        if action == before.size**2:
            self.passed = True
        atari = after.last_move_atari()
        c["ataris"] += int(atari)
        c["repeat_atari"] += int(atari and self.atari_run[player] > 0)
        self.atari_run[player] = self.atari_run[player] + 1 if atari else 0
        captures = before.capture_actions()
        if not captures:
            return
        taken = action in captures
        c["opportunities"] += 1
        if taken:
            stones = before.cells.count(-player) - after.cells.count(-player)
            c["captures"] += 1
            c["stones"] += stones
            if stones >= 3:
                self.counts[-player]["lost_group"] = 1
        if result is None or result.get("proven_pass"):
            return
        c["searched"] += 1
        c["chosen"] += int(taken)
        c["prior"] += sum(result["base_priors"][a] for a in captures)
        c["visits"] += sum(result["policy"][a] for a in captures)
        if result["win_value"] >= .8:
            c["ahead"] += 1
            c["ahead_taken"] += int(taken)
        # Measure coverage of legal non-capturing board moves, excluding pass.
        visits = np.asarray(result["visits"][:-1])
        c["alternatives"] += sum(before.legal_mask()[:-1]) - len(captures)
        c["explored"] += int(np.count_nonzero(visits)) - int(np.count_nonzero(visits[captures]))

    def finish(self, winner, player=None):
        totals = Counter()
        for side in (1, -1) if player is None else (player,):
            row = self.counts[side]
            totals.update(row)
            if row["lost_group"] and winner is not None:
                totals["loss_cases"] += 1
                totals["wins_after_loss"] += int(winner == side)
        return dict(totals)


def summarize(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    opportunities, searched = total["opportunities"], total["searched"]
    opening = {}
    if total["opening_games"]:
        games, searches = total["opening_games"], total["opening_searches"]
        opening.update(opening_games=games, opening_searches=searches,
                       opening_first_corner_move=ratio(total["first_corner_move"], total["entered_corner"]),
                       opening_entered_games=total["entered_corner"],
                       opening_observed_20=total["observed_20"],
                       opening_empty_corners_20=ratio(total["empty_corners_20"], total["observed_20"]),
                       opening_outer_two_lines_rate=ratio(total["outer_moves"], total["opening_moves"]),
                       opening_search_depth=ratio(total["opening_depth"], searches),
                       opening_corner_visits=ratio(total["opening_corner_visits"], searches))
        for name in geometry()[1]:
            field = "first_outer_two_lines" if name == "outer_two_lines" else name
            opening[f"opening_{field}_rate"] = total["first_" + name] / games
            for stage in ("prior", "visit", "policy"):
                key = f"opening_{name}_{stage}"
                opening[key] = ratio(total[key], searches)
        for stage in ("prior", "visit", "policy"):
            key = f"opening_{stage}_entropy"
            opening[key] = ratio(total[key], searches)
    return dict(
        **opening, games=len(rows), moves=total["moves"], opportunities=opportunities,
        captures=total["captures"], captured_stones=total["stones"],
        stones_per_game=ratio(total["stones"], len(rows)),
        captures_per_100=ratio(100 * total["captures"], total["moves"]),
        capture_rate=ratio(total["captures"], opportunities),
        decline_rate=ratio(opportunities - total["captures"], opportunities),
        searched_opportunities=searched,
        capture_prior=ratio(total["prior"], searched),
        capture_visit_share=ratio(total["visits"], searched),
        capture_choice_rate=ratio(total["chosen"], searched),
        noncapture_coverage=ratio(total["explored"], total["alternatives"]),
        ahead_opportunities=total["ahead"],
        ahead_capture_rate=ratio(total["ahead_taken"], total["ahead"]),
        repeat_atari_rate=ratio(total["repeat_atari"], total["ataris"]),
        moves_after_first_pass=ratio(total["after_pass"], len(rows)),
        large_loss_cases=total["loss_cases"],
        win_rate_after_large_loss=ratio(total["wins_after_loss"], total["loss_cases"]),
    )


def write_selfplay_style(root, index, paths):
    """Use persisted metadata so a restart includes previously completed games once."""
    games = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            meta = json.loads(str(shard["metadata"]))
        if "style" in meta:
            games.append(dict(game=meta["game_id"], branch=bool(meta.get("fork_parent")),
                              model=meta["model_version"], counts=meta["style"],
                              opening_kind=meta.get("opening_kind"), prefix_moves=meta.get("prefix_moves", 0)))
    summary = {"main": summarize([g["counts"] for g in games if not g["branch"] and not g["opening_kind"]]),
               "prefixes": summarize([g["counts"] for g in games if g["opening_kind"]]),
               "prefix_kinds": dict(Counter(g["opening_kind"] for g in games if g["opening_kind"])),
               "branches": summarize([g["counts"] for g in games if g["branch"]]),
               "missing_games": len(paths) - len(games)}
    path = Path(root) / f"style-{index:04d}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(iteration=index, summary=summary, games=games),
                              allow_nan=False, indent=2))
    tmp.replace(path)
    return summary
