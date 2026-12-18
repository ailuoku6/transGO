import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from scripts.run_autodl_transfer import compatible_search
from scripts.style_report import report
from transformer_go._native import Board
from transformer_go.config import Config, SearchConfig, TrainConfig
from transformer_go.data import read_shard
from transformer_go.evaluate import _play_settings, evaluate
from transformer_go.opening import geometry, random_opening
from transformer_go.search import search, SearchSession
from transformer_go.selfplay import generate, fork_opening
from transformer_go.sgf import parse
from transformer_go.style import GameStyle, summarize, write_selfplay_style


def uniform(boards):
    return np.ones((len(boards), 362), np.float32), np.zeros(len(boards), np.float32)


def pass_later(boards):
    p, v = uniform(boards)
    for b, row in zip(boards, p):
        if b.move_number:
            row[:-1] = 0
    return p, v


def config(**kwargs):
    return Config(board_size=19, search=SearchConfig(opening_halving=True, simulations=400, **kwargs),
                  train=TrainConfig(monitor_style=True))


@pytest.mark.parametrize("budget", [55, 64, 100, 110, 124, 200, 400, 401])
def test_orbit_coverage_and_budget(budget):
    cfg = SearchConfig(simulations=budget, opening_halving=True)
    groups, masks = geometry()
    assert len(groups) == 55 and sorted(sum(groups, [])) == list(range(361))
    assert len(masks["corner"]) == 100 and len(masks["center"]) == 81
    session = SearchSession()
    board = Board(19)
    result = search(board, uniform, cfg, seed=7, session=session, noise=True, policy_correction=True)
    visits = np.array(result["visits"])
    assert sum(visits) == result["new_simulations"] == budget
    assert visits[-1] == 0 and all(np.count_nonzero(visits[g]) == 1 for g in groups)
    assert all(not p or v for p, v in zip(result["decision_policy"], visits))
    assert sum(result["decision_policy"]) == pytest.approx(1.)
    # All Q and clean priors are identical. Round survival and noise cannot
    # manufacture a preferred training action.
    np.testing.assert_allclose(result["selection_policy"][:-1], 1/361)
    assert result["selection_policy"][-1] == 0
    if budget == 400:
        assert result["opening_rounds"] == [(55,110),(27,81),(13,65),(6,72),(3,72)]
        assert visits[masks["corner"]].sum() >= 30
        chosen = int(np.argmax(result["decision_policy"]))
        assert session.advance(chosen)
        second = search(board.play(chosen), uniform, cfg, session=session)
        assert "opening_rounds" not in second
        assert second["reused_simulations"] == visits[chosen] - 1


def test_value_can_overcome_prior_and_nonempty_setup_is_not_collapsed():
    stars = geometry()[1]["star"]
    def evaluator(boards):
        p, v = uniform(boards)
        p[:, stars] = 1e-6
        for i, board in enumerate(boards):
            if any(board.cells[a] == 1 for a in stars):
                v[i] = board.to_play * .9
        return p, v
    cfg = config().search
    result = search(Board(19), evaluator, cfg)
    assert int(np.argmax(result["decision_policy"])) in stars
    np.testing.assert_allclose(np.array(result["selection_policy"])[stars], .25)
    setup = Board.from_position(19, 7.5, [1]+[0]*360)
    assert "opening_rounds" not in search(setup, uniform, cfg)
    assert "opening_rounds" not in search(Board(19), uniform, replace(cfg, simulations=54))


def test_prefix_seed_partition_and_diversity():
    cfg = config(random_opening_probability=.1, fork_probability=.2)
    kinds = Counter()
    for seed in range(3000):
        moves, kind = random_opening(cfg, seed)
        if not moves:
            continue
        assert np.random.default_rng([seed, 7129]).random() >= .2
        assert (moves, kind) == random_opening(cfg, seed)
        assert 1 <= len(moves) <= 4
        regions = {k for k in ("corner", "side", "center") if set(moves) & set(geometry()[1][k])}
        assert len(regions) >= 2 if kind == "mixed" else regions == {kind}
        kinds[kind] += 1
    assert set(kinds) == {"corner", "side", "center", "mixed"}
    assert 230 < sum(kinds.values()) < 370
    with pytest.raises(ValueError):
        config(random_opening_probability=.9, fork_probability=.2)


def test_prefix_excluded_from_supervision_forks_and_free_openings(tmp_path, capsys):
    cfg = config(random_opening_probability=1.)
    paths = generate(cfg, pass_later, tmp_path, seed=1000000, report=lambda _: None, min_moves=9)
    data, meta = read_shard(paths[0])
    n = meta["prefix_moves"]
    assert 1 <= n <= 4 and meta["opening_kind"]
    assert len(parse(paths[0].with_suffix(".sgf").read_text())) == n + len(data["value"]) + 1
    assert round(data["features"][0,20,0,0] * 361) == n
    assert "opening_games" not in meta["style"]
    assert fork_opening(config(fork_probability=1.), tmp_path, 2000000) == ([], None)
    cfg = config(fast_probability=.999, fast_visits=8)
    paths += generate(cfg, pass_later, tmp_path, seed=2000000, report=lambda _: None)
    data, meta = read_shard(paths[1])
    assert data["policy_weight"][0] == 1 and meta["style"]["opening_corner_visits"] >= 30
    summary = write_selfplay_style(tmp_path, 1, paths)
    assert summary["main"]["opening_games"] == summary["prefixes"]["games"] == 1
    assert summary["main"]["opening_policy_entropy"] > 0
    assert summary["main"]["opening_empty_corners_20"] is None
    assert summary == write_selfplay_style(tmp_path, 1, paths)
    report(tmp_path)
    assert "首进角" in capsys.readouterr().out


def test_layout_metrics_and_gatekeeper_black_only():
    games = []
    for start in (60,180):
        style = GameStyle()
        board = Board(19)
        for a in [start, *range(100,119)]:
            after = board.play(a)
            style.observe(board, after)
            board = after
        games.append(style.finish(1))
    totals = summarize(games)
    assert totals["opening_first_corner_move"] == 1
    assert totals["opening_empty_corners_20"] == .5
    assert totals["opening_corner_rate"] == totals["opening_center_rate"] == totals["opening_star_rate"] == .5
    assert totals["opening_outer_two_lines_rate"] == 4 / 20
    cfg = config(random_opening_probability=1.)
    ev = evaluate(cfg, pass_later, pass_later, games=2, report=lambda _: None)
    assert sum(ev["style"][k].get("opening_games",0) for k in ("candidate","baseline")) == 2
    json.dumps(ev, allow_nan=False)


def test_recovery_treats_pre_opening_sgfs_as_disabled():
    cfg = Config(board_size=19)
    legacy = _play_settings(cfg, 1600)
    del legacy["search_options"]["opening_halving"], legacy["search_options"]["random_opening_probability"]
    assert compatible_search(legacy, cfg, 0.)
    cfg.search.opening_halving = True
    assert not compatible_search(legacy, cfg, 0.)
