import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from transformer_go._native import Board, tactical_features
from transformer_go.config import load_config
from transformer_go.coreml import ExportNetwork, OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork
from transformer_go.data import read_shard, ReplayWindow
from transformer_go.model import PolicyValueNet
from transformer_go.pipeline import run_pipeline
from transformer_go.search import Evaluator, search
from transformer_go.selfplay import play_game
from transformer_go.sgf import parse
from transformer_go.style import GameStyle, summarize, write_selfplay_style
from transformer_go.validation import features_for


@pytest.mark.parametrize("side", [1, -1])
def test_move_hints_are_disabled_but_ladders_and_liberties_survive(side):
    def position(n, own, opponents):
        cells = [side if i in own else -side if i in opponents else 0 for i in range(n*n)]
        return Board.from_position(n, .5, cells, to_play=side)

    ko = position(5, [1, 5, 11], [6, 2, 8, 12])
    assert 7 in ko.capture_actions() and 6 not in ko.play(7).capture_actions()
    ladder = position(7, [1, 7, 14], [8])
    for board in [ko, ladder]:
        x = board.features()[None]
        full = tactical_features(x)
        masked = tactical_features(x, move_hints=False)
        assert full[:, [27, 28, 30]].any()
        full[:, [27, 28, 30]] = 0
        np.testing.assert_array_equal(masked, full)
    assert masked[0, 29].any() and masked[0, 25].any()


def test_direct_model_and_export_do_not_use_hint_planes():
    cfg = load_config("configs/smoke.yaml")
    net = PolicyValueNet(replace(cfg.model, channels=31, move_hints=False)).eval()
    x = torch.randn(2, 31, 3, 3, requires_grad=True)
    clean = x.detach().clone()
    clean[:, [27, 28, 30]] = 0
    expected = net(clean)
    for cls in (ExportNetwork, ChannelFirstNetwork):
        for key, value in zip(OUTPUT_NAMES, cls(net, 3, 2)(x)):
            torch.testing.assert_close(value, expected[key], atol=1e-5, rtol=1e-5)
    net(x)["value_logits"].sum().backward()
    assert not x.grad[:, [27, 28, 30]].any()
    assert x.grad[:, 29].abs().sum() > 0


def test_style_counts_and_noise():
    cfg = load_config("configs/smoke.yaml")
    b = Board(3).play(1).play(0)
    ev = Evaluator(PolicyValueNet(cfg.model), "cpu")
    plain = search(b, ev, cfg.search)
    noisy = search(b, ev, cfg.search, noise=True)
    assert noisy["base_priors"] == plain["root_priors"]
    assert noisy["base_priors"] != noisy["root_priors"]
    assert b.capture_actions() == [3]
    monitor = GameStyle()
    monitor.observe(b, b.play(3), noisy)
    row = summarize([monitor.finish(1)])
    assert row["capture_prior"] == plain["root_priors"][3]
    assert row["capture_visit_share"] == noisy["visits"][3] / noisy["simulations"]
    assert row["captured_stones"] == row["captures"] == row["capture_rate"] == 1
    assert summarize([])["capture_rate"] is None
    monitor = GameStyle()
    monitor.observe(b, b.play(9), {"proven_pass": True})
    row = summarize([monitor.finish(1)])
    assert row["decline_rate"] == 1 and row["capture_prior"] is None


def test_style_is_observational_and_survives_recovery(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.device = "cpu"
    cfg.model = replace(cfg.model, channels=31, move_hints=False)
    ev = Evaluator(PolicyValueNet(cfg.model), "cpu")
    a = play_game(cfg, ev, 19)
    cfg.train.monitor_style = True
    b = play_game(cfg, ev, 19)
    assert a[2] == b[2] and "style" not in a[1]
    for key in a[0]:
        np.testing.assert_array_equal(a[0][key], b[0][key])
    run_pipeline(cfg, torch.device("cpu"), tmp_path, selfplay_games=2, train_steps=1,
                 eval_games=2, selfplay_workers=2, eval_workers=2, report=lambda _: None)
    record = json.loads((tmp_path / "iteration-0001.json").read_text())
    assert record["style"]["main"]["games"] == 2
    for key in ("baseline", "candidate"):
        assert record["evaluation"]["style"][key]["games"] == record["evaluation"]["played"]
    game = next((tmp_path / "evaluation").rglob("game-0001.sgf"))
    assert "style" in json.loads(parse(game.read_text())[0]["C"][0])
    paths = sorted((tmp_path / "replay").glob("*.npz"))
    restored = write_selfplay_style(tmp_path, 2, paths)
    assert restored == record["style"]
    data, meta = read_shard(paths[0])
    assert meta["style"]["moves"] == len(data["value"])
    window = ReplayWindow([data])
    window.configure_training(cfg)
    x = window.sample(np.random.default_rng(1), 4)["features"]
    np.testing.assert_array_equal(x, features_for(ev.model, x[:, :21]))
    assert not x[:, [27, 28, 30]].any()
