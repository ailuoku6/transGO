import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from transformer_go.config import Config, SearchConfig
from transformer_go.gtp import GTP, to_action

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ogs_launcher", ROOT / "scripts/ogs.py")
ogs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ogs)


@pytest.mark.parametrize("rules", ["chinese-ogs", "japanese", "korean", "aga", "ing", "new-zealand"])
def test_rules_survive_komi_and_clear_board(rules):
    engine = GTP(Config(), None, board_size=9)
    engine.execute("kata-set-rules", [rules])
    expected = engine.board.rules
    engine.execute("komi", ["6.5"])
    engine.execute("clear_board", [])
    engine.execute("boardsize", ["9"])
    assert engine.board.rules == expected
    engine.execute("play", ["black", "E5"])
    with pytest.raises(ValueError, match="before playing"):
        engine.execute("kata-set-rules", ["chinese-ogs"])
    with pytest.raises(ValueError, match="boardsize 9"):
        engine.execute("boardsize", ["19"])
    assert engine.board.move_number == 1


def test_byoyomi_periods_are_not_stones_and_clocks_reset():
    engine = GTP(Config(), None, max_move_time=10)
    engine.execute("kgs-time_settings", ["byoyomi", "0", "30", "5"])
    engine.execute("time_left", ["black", "20", "5"])
    assert engine.move_budget(1) == 10  # Five periods, not five stones in twenty seconds.
    engine.execute("time_left", ["white", "1", "1"])
    assert engine.move_budget(-1) == 0
    with pytest.raises(ValueError):
        engine.execute("time_left", ["white", "nan", "1"])
    engine.execute("clear_board", [])
    assert engine.move_budget(-1) == 10
    engine.execute("time_settings", ["0", "30", "5"])
    engine.execute("time_left", ["black", "20", "5"])
    assert engine.move_budget(1) == pytest.approx(3.2)  # Canadian: five stones.
    engine.execute("kgs-time_settings", ["absolute", "600"])
    assert engine.move_budget(1) == pytest.approx(600 / 81 * .8)
    engine.execute("kgs-time_settings", ["none"])
    assert engine.move_budget(1) == 10


def test_no_time_returns_legal_move_without_inference():
    engine = GTP(Config(), None, max_move_time=5)
    engine.execute("time_settings", ["0", "30", "1"])
    engine.execute("time_left", ["black", "0", "1"])
    before = engine.board
    move = engine.execute("genmove", ["black"])
    assert before.legal(to_action(move, 9))
    assert engine.board.move_number == 1


def test_timed_search_stops_with_best_completed_batch(monkeypatch):
    elapsed = [0.0]
    monkeypatch.setattr("transformer_go.gtp.time.monotonic", lambda: elapsed[0])
    calls = []

    def evaluator(boards):
        elapsed[0] += .2
        calls.append(len(boards))
        return (np.ones((len(boards), 82), np.float32), np.zeros(len(boards), np.float32))

    config = Config(search=SearchConfig(simulations=200, batch_size=16))
    engine = GTP(config, evaluator, max_move_time=.6)
    before = engine.board
    move = engine.execute("genmove", ["black"])
    assert before.legal(to_action(move, 9))
    assert sum(calls) < 200
    assert config.search.simulations == 200


def settings_file(tmp_path):
    settings = json.loads((ROOT / "integrations/ogs/ogs.example.json").read_text())
    config, checkpoint = tmp_path / "config.yaml", tmp_path / "model.pt"
    config.touch(); checkpoint.touch()
    settings.update(config=str(config), checkpoint=str(checkpoint))
    path = tmp_path / "ogs.json"
    ogs.private_json(path, settings)
    return path


def test_settings_private_and_offline_does_not_print_key(tmp_path, monkeypatch, capsys):
    path = settings_file(tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        ogs.private_json(path, {})
    integration = tmp_path / "integration"
    (integration / "node_modules/gtp2ogs").mkdir(parents=True)
    shutil.copyfile(ogs.INTEGRATION / "ogs.example.json", integration / "ogs.example.json")
    monkeypatch.setattr(ogs, "INTEGRATION", integration)
    monkeypatch.setattr(ogs.shutil, "which", lambda _: "node")
    monkeypatch.setenv("OGS_API_KEY", "DO_NOT_PRINT_THIS_KEY")
    settings = ogs.read_settings(path)
    assert settings["apikey"] == "DO_NOT_PRINT_THIS_KEY"
    assert "OGS_API_KEY" not in ogs.clean_env()
    monkeypatch.setattr(sys, "argv", ["ogs.py", "--config", str(path), "--dry-run"])
    calls = []
    monkeypatch.setattr(ogs.subprocess, "run", lambda *a, **k: calls.append((a, k)))
    ogs.main()
    assert "DO_NOT_PRINT_THIS_KEY" not in capsys.readouterr().out
    assert calls[0][1]["env"].get("OGS_API_KEY") is None


@pytest.mark.parametrize("field,value", [("max_move_time", float("nan")), ("max_move_time", 30),
                                        ("simulations", 0), ("allow_ranked", "false"),
                                        ("server", "https://example.com")])
def test_invalid_settings_fail_locally(tmp_path, field, value):
    path = settings_file(tmp_path)
    settings = json.loads(path.read_text())
    settings[field] = value
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        ogs.read_settings(path)


def test_bridge_uses_real_gtp_engine_offline(tmp_path):
    node = shutil.which("node")
    if not node or not (ROOT / "integrations/ogs/node_modules/gtp2ogs").is_dir():
        pytest.skip("install pinned bridge using npm ci --ignore-scripts --prefix integrations/ogs")
    from transformer_go.checkpoint import save_checkpoint
    from transformer_go.config import load_config
    from transformer_go.model import PolicyValueNet

    config = load_config(ROOT / "configs/smoke.yaml")
    config.board_size = 9
    config.device = "cpu"
    checkpoint = tmp_path / "smoke.pt"
    save_checkpoint(checkpoint, PolicyValueNet(config.model), config)
    settings = ogs.read_settings(settings_file(tmp_path))
    settings.update(checkpoint=str(checkpoint), simulations=8, apikey="OFFLINE_CHECK")
    command = ogs.engine_command(settings)
    ogs.check_engine(command)
    bridge = ogs.bridge_config(settings, command)
    path = tmp_path / "bridge.json"
    ogs.private_json(path, bridge)
    result = subprocess.run([node, str(ROOT / "integrations/ogs/check.cjs"), "--config", str(path)],
                            cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OGS bridge roundtrip passed" in result.stdout
