from dataclasses import replace
import json

import pytest
import torch
import yaml

from scripts.initialize_transfer import initialize_transfer
from transformer_go.checkpoint import load_checkpoint, model_version, save_checkpoint
from transformer_go.config import load_config
from transformer_go.model import PolicyValueNet
from transformer_go.pipeline import run_pipeline


def make_source(tmp_path):
    config = load_config("configs/smoke.yaml")
    model = PolicyValueNet(config.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    source = tmp_path / "source.pt"
    save_checkpoint(source, model, config, step=123, optimizer=optimizer)
    target = replace(config, board_size=5, komi=0.5)
    config_path = tmp_path / "target.yaml"
    config_path.write_text(yaml.safe_dump(target.to_dict()))
    return source, model, target, config_path


def test_transfer_preserves_weights_resets_state_and_trains(tmp_path):
    source, original, config, config_path = make_source(tmp_path)
    source_hash = model_version(source)
    output = tmp_path / "transfer"
    manifest = initialize_transfer(source, config_path, output)
    assert model_version(source) == source_hash == manifest["source_sha256"]
    assert manifest["source_step"] == 123
    assert manifest["source_board_size"] == 3
    assert json.loads((output / "initialization.json").read_text()) == manifest
    assert load_config(output / "config.yaml").to_dict() == config.to_dict()
    initial_hash = manifest["initial_sha256"]
    for name in ("best.pt", "learner.pt", "initial.pt"):
        restored, saved, payload = load_checkpoint(output / name, torch.device("cpu"), selfplay_only=True)
        assert saved.to_dict() == config.to_dict()
        assert payload["step"] == 0
        assert payload["optimizer"] is None
        assert payload["numpy_rng"] is None
        assert model_version(output / name) == initial_hash
        for key, value in original.state_dict().items():
            assert torch.equal(value, restored.state_dict()[key])
    assert not (output / "replay").exists()
    run_pipeline(config, torch.device("cpu"), output, iterations=1, selfplay_games=1,
                 train_steps=1, eval_games=2, report=lambda _: None)
    assert load_checkpoint(output / "learner.pt", torch.device("cpu"))[2]["step"] == 1
    assert model_version(output / "initial.pt") == initial_hash


def test_transfer_refuses_existing_run(tmp_path):
    source, _, _, config_path = make_source(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "best.pt"
    marker.write_bytes(b"keep this run")
    with pytest.raises(FileExistsError, match="new directory"):
        initialize_transfer(source, config_path, output)
    assert marker.read_bytes() == b"keep this run"


@pytest.mark.parametrize("invalid", ["origin", "architecture"])
def test_transfer_rejects_invalid_source_before_creating_run(tmp_path, invalid):
    source, _, config, config_path = make_source(tmp_path)
    if invalid == "origin":
        payload = torch.load(source, weights_only=True)
        payload.pop("training_origin")
        torch.save(payload, source)
    else:
        config.model.window += 2
        config_path.write_text(yaml.safe_dump(config.to_dict()))
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        initialize_transfer(source, config_path, output)
    assert not output.exists()
