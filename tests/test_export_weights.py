import json

import pytest
import torch

from scripts.export_weights import export_weights
from transformer_go.checkpoint import load_checkpoint, model_version, save_checkpoint
from transformer_go.config import load_config
from transformer_go.model import PolicyValueNet


def make_source(tmp_path):
    config = load_config("configs/smoke.yaml")
    model = PolicyValueNet(config.model)
    # Populate real AdamW moments, so stripping training state is exercised.
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 21, 3, 3))["value_logits"].sum().backward()
    optimizer.step()
    source = tmp_path / "best.pt"
    save_checkpoint(source, model, config, step=42, optimizer=optimizer)
    return source, model, config


def test_export_preserves_predictions_and_provenance(tmp_path):
    source, original, config = make_source(tmp_path)
    source_hash = model_version(source)
    output = tmp_path / "release"
    manifest = export_weights(source, output, board_size=3)
    restored, saved, payload = load_checkpoint(output / "model.pt", torch.device("cpu"), selfplay_only=True)
    assert model_version(source) == source_hash == manifest["source"]["sha256"]
    assert model_version(output / "model.pt") == manifest["sha256"]
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert load_config(output / "config.yaml").to_dict() == saved.to_dict() == config.to_dict()
    assert payload["step"] == 42
    assert not {"optimizer", "numpy_rng", "torch_rng"} & payload.keys()
    assert (output / "model.pt").stat().st_size < source.stat().st_size
    original.eval()
    restored.eval()
    with torch.inference_mode():
        features = torch.randn(2, 21, 3, 3)
        expected, actual = original(features), restored(features)
    assert all(torch.equal(value, actual[key]) for key, value in expected.items())
    for line in (output / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert model_version(output / name) == digest
    with pytest.raises(FileExistsError):
        export_weights(source, output, board_size=3)


@pytest.mark.parametrize("invalid", ["board_size", "origin", "nonfinite", "evaluation"])
def test_export_rejects_invalid_release(tmp_path, invalid):
    source, _, _ = make_source(tmp_path)
    output = tmp_path / "invalid"
    kwargs = {"board_size": 3}
    if invalid == "board_size":
        kwargs["board_size"] = 9
    elif invalid == "evaluation":
        report = tmp_path / "iteration.json"
        report.write_text(json.dumps({"promoted": True, "candidate_sha256": "wrong"}))
        kwargs["evaluation"] = report
    else:
        payload = torch.load(source, weights_only=True)
        if invalid == "origin":
            payload.pop("training_origin")
        else:
            payload["model"]["pass_token"].fill_(float("nan"))
        torch.save(payload, source)
    with pytest.raises(ValueError):
        export_weights(source, output, **kwargs)
    assert not output.exists()
