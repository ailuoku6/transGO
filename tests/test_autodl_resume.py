import json

import pytest

from scripts import run_autodl_transfer as resume
from transformer_go.config import load_config
from transformer_go.sgf import dumps


def saved_game(directory, number=1):
    metadata = {"game": number, "game_seed": 456, "candidate_color": "white",
                "outcome": "loss", "forced_scored": False,
                "play_settings": {"inference_backend": "coreml"}}
    path = directory / f"game-{number:04d}.sgf"
    path.write_text(dumps(3, 7.5, [0, 9, 8], score=2.5,
                          comment=json.dumps(metadata), move_comments=["a", "pass", "c"]))
    return path


def test_recovery_reconstructs_result_and_preserves_original_backend_record(tmp_path):
    source = saved_game(tmp_path)
    game = resume.read_prefix(tmp_path)[(-1, 456)]
    assert game["actions"] == [0, 9, 8]
    assert game["move_comments"] == ["a", "pass", "c"]
    assert game["moves"] == 3 and game["score"] == 2.5
    assert game["outcome"] == "loss" and game["forced_scored"] is False
    recorder = resume.PreservingRecorder(tmp_path / "resumed", load_config("configs/smoke.yaml"),
                                         {"inference_backend": "torch"}, 42, .05, "candidate", "best")
    result = recorder.save(game, 1, -1, 456)
    from pathlib import Path
    assert Path(result["sgf_path"]).read_bytes() == source.read_bytes()


def test_recovery_rejects_missing_counted_games(tmp_path):
    saved_game(tmp_path, number=2)
    with pytest.raises(ValueError, match="contiguous counted prefix"):
        resume.read_prefix(tmp_path)


def test_cached_games_skip_search_but_missing_games_run_it(tmp_path, monkeypatch):
    saved_game(tmp_path)
    monkeypatch.setenv("TRANSFORMER_GO_RESUME_PREFIX", str(tmp_path))
    monkeypatch.setattr(resume, "_CACHE", None)
    calls = []

    def real(*args):
        calls.append(args)
        return {"new": True}

    monkeypatch.setattr(resume, "_REAL_GAME", real)
    assert resume.cached_or_real_game(-1, 456, .05, 1600)["outcome"] == "loss"
    assert calls == []
    assert resume.cached_or_real_game(1, 789, .05, 1600) == {"new": True}
    assert calls == [(1, 789, .05, 1600, None)]


def test_completed_selfplay_is_reused_once_and_later_rounds_compute(tmp_path, monkeypatch):
    manifest = tmp_path / 'resume.json'
    manifest.write_text(json.dumps({'new_seed_block': 1000, 'paths': ['existing.npz']}))
    monkeypatch.setenv('TRANSFORMER_GO_SELFPLAY_RESUME', str(manifest))
    monkeypatch.setattr(resume, '_SELFPLAY_MANIFEST', None)
    calls = []
    monkeypatch.setattr(resume, '_REAL_ACTOR', lambda *args: calls.append(args) or (['new.npz'], []))
    assert resume.cached_or_real_actor('replay', 1000)[0] == ['existing.npz']
    assert calls == []
    assert resume.cached_or_real_actor('replay', 1000 + resume.MAX_ATTEMPTS_PER_GAME)[0] == ['new.npz']
    monkeypatch.delenv('TRANSFORMER_GO_SELFPLAY_RESUME')
    assert resume.cached_or_real_actor('replay', 2000)[0] == ['new.npz']
    assert len(calls) == 2


def test_selfplay_resume_validates_provenance_and_keeps_prior_resumed_shards(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from transformer_go.checkpoint import model_version
    from transformer_go.exploration import exploration_settings
    from transformer_go.pipeline import selfplay_iteration_seed
    config = load_config('configs/transfer-19x19.yaml')
    args = SimpleNamespace(games=64, min_moves=180, score_utility=.05)
    (tmp_path / 'iteration-0024.json').write_text('{}')
    (tmp_path / 'best.pt').write_bytes(b'unchanged weights')
    directory = tmp_path / 'replay'
    directory.mkdir()
    first = selfplay_iteration_seed(config.seed, 25)
    meta = {'source': 'selfplay', 'board_size': 19, 'komi': config.komi, 'rules': config.rules,
            'seed': first + 50, 'model_version': model_version(tmp_path / 'best.pt'),
            'search': config.to_dict()['search'], 'min_moves': 180, 'score_utility': .05,
            'exploration': exploration_settings(config, 'katago')}

    def save(name, data):
        path = directory / name
        np.savez(path, metadata=np.asarray(json.dumps(data)))
        path.with_suffix('.sgf').write_text('original SGF bytes')

    save('original.npz', meta)
    recovery = resume.prepare_selfplay_reuse(tmp_path, config, args)
    assert recovery['paths'] == [str((directory / 'original.npz').resolve())]
    recovery['new_seed_block'] = first + 1000
    (tmp_path / '.autodl-selfplay-resume.json').write_text(json.dumps(recovery))
    save('later.npz', {**meta, 'seed': first + 1000 + resume.MAX_ATTEMPTS_PER_GAME})
    assert len(resume.prepare_selfplay_reuse(tmp_path, config, args)['paths']) == 2
    save('later.npz', {**meta, 'seed': first + 1000 + resume.MAX_ATTEMPTS_PER_GAME, 'min_moves': 0})
    with pytest.raises(ValueError, match='metadata differs'):
        resume.prepare_selfplay_reuse(tmp_path, config, args)


@pytest.mark.parametrize("already_copied", [False, True])
def test_recover_trained_round_with_no_match_then_resume_scheduled_eval(tmp_path, already_copied):
    import csv
    from types import SimpleNamespace
    import torch
    from transformer_go.pipeline import run_pipeline
    from transformer_go.checkpoint import model_version

    config = load_config("configs/smoke.yaml")
    config.device = "cpu"
    args = SimpleNamespace(eval_every=2, eval_games=2, selfplay_workers=2, eval_workers=2,
                           games=1, steps=1, batch_size=8, wait_ms=0, min_moves=0,
                           score_utility=.05, required_candidate_win_prop=0)
    run_pipeline(config, torch.device("cpu"), tmp_path, selfplay_games=1, train_steps=1,
                 eval_every=2, eval_games=2, report=lambda _: None)
    first = tmp_path / "iteration-0001.json"
    first.unlink()
    base = model_version(tmp_path / "best.pt")
    if not already_copied:
        # Interrupted between training summary creation and publication of the learner.
        resume.atomic_copy(tmp_path / "best.pt", tmp_path / "learner.pt")
        (tmp_path / "training-loss.csv").unlink()
    resume.recover_pending(tmp_path, config, args)
    skipped = json.loads(first.read_text())
    assert skipped["evaluation"] is None and skipped["evaluation_status"] == "skipped"
    assert not skipped["promoted"] and skipped["best_sha256"] == base
    assert model_version(tmp_path / "learner.pt") == skipped["candidate_sha256"]
    assert not (tmp_path / "evaluation").exists()
    with (tmp_path / "training-loss.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 1
    if already_copied:
        # A scheduled match interrupted before its first counted SGF starts from an empty prefix.
        run_pipeline(config, torch.device("cpu"), tmp_path, selfplay_games=1, train_steps=1,
                     eval_every=3, eval_games=2, report=lambda _: None)
        second = tmp_path / "iteration-0002.json"
        second.unlink()
        resume.recover_pending(tmp_path, config, args)
        evaluated = json.loads(second.read_text())
        assert evaluated["evaluation_status"] == "completed" and evaluated["promoted"]
        assert evaluated["evaluation"]["played"] > 0
        assert evaluated["training"]["end_step"] == 2
