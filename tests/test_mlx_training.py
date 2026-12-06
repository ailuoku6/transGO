"""Production learner migration and resume contracts; MLX hardware is opt-in."""
from copy import deepcopy
import json
import os

import numpy as np
import pytest
import torch

from transformer_go.checkpoint import load_checkpoint, save_checkpoint
from transformer_go.config import load_config, TrainConfig, training_configs_match
from transformer_go.data import write_shard
from transformer_go.model import PolicyValueNet
from transformer_go.train import train

mlx_test = pytest.mark.skipif(os.environ.get('TRANSFORMER_GO_TEST_MLX') != '1', reason='optional MLX runtime')


def test_training_backend_switch_is_only_config_exception():
    old = load_config('configs/smoke.yaml')
    new = deepcopy(old)
    new.train.backend = 'mlx'
    assert training_configs_match(old, new)
    new.train.lr *= 2
    assert not training_configs_match(old, new)
    with pytest.raises(ValueError, match='backend'):
        TrainConfig(backend='invalid')


def setup_replay(tmp_path):
    from transformer_go._native import Board
    config = load_config('configs/smoke.yaml')
    config.device = 'cpu'
    board = Board(3, .5)
    legal = np.asarray(board.legal_mask())[None]
    data = {'features': board.features()[None], 'legal': legal,
            'policy': legal.astype(np.float32) / legal.sum(), 'value': np.array([2]),
            'score': np.array([.2], np.float32), 'ownership': np.ones((1, 3, 3), np.int64),
            'moves_left': np.array([.5], np.float32), 'aux_mask': np.ones(1, np.float32)}
    write_shard(tmp_path/'replay', data, {'source': 'selfplay', 'board_size': 3})
    return config


@mlx_test
def test_mlx_resume_matches_continuous_and_exports_portable_checkpoint(tmp_path):
    config = setup_replay(tmp_path)
    config.train.backend = 'mlx'
    torch.manual_seed(10)
    base = PolicyValueNet(config.model)
    continuous, split = deepcopy(base), deepcopy(base)
    train(config, continuous, torch.device('cpu'), tmp_path/'replay', tmp_path/'continuous.pt', 3, report=lambda _: None)
    train(config, split, torch.device('cpu'), tmp_path/'replay', tmp_path/'split.pt', 2, report=lambda _: None)
    restored, saved, payload = load_checkpoint(tmp_path/'split.pt', torch.device('cpu'), selfplay_only=True)
    assert saved.train.backend == 'mlx'
    metrics = train(config, restored, torch.device('cpu'), tmp_path/'replay', tmp_path/'resumed.pt', 1, payload, lambda _: None)
    assert metrics['device'] == 'mlx-cpu' and metrics['summary']['training_backend'] == 'mlx'
    for name, expected in continuous.state_dict().items():
        torch.testing.assert_close(expected, restored.state_dict()[name], rtol=0, atol=0)
    _, _, whole = load_checkpoint(tmp_path/'continuous.pt', torch.device('cpu'))
    _, _, resumed = load_checkpoint(tmp_path/'resumed.pt', torch.device('cpu'))
    assert resumed['numpy_rng'] == whole['numpy_rng']
    for key, state in whole['optimizer']['state'].items():
        for field, value in state.items():
            torch.testing.assert_close(value, resumed['optimizer']['state'][key][field], rtol=0, atol=0)
    config.train.backend = 'torch'
    train(config, restored, torch.device('cpu'), tmp_path/'replay', tmp_path/'back.pt', 1, resumed, lambda _: None)
    _, _, back = load_checkpoint(tmp_path/'back.pt', torch.device('cpu'))
    assert back['step'] == 4
    assert all(float(s['step']) == 4 for s in back['optimizer']['state'].values())


@mlx_test
def test_torch_optimizer_import_preserves_moments_step_and_next_update(tmp_path):
    from transformer_go.mlx_train import MLXLearner
    import mlx.core as mx
    config = setup_replay(tmp_path)
    model = PolicyValueNet(config.model)
    train(config, model, torch.device('cpu'), tmp_path/'replay', tmp_path/'torch.pt', 2, report=lambda _: None)
    _, _, payload = load_checkpoint(tmp_path/'torch.pt', torch.device('cpu'))
    config.train.backend = 'mlx'
    learner = MLXLearner(model, config, payload['optimizer'])
    try:
        exported = learner.state_dict()
        assert exported['param_groups'] == payload['optimizer']['param_groups']
        for key, state in payload['optimizer']['state'].items():
            for field, value in state.items():
                torch.testing.assert_close(value, exported['state'][key][field], rtol=0, atol=0)
        # Compare an update with nonzero existing moments and identical gradients.
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(payload['optimizer'])
        with mx.stream(mx.cpu):
            grads = {}
            for name, param in model.named_parameters():
                param.grad = torch.full_like(param, .02)
                grads[name] = mx.array(param.grad.numpy())
            optimizer.step()
            learner.params = learner.update_fn(learner.params, grads)
            mx.eval(learner.params, learner.optimizer.state)
            for name, param in model.named_parameters():
                np.testing.assert_allclose(np.asarray(learner.params[name]), param.detach().numpy(), rtol=2e-5, atol=2e-7)
    finally:
        learner.close()
    restored, _, payload = load_checkpoint(tmp_path/'torch.pt', torch.device('cpu'))
    metrics = train(config, restored, torch.device('cpu'), tmp_path/'replay', tmp_path/'migrated.pt', 1, payload, lambda _: None)
    assert metrics['step'] == 3
    _, _, migrated = load_checkpoint(tmp_path/'migrated.pt', torch.device('cpu'))
    assert all(float(s['step']) == 3 for s in migrated['optimizer']['state'].values())


@mlx_test
def test_mlx_rejects_incompatible_optimizer_and_nonfinite_before_update(tmp_path):
    from transformer_go.mlx_train import MLXLearner
    config = setup_replay(tmp_path)
    config.train.backend = 'mlx'
    model = PolicyValueNet(config.model)
    state = torch.optim.AdamW(model.parameters(), amsgrad=True).state_dict()
    with pytest.raises(ValueError, match='unsupported AdamW'):
        MLXLearner(model, config, state)
    learner = MLXLearner(model, config)
    from transformer_go.data import load_replay_window
    batch = load_replay_window(tmp_path/'replay', 3, 10).sample(np.random.default_rng(1), 8)
    batch['features'][:] = np.nan
    try:
        with pytest.raises(FloatingPointError):
            learner.step(batch)
        assert int(learner.optimizer.state['step']) == 0
    finally:
        learner.close()


@mlx_test
@pytest.mark.parametrize("workers", [1, 2])
def test_mlx_pipeline_accepts_old_torch_best_and_continues_learner(tmp_path, workers):
    from transformer_go.pipeline import run_pipeline
    config = load_config('configs/smoke.yaml')
    config.device = 'cpu'
    save_checkpoint(tmp_path/'best.pt', PolicyValueNet(config.model), config)
    config.train.backend = 'mlx'
    run_pipeline(config, torch.device('cpu'), tmp_path, iterations=2, selfplay_games=1,
                 train_steps=1, eval_games=2, selfplay_workers=workers, eval_workers=workers, report=lambda _: None)
    _, saved, payload = load_checkpoint(tmp_path/'learner.pt', torch.device('cpu'))
    assert saved.train.backend == 'mlx' and payload['step'] == 2
    assert all(float(s['step']) == 2 for s in payload['optimizer']['state'].values())
    record = json.loads((tmp_path/'iteration-0002.json').read_text())
    assert record['training_backend'] == 'mlx'
