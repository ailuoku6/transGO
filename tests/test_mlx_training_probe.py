"""Opt-in CPU reference checks for the experimental MLX training equations.

GPU rounding and gradient drift are measured separately by training_backends.
"""
import os
import numpy as np
import pytest
import torch

from benchmarks.mlx_training import MLXTrainingNetwork, mlx_losses, make_optimizer
from transformer_go.config import ModelConfig, TrainConfig
from transformer_go.model import PolicyValueNet
from transformer_go.train import losses

pytestmark = pytest.mark.skipif(os.environ.get('TRANSFORMER_GO_TEST_MLX') != '1', reason='opt-in experimental MLX checks')


@pytest.fixture(autouse=True)
def cpu_reference_device():
    import mlx.core as mx
    original = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(original)


@pytest.mark.parametrize('auxiliary', [False, True])
def test_mlx_model_loss_and_every_parameter_gradient(auxiliary):
    import mlx.core as mx
    torch.manual_seed(64)
    model = PolicyValueNet(ModelConfig(width=16, heads=4, layers=2)).train()
    rng = np.random.default_rng(5)
    legal = rng.random((3, 10)) > .3
    legal[:, -1] = True
    policy = rng.random((3, 10)).astype(np.float32) * legal
    policy /= policy.sum(-1, keepdims=True)
    arrays = {'features': rng.normal(size=(3, 21, 3, 3)).astype(np.float32), 'legal': legal,
              'policy': policy, 'value': np.array([0, 1, 2]), 'score': np.array([-.1, .2, .7], np.float32),
              'ownership': rng.integers(0, 3, (3, 3, 3)), 'moves_left': np.array([.1, 1., 3.], np.float32),
              'aux_mask': np.array([1, 0, 1] if auxiliary else [0, 0, 0], np.float32)}
    batch = {k: torch.from_numpy(v) for k, v in arrays.items()}
    config = TrainConfig()
    expected = losses(model(batch['features'], batch['legal']), batch, config)
    expected['total'].backward()
    net = MLXTrainingNetwork(model, 3)
    params = net.parameters(model)
    mlx_batch = {k: mx.array(v) for k, v in arrays.items()}
    def loss_fn(p):
        result = mlx_losses(net(p, mlx_batch['features'], mlx_batch['legal']), mlx_batch, config)
        return result['total'], result
    (_, actual), grads = mx.value_and_grad(loss_fn)(params)
    mx.eval(actual, grads)
    for key in expected:
        np.testing.assert_allclose(float(actual[key]), float(expected[key].detach()), atol=2e-5, rtol=2e-5)
    for name, value in model.named_parameters():
        np.testing.assert_allclose(np.asarray(grads[name]), value.grad.numpy(), atol=2e-5, rtol=5e-4, err_msg=name)
    assert np.linalg.norm(np.asarray(grads['position.weight'])) > 0
    assert np.linalg.norm(np.asarray(grads['stem.weight'])) > 0


def test_mlx_adamw_matches_pytorch_bias_correction_and_decay():
    import mlx.core as mx
    config = TrainConfig(lr=.003, weight_decay=.02)
    weight = torch.nn.Parameter(torch.tensor([.5, -.3, .1]))
    reference = torch.optim.AdamW([weight], lr=config.lr, weight_decay=config.weight_decay)
    params = {'weight': mx.array(weight.detach().numpy())}
    optimizer = make_optimizer(config)
    for step in range(5):
        gradient = np.array([.2 + step * .01, -.3, 0], np.float32)
        weight.grad = torch.from_numpy(gradient)
        reference.step()
        params = optimizer.apply_gradients({'weight': mx.array(gradient)}, params)
        mx.eval(params, optimizer.state)
        np.testing.assert_allclose(np.asarray(params['weight']), weight.detach().numpy(), atol=1e-7, rtol=1e-6)
