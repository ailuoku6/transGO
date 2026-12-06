"""Boundary and pass-token semantics for the experimental local attention."""
import pytest
import torch

from benchmarks.operator_probe import OperatorNetwork
from transformer_go.config import ModelConfig
from transformer_go.coreml import OUTPUT_NAMES
from transformer_go.model import PolicyValueNet


@pytest.mark.parametrize('size,window,global_every', [(3, 3, 1), (3, 5, 2), (9, 3, 3), (19, 5, 2)])
@pytest.mark.parametrize('mode', ['local_tiles', 'local_tiles_slice'])
def test_tiled_local_attention_matches_dense_model_at_edges_and_pass(size, window, global_every, mode):
    torch.manual_seed(712)
    model = PolicyValueNet(ModelConfig(width=16, heads=4, layers=3, window=window,
                                      global_every=global_every)).eval()
    with torch.no_grad():
        model.pass_token.normal_()  # Catch accidental mixing of pass and padded spatial tokens.
    features = torch.randn(2, 21, size, size)
    graph = OperatorNetwork(model, size, 2, mode).eval()
    with torch.inference_mode():
        expected = model(features)
        actual = graph(features)
    for key, value in zip(OUTPUT_NAMES, actual):
        torch.testing.assert_close(value, expected[key], rtol=1e-5, atol=3e-6)
