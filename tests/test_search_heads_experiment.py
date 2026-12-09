"""Contracts for the isolated search-only export experiment."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.search_heads import SearchOutputs, flexible_predict
from transformer_go.config import ModelConfig
from transformer_go.coreml import ExportNetwork, OUTPUT_NAMES
from transformer_go.coreml_dual import SEARCH_OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork
from transformer_go.model import PolicyValueNet


@pytest.mark.parametrize('network_type', [ExportNetwork, ChannelFirstNetwork])
def test_search_export_preserves_outputs_and_training_model(network_type):
    torch.manual_seed(29)
    model = PolicyValueNet(ModelConfig(width=16, layers=2, heads=4)).train()
    state = deepcopy(model.state_dict())
    network = network_type(model, 3, 2)
    inputs = torch.randn(2, 21, 3, 3)
    with torch.inference_mode():
        expected = network(inputs)
        actual = SearchOutputs(network)(inputs)
        traced = torch.jit.trace(SearchOutputs(network), inputs, check_trace=False)
    assert len(actual) == 3
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    graph = traced.inlined_graph
    torch._C._jit_pass_dce(graph)
    assert 'name="ownership"' not in str(graph)
    assert 'name="moves"' not in str(graph)
    assert model.training and all(p.requires_grad for p in model.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


@pytest.mark.parametrize('available', [OUTPUT_NAMES, SEARCH_OUTPUT_NAMES])
def test_experimental_runtime_preserves_padding_order_and_output_ownership(available):
    storage = {size: {name: np.zeros((size, 1), np.float32) for name in available} for size in (1, 8, 16)}
    physical = []

    def model(size):
        def predict(inputs):
            physical.append(size)
            for offset, name in enumerate(available):
                storage[size][name][:, 0] = inputs['features'][:, 0, 0, 0] + offset
            return storage[size]
        return SimpleNamespace(predict=predict)

    models = {size: model(size) for size in storage}
    features = np.arange(33, dtype=np.float32).reshape(33, 1, 1, 1)
    output, timings = flexible_predict(models, features, SEARCH_OUTPUT_NAMES)
    assert physical == [16, 16, 1]
    assert [r[:2] for r in timings] == [(16, 16), (16, 16), (1, 1)]
    flexible_predict(models, np.zeros_like(features), SEARCH_OUTPUT_NAMES)
    for offset, name in enumerate(SEARCH_OUTPUT_NAMES):
        np.testing.assert_array_equal(output[name][:, 0], np.arange(33) + offset)


def test_experimental_runtime_rejects_missing_or_nonfinite_outputs():
    features = np.zeros((1, 21, 3, 3), np.float32)
    missing = SimpleNamespace(predict=lambda _: {'policy_logits': np.zeros((1, 10), np.float32)})
    with pytest.raises(ValueError, match='missing'):
        flexible_predict({1: missing}, features, SEARCH_OUTPUT_NAMES)
    values = {name: np.zeros((1, 1), np.float32) for name in OUTPUT_NAMES}
    values['ownership_logits'][0, 0] = np.nan
    nonfinite = SimpleNamespace(predict=lambda _: values)
    # Baseline still checks all six heads, including nonreturned outputs.
    with pytest.raises(RuntimeError, match='ownership_logits'):
        flexible_predict({1: nonfinite}, features, SEARCH_OUTPUT_NAMES)
