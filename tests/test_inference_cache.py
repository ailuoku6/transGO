from types import SimpleNamespace
import threading
import numpy as np
import pytest
import torch
from transformer_go._native import Board
from transformer_go.config import ModelConfig
from transformer_go.inference import RemoteEvaluator, EvaluationCancelled
from transformer_go.inference_cache import InferenceCache
from transformer_go.model import PolicyValueNet
from transformer_go.search import Evaluator
from transformer_go.cli import evaluator_options, add_backend_options


def arrays(values):
    features = np.zeros((len(values), 21, 3, 3), np.float32)
    features[:, 0, 0, 0] = values
    return features, np.ones((len(values), 10), bool)


class Forward:
    def __init__(self): self.calls = []
    def __call__(self, features, legal):
        self.calls.append(features[:, 0, 0, 0].tolist())
        values = features[:, 0, 0, 0]
        return np.repeat(values[:, None], 10, axis=1) * legal, values.copy(), -values


def test_exact_cache_deduplicates_routes_and_owns_results():
    cache, forward = InferenceCache(8), Forward()
    result = cache.evaluate(*arrays([2, 1, 2, 3]), forward, 'model')
    np.testing.assert_array_equal(result[1], [2, 1, 2, 3])
    assert forward.calls == [[2, 1, 3]]
    result[0][:] = 999
    again = cache.evaluate(*arrays([3, 2, 4]), forward, 'model')
    np.testing.assert_array_equal(again[0][:, 0], [3, 2, 4])
    assert forward.calls == [[2, 1, 3], [4]]
    assert cache.stats()['hits'] == 2 and cache.stats()['deduplicated'] == 1


def test_cache_respects_all_planes_masks_model_and_dtype():
    cache, forward = InferenceCache(16), Forward()
    features, legal = arrays([1])
    cache.evaluate(features, legal, forward, 1)
    features[:, 15, 1, 1] = 1  # Same current board can have different history.
    cache.evaluate(features, legal, forward, 1)
    legal[:, 0] = False
    cache.evaluate(features, legal, forward, 1)
    cache.evaluate(features.astype(np.float64), legal, forward, 1)
    cache.evaluate(features, legal, forward, 2)
    assert len(forward.calls) == 5
    assert cache.stats()['entries'] == 1


def test_cache_eviction_and_byte_limit_preserve_current_batch():
    forward = Forward()
    for cache in (InferenceCache(1), InferenceCache(8, max_bytes=1)):
        result = cache.evaluate(*arrays([1, 2, 1, 3]), forward, 1)
        np.testing.assert_array_equal(result[1], [1, 2, 1, 3])
        assert cache.bytes <= cache.max_bytes
        assert len(cache.entries) <= cache.capacity


def test_failed_forward_does_not_poison_cache():
    cache, forward = InferenceCache(8), Forward()
    def bad(features, legal):
        return np.full((len(features), 10), np.nan), np.zeros(len(features)), np.zeros(len(features))
    with pytest.raises(RuntimeError, match='non-finite'):
        cache.evaluate(*arrays([1]), bad, 1)
    assert not cache.entries
    cache.evaluate(*arrays([1]), forward, 1)
    assert forward.calls == [[1]]


def test_torch_evaluator_invalidates_cache_when_weights_change():
    model = PolicyValueNet(ModelConfig(width=16, layers=2, heads=4))
    evaluator = Evaluator(model, torch.device('cpu'), inference_cache_size=8)
    board = Board(3)
    before = evaluator([board])
    np.testing.assert_array_equal(evaluator([board])[0], before[0])
    assert evaluator.calls == 1
    with torch.no_grad(): model.value[2].bias[2].add_(1)
    after = evaluator([board])
    assert evaluator.calls == 2
    assert not np.array_equal(before[1], after[1])


def test_cancelled_evaluation_stops_before_submitting_another_request():
    cancelled = threading.Event()
    cancelled.set()
    requests = SimpleNamespace(put=lambda _: pytest.fail('cancelled game sent a request'))
    remote = RemoteEvaluator(requests, None, threading.Event(), 0, 'candidate', 16, cancelled=cancelled)
    with pytest.raises(EvaluationCancelled): remote.evaluate_arrays(*arrays([1]))
    assert remote.calls == 0


@pytest.mark.parametrize('backend', ['torch', 'coreml'])
def test_cli_cache_option_is_explicit_and_validated(backend):
    import argparse
    parser = argparse.ArgumentParser()
    add_backend_options(parser)
    args = parser.parse_args(['--inference-backend', backend, '--inference-cache-size', '16384'])
    assert evaluator_options(args)['inference_cache_size'] == 16384
    args.inference_cache_size = -1
    with pytest.raises(ValueError, match='nonnegative'):
        evaluator_options(args)
