"""Compatibility checks for geometry caches and allocation-bounded replay."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from transformer_go.config import ModelConfig
from transformer_go.data import ReplayWindow, FIELDS, augment, transform_spatial, _sampling_weights
from transformer_go.model import PolicyValueNet


def chunks():
    rng = np.random.default_rng(42)
    result = []
    for count in (7, 3, 11):
        result.append({
            'features': rng.normal(size=(count, 21, 3, 3)).astype(np.float32),
            'legal': rng.integers(2, size=(count, 10)).astype(bool),
            'policy': rng.random((count, 10), dtype=np.float32),
            'ownership': rng.integers(3, size=(count, 3, 3)),
            'value': rng.integers(3, size=count),
            'score': rng.random(count, dtype=np.float32),
            'moves_left': rng.random(count, dtype=np.float32),
            'aux_mask': np.ones(count, np.float32),
        })
    return result


def legacy_augment(batch, rng):
    batch = {k: v.copy() for k, v in batch.items()}
    n = batch['features'].shape[-1]
    for i in range(len(batch['value'])):
        symmetry = int(rng.integers(8))
        for key in ('features', 'ownership'):
            batch[key][i] = transform_spatial(batch[key][i], symmetry)
        for key in ('legal', 'policy'):
            batch[key][i, :-1] = transform_spatial(batch[key][i, :-1].reshape(n, n), symmetry).reshape(-1)
    return batch


def test_sharded_replay_preserves_sampling_augmentation_and_rng_exactly():
    shards = chunks()
    original = {k: np.concatenate([c[k] for c in shards]) for k in FIELDS}
    weights = _sampling_weights(shards)
    probability = weights / weights.sum()
    window = ReplayWindow(shards)
    old_rng, new_rng = np.random.default_rng(19), np.random.default_rng(19)
    for _ in range(20):
        indices = old_rng.choice(len(original['value']), size=32, replace=True, p=probability)
        expected = legacy_augment({k: v[indices] for k, v in original.items()}, old_rng)
        actual = augment(window.sample(new_rng, 32), new_rng, copy=False)
        for key in FIELDS:
            np.testing.assert_array_equal(actual[key], expected[key])
        assert old_rng.bit_generator.state == new_rng.bit_generator.state
    for key in FIELDS:
        np.testing.assert_array_equal(np.concatenate([c[key] for c in shards]), original[key])


def test_replay_take_handles_shard_boundaries_duplicates_and_dtype_promotion():
    shards = chunks()
    shards[1]['features'] = shards[1]['features'].astype(np.float64) + 1e-10
    window = ReplayWindow(shards)
    indices = np.array([20, 0, 7, 6, 10, 9, 20])
    result = window.take(indices)
    for key in FIELDS:
        np.testing.assert_array_equal(result[key], np.concatenate([c[key] for c in shards])[indices])
    assert result['features'].dtype == np.float64
    with pytest.raises(IndexError):
        window.take([-1])
    with pytest.raises(IndexError):
        window.take([len(window)])


def test_cached_geometry_can_transition_from_inference_to_training_and_dtype():
    model = PolicyValueNet(ModelConfig(width=16, layers=2, heads=4))
    original_keys = set(model.state_dict())
    model.eval()
    with torch.inference_mode():
        model(torch.randn(2, 21, 3, 3))
    coordinates = model._coordinates
    assert not coordinates.is_inference()
    model.train()
    inputs = torch.randn(2, 21, 3, 3)
    reference = deepcopy(model)
    reference._geometry_key = None
    for candidate in (model, reference):
        outputs = candidate(inputs)
        sum(value.square().mean() for value in outputs.values()).backward()
    assert model._coordinates is coordinates
    for left, right in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
    assert set(model.state_dict()) == original_keys
    model.double()(inputs.double())
    assert model._coordinates.dtype == torch.float64
    model(torch.randn(1, 21, 5, 5, dtype=torch.float64))
    assert model._coordinates.shape == (25, 6)
    assert model._local_mask.shape == (26, 26)


def test_replay_native_features_are_losslessly_packed_and_decoded():
    from transformer_go._native import Board
    board = Board(19)
    boards = [board]
    for action in (0, 1, 19, 20):
        board = board.play(action)
        boards.append(board)
    count = len(boards)
    data = {
        'features': np.stack([board.features() for board in boards]),
        'legal': np.array([board.legal_mask() for board in boards], bool),
        'policy': np.full((count, 362), 1 / 362, np.float32),
        'value': np.arange(count, dtype=np.int64) % 3,
        'ownership': np.ones((count, 19, 19), np.int64),
        'score': np.arange(count, dtype=np.float32),
        'moves_left': np.ones(count, np.float32),
        'aux_mask': np.ones(count, np.float32),
    }
    window = ReplayWindow([data])
    assert window.nbytes < sum(value.nbytes for value in data.values()) / 10
    indices = [4, 0, 3, 3, 1]
    decoded = window.take(indices)
    for key in FIELDS:
        assert decoded[key].dtype == data[key].dtype
        np.testing.assert_array_equal(decoded[key], data[key][indices])
    # A nonconstant global plane must remain exact rather than silently shrink.
    noncanonical = deepcopy(data)
    noncanonical['features'][0, 20, 1, 1] = .123456
    unusual = ReplayWindow([noncanonical])
    np.testing.assert_array_equal(unusual.take([0])['features'], noncanonical['features'][[0]])
