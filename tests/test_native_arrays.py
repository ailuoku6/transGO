"""Array callbacks must preserve inputs, masking and every search output."""
import hashlib

import numpy as np
import pytest

from transformer_go._native import Board, Search


class RecordingEvaluator:
    native_array_protocol = True

    def __init__(self):
        self.trace = []
        self.board_calls = 0
        self.saved = []
        self.fail = False

    def __call__(self, boards):
        self.board_calls += 1
        return self.evaluate_arrays(np.stack([b.features() for b in boards]),
                                    np.asarray([b.legal_mask() for b in boards], bool))

    def evaluate_arrays(self, features, legal):
        if self.fail:
            raise RuntimeError('array evaluator failed')
        assert features.dtype == np.float32 and features.flags.c_contiguous
        assert legal.dtype == np.bool_ and legal.flags.c_contiguous
        self.trace.append(hashlib.sha256(features.tobytes() + legal.tobytes()).hexdigest())
        if len(self.saved) < 2:
            self.saved.append((features, features.copy(), legal, legal.copy()))
        weights = (1 + np.arange(legal.shape[1], dtype=np.float32) % 7) * legal
        policies = weights / weights.sum(axis=1, keepdims=True)
        scores = features[:, 19, 0, 0].copy()
        values = np.tanh(scores).astype(np.float32)
        return policies, values, scores


@pytest.mark.parametrize('size,komi,rules', [(3, .5, 'chinese-area-psk'),
                                         (5, -7.5, 'Japanese'), (19, 7.5, 'chinese-area-psk')])
@pytest.mark.parametrize('min_moves,noise', [(0, False), (200, True)])
@pytest.mark.parametrize('batch', [1, 16])
def test_array_and_board_callbacks_match_inputs_and_complete_search(size, komi, rules, min_moves, noise, batch):
    board = Board(size, komi, rules)
    expected, actual = RecordingEvaluator(), RecordingEvaluator()
    legacy_callback = expected.__call__
    old, new = Search(seed=8), Search(seed=8)
    for move in range(4):
        old.reseed(move + 8)
        new.reseed(move + 8)
        options = dict(simulations=64, batch_size=batch, reuse=True, min_moves=min_moves,
                       epsilon=.25 if noise else 0, shaped_noise=noise,
                       policy_correction=noise, score_utility=.05)
        reference = old.run(board, legacy_callback, **options)
        result = new.run(board, actual, **options)
        assert result == reference
        assert result['simulations'] == 64
        action = int(np.argmax(result['visits']))
        board = board.play(action)
        old.advance(action)
        new.advance(action)
        if board.terminal():
            break
    assert actual.trace == expected.trace
    assert actual.board_calls == 0 and expected.board_calls > 0
    for features, before, legal, mask_before in actual.saved:
        np.testing.assert_array_equal(features, before)
        np.testing.assert_array_equal(legal, mask_before)


def test_array_protocol_requires_opt_in_and_keeps_raw_pass_legality():
    class RawPass(RecordingEvaluator):
        def evaluate_arrays(self, features, legal):
            assert legal[:, -1].all()  # min_moves is a search constraint only
            return super().evaluate_arrays(features, legal)
    evaluator = RawPass()
    result = Search().run(Board(19), evaluator, 32, 16, min_moves=200)
    assert result['root_priors'][-1] == 0 and result['visits'][-1] == 0
    assert evaluator.board_calls == 0
    evaluator.native_array_protocol = False
    Search().run(Board(19), evaluator, 32, 16, min_moves=200)
    assert evaluator.board_calls > 0


def test_array_callback_failure_discards_reserved_tree():
    evaluator, tree, board = RecordingEvaluator(), Search(), Board(5)
    tree.run(board, evaluator, 32, 8, reuse=True)
    evaluator.fail = True
    with pytest.raises(RuntimeError, match='array evaluator failed'):
        tree.run(board, evaluator, 64, 8, reuse=True)
    evaluator.fail = False
    result = tree.run(board, evaluator, 64, 8, reuse=True)
    assert result['reused_simulations'] == 0
    assert result['new_simulations'] == sum(result['visits']) == 64


def test_unrelated_array_method_does_not_change_custom_callback():
    class Custom:
        def __call__(self, boards):
            return np.ones((len(boards), 10), np.float32), np.zeros(len(boards), np.float32)
        @property
        def evaluate_arrays(self):
            raise AssertionError('custom callback did not opt in')
    assert Search().run(Board(3), Custom(), 8, 4)['simulations'] == 8


def test_remote_evaluator_uses_native_arrays_without_board_callback():
    import multiprocessing
    from transformer_go.inference import InferenceServer, RemoteEvaluator
    from tests.test_inference import ArrayEvaluator
    class ArrayOnlyRemote(RemoteEvaluator):
        def __call__(self, boards):
            raise AssertionError('RemoteEvaluator should receive native arrays')
    server = InferenceServer({'model': ArrayEvaluator()}, 1, multiprocessing.get_context('spawn'), 16, 0)
    with server:
        evaluator = ArrayOnlyRemote(server.requests, server.responses[0], server.stopped, 0, 'model', 16)
        result = Search().run(Board(5), evaluator, 64, 16, min_moves=20)
    assert result['simulations'] == sum(result['visits']) == 64
    assert server.stats()['model']['positions'] == 65
