"""CPU contracts for opt-in benchmark candidates (no production changes)."""
import numpy as np
import os
import pytest
import torch
from torch.nn import functional as F

from benchmarks.acceleration_variants import HeadGroupedNetwork
from transformer_go.config import ModelConfig
from transformer_go.coreml_layout import ChannelFirstNetwork
from transformer_go.model import PolicyValueNet


@pytest.mark.parametrize('size', [3, 19])
@pytest.mark.parametrize('group', [1, 2, 3, 6])
def test_head_groups_preserve_six_heads_and_pass(size, group):
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    cfg = ModelConfig(width=192, heads=6, layers=2)
    model = PolicyValueNet(cfg).eval()
    with torch.no_grad():
        model.pass_token.normal_()
        features = torch.randn(2, 21, size, size)
        expected = ChannelFirstNetwork(model, size, 2)(features)
        actual = HeadGroupedNetwork(model, size, 2, group)(features)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-6)


def test_bad_head_group_rejected():
    model = PolicyValueNet(ModelConfig(width=192, heads=6, layers=2))
    with pytest.raises(ValueError, match='divide'):
        HeadGroupedNetwork(model, 19, 1, 4)


def test_async_fast_device_serves_next_request_before_slow_device_finishes():
    import multiprocessing
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from benchmarks.async_devices import AsyncDeviceServer
    from tests.test_inference import ArrayEvaluator, arrays, client
    entered, release = threading.Event(), threading.Event()
    class Slow(ArrayEvaluator):
        def evaluate_arrays(self, features, legal):
            entered.set()
            assert release.wait(5)
            return super().evaluate_arrays(features, legal)
    server = AsyncDeviceServer({'ane': {'model': Slow()}, 'gpu': {'model': ArrayEvaluator()}},
                               3, multiprocessing.get_context('spawn'), 1, 0)
    with server, ThreadPoolExecutor(3) as pool:
        slow = pool.submit(client(server, 0).evaluate_arrays, *arrays([1]))
        assert entered.wait(5)
        try:
            fast = pool.submit(client(server, 1).evaluate_arrays, *arrays([2]))
            np.testing.assert_array_equal(fast.result(5)[1], [2])
            next_fast = pool.submit(client(server, 2).evaluate_arrays, *arrays([3]))
            np.testing.assert_array_equal(next_fast.result(5)[1], [3])
            assert not slow.done()
        finally:
            release.set()
        np.testing.assert_array_equal(slow.result(5)[1], [1])
    assert server.device_calls == {'ane': 1, 'gpu': 2}


def test_async_routes_model_keys_geometry_and_request_order():
    import multiprocessing
    from concurrent.futures import ThreadPoolExecutor
    from benchmarks.async_devices import AsyncDeviceServer
    from tests.test_inference import ArrayEvaluator, arrays, client
    devices = {d: {'a': ArrayEvaluator(10), 'b': ArrayEvaluator(100)} for d in ('ane', 'gpu')}
    server = AsyncDeviceServer(devices, 4, multiprocessing.get_context('spawn'), 8, 2)
    with server, ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(client(server, i, key).evaluate_arrays, *arrays(values, size))
                   for i, (key, size, values) in enumerate([('a', 3, [1, 2]), ('b', 3, [3]),
                                                          ('a', 5, [4]), ('b', 5, [5, 6])])]
        for future, expected in zip(futures, ([11, 12], [103], [14], [105, 106])):
            np.testing.assert_array_equal(future.result(5)[1], expected)
    assert not server.thread.is_alive()


def test_async_failure_stops_service_and_releases_waiting_client():
    import multiprocessing
    from benchmarks.async_devices import AsyncDeviceServer
    from tests.test_inference import ArrayEvaluator, arrays, client
    bad = ArrayEvaluator()
    bad.fail = True
    server = AsyncDeviceServer({'ane': {'model': bad}, 'gpu': {'model': bad}},
                               1, multiprocessing.get_context('spawn'), 8, 0)
    with pytest.raises(RuntimeError, match='injected model failure'):
        with server:
            with pytest.raises(RuntimeError, match='stopped'):
                client(server, 0, timeout=2).evaluate_arrays(*arrays([1]))
    assert not server.thread.is_alive()


def test_async_heterogeneous_caps_route_large_request_to_capable_device():
    import multiprocessing
    from benchmarks.async_devices import AsyncDeviceServer
    from tests.test_inference import ArrayEvaluator, arrays, client
    server = AsyncDeviceServer({'ane': {'model': ArrayEvaluator()}, 'gpu': {'model': ArrayEvaluator()}},
        1, multiprocessing.get_context('spawn'), 8, 0, device_batch_sizes={'ane': 2, 'gpu': 8})
    with server:
        np.testing.assert_array_equal(client(server, 0).evaluate_arrays(*arrays([1, 2, 3]))[1], [1, 2, 3])
    assert server.device_calls == {'ane': 0, 'gpu': 1}


def test_independent_device_runtime_reaps_processes_on_device_error():
    from benchmarks.async_devices import IndependentRuntime
    from tests.test_coreml_dual import fake_device, features
    runtime = IndependentRuntime(target=fake_device)
    try:
        runtime.call_device('ane', 'load', ('a', {8: 'unused'}, 3, 21))
        result = runtime.call_device('ane', 'predict', ('a', features(2)))
        np.testing.assert_array_equal(result[0]['policy_logits'][:, 0], [3, 4])
        bad = features(1)
        bad[0, 0, 0, 0] = -1
        with pytest.raises(RuntimeError, match='injected device failure'):
            runtime.call_device('ane', 'predict', ('a', bad))
    finally:
        runtime.close()
    assert all(not p.is_alive() for p in runtime.processes.values())


@pytest.mark.skipif(os.environ.get('TRANSFORMER_GO_TEST_EXPERIMENTS') != '1',
                    reason='explicit Apple hardware experiment opt-in required')
@pytest.mark.parametrize('size', [3, 19])
@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('dtype', ['float16', 'float32'])
def test_fused_metal_attention_matches_sdpa(size, local, dtype):
    import mlx.core as mx
    from benchmarks.acceleration_variants import ExperimentalMLX
    model = PolicyValueNet(ModelConfig(width=192, heads=6, layers=2))
    network = ExperimentalMLX(model, size, 'metal_all', dtype=dtype)
    rng = np.random.default_rng(2026)
    shape = (2, 6, size * size + 1, 32)
    q, k, v = [mx.array(rng.normal(size=shape).astype(np.float32)).astype(getattr(mx, dtype)) for _ in range(3)]
    actual = network.attention(q, k, v, local)
    mx.eval(actual)
    # Independent CPU reference: this MLX version's M5 FP32 SDPA can use
    # reduced-precision products, so it is not the FP32 correctness oracle.
    tq, tk, tv = [torch.from_numpy(np.array(a).astype(np.float32)) for a in (q, k, v)]
    mask = torch.from_numpy(np.array(network.bias).astype(np.float32)) if local else None
    expected = F.scaled_dot_product_attention(tq, tk, tv, attn_mask=mask).numpy()
    np.testing.assert_allclose(np.array(actual), expected,
                               rtol=.005 if dtype == 'float16' else 2e-5,
                               atol=.002 if dtype == 'float16' else 2e-6)
    if local:
        np.testing.assert_array_equal(np.array(actual[:, :, -1]), np.array(v[:, :, -1]))


@pytest.mark.skipif(os.environ.get('TRANSFORMER_GO_TEST_EXPERIMENTS') != '1',
                    reason='explicit Apple hardware experiment opt-in required')
@pytest.mark.parametrize('local', [False, True])
def test_padded_fused_attention_keeps_original_scale_and_neighborhood(local):
    import mlx.core as mx
    from benchmarks.acceleration_variants import ExperimentalMLX
    model = PolicyValueNet(ModelConfig(width=192, heads=6, layers=2))
    network = ExperimentalMLX(model, 19, 'fused_pad')
    rng = np.random.default_rng(71)
    q, k, v = [mx.array(rng.normal(size=(1, 6, 362, 32)).astype(np.float16)) for _ in range(3)]
    actual = network.attention(q, k, v, local)
    mx.eval(actual)
    tq, tk, tv = [torch.from_numpy(np.array(a).astype(np.float32)) for a in (q, k, v)]
    mask = torch.from_numpy(np.array(network.bias).astype(np.float32)) if local else None
    expected = F.scaled_dot_product_attention(tq, tk, tv, attn_mask=mask).numpy()
    np.testing.assert_allclose(np.array(actual), expected, atol=.002, rtol=.005)
