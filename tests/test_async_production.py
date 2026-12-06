"""Production scheduler contracts: routing, backpressure and failure cleanup."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from transformer_go.inference import InferenceServer
from transformer_go.inference_cache import InferenceCache
from transformer_go.coreml_dual import DeviceRuntime
from tests.test_inference import ArrayEvaluator, arrays, client
from tests.test_coreml_dual import fake_device, features


class DeviceProvider:
    def __init__(self, ane=None, gpu=None, cap=16):
        self.views = {'ane': ane or ArrayEvaluator(), 'gpu': gpu or ArrayEvaluator()}
        for view in self.views.values():
            view.cache = InferenceCache(0)
        self.coreml = SimpleNamespace(device_batch_size=cap, stats=lambda: {})
        self.closed = False

    def device_evaluators(self):
        return self.views

    def close(self):
        self.closed = True


def test_fast_device_does_not_wait_for_slow_device():
    entered, release = threading.Event(), threading.Event()
    class Slow(ArrayEvaluator):
        def evaluate_arrays(self, features, legal):
            entered.set()
            assert release.wait(5)
            return super().evaluate_arrays(features, legal)
    provider = DeviceProvider(ane=Slow())
    server = InferenceServer({'model': provider}, 3, multiprocessing.get_context('spawn'), 128, 0)
    assert server.channels[-1] == 16
    with server, ThreadPoolExecutor(3) as pool:
        slow = pool.submit(client(server, 0).evaluate_arrays, *arrays([1]))
        assert entered.wait(5)
        try:
            for index in (1, 2):
                future = pool.submit(client(server, index).evaluate_arrays, *arrays([index + 1]))
                np.testing.assert_array_equal(future.result(5)[1], [index + 1])
                assert not slow.done()
        finally:
            release.set()
        slow.result(5)
    assert server.device_calls == {'ane': 1, 'gpu': 2}
    assert provider.closed and not server.thread.is_alive()


def test_multimodel_geometry_and_oversized_requests_are_routed():
    providers = {key: DeviceProvider(ArrayEvaluator(offset), ArrayEvaluator(offset))
                 for key, offset in [('a', 10), ('b', 100)]}
    server = InferenceServer(providers, 4, multiprocessing.get_context('spawn'), 128, 2)
    with server, ThreadPoolExecutor(4) as pool:
        cases = [('a', 3, list(range(33))), ('b', 3, [3]), ('a', 5, [4]), ('b', 5, [5, 6])]
        futures = [pool.submit(client(server, i, key).evaluate_arrays, *arrays(values, size))
                   for i, (key, size, values) in enumerate(cases)]
        for future, (key, _, values) in zip(futures, cases):
            np.testing.assert_array_equal(future.result(5)[1], np.array(values) + (10 if key == 'a' else 100))
    stats = server.stats()
    assert set(stats) == {'a', 'b'}
    assert stats['a']['positions'] == 34 and stats['b']['positions'] == 3
    assert all(r['max_batch_size'] <= 16 for r in stats.values())
    assert stats['a']['scheduler'] == 'independent-device-queues'
    assert sum(sum(v['device_dispatches'].values()) for v in stats.values()) == sum(server.device_calls.values())
    assert all(p.closed for p in providers.values())


def test_service_error_wakes_waiter_and_closes_owners():
    bad = ArrayEvaluator()
    bad.fail = True
    provider = DeviceProvider(bad, bad)
    server = InferenceServer({'model': provider}, 1, multiprocessing.get_context('spawn'), 128, 0)
    with pytest.raises(RuntimeError, match='injected model failure'):
        with server:
            with pytest.raises(RuntimeError, match='stopped'):
                client(server, 0, timeout=2).evaluate_arrays(*arrays([1]))
    assert provider.closed and not server.thread.is_alive()


@pytest.mark.parametrize('marker,expected', [(-1, 'injected'), (-2, 'exited|EOF|disconnected'), (-3, 'timed out')])
def test_production_independent_rpc_failure_reaps_devices(marker, expected):
    runtime = DeviceRuntime(target=fake_device)
    try:
        runtime.call('load', {d: ('model', {16: 'unused'}, 3, 21) for d in ('ane', 'gpu')})
        source = features(1)
        source[0, 0, 0, 0] = marker
        with pytest.raises((RuntimeError, EOFError, TimeoutError), match=expected):
            runtime.call_device('gpu', 'predict', ('model', source), timeout=.2)
    finally:
        runtime.close()
    assert all(not p.is_alive() for p in runtime.processes.values())


def test_bulk_and_independent_rpc_share_pipes_without_misrouting():
    runtime = DeviceRuntime(target=fake_device)
    try:
        runtime.call('load', {d: ('a', {16: 'unused'}, 3, 21) for d in ('ane', 'gpu')})
        runtime.call('load', {d: ('b', {16: 'unused'}, 5, 21) for d in ('ane', 'gpu')})
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(runtime.call_device, d, 'predict', (key, features(17)))
                       for d, key in [('ane', 'a'), ('gpu', 'b')]]
            bulk = pool.submit(runtime.call, 'predict', {'ane': ('b', features(8)), 'gpu': ('a', features(8))})
            for future, offset in zip(futures, [3, 5]):
                np.testing.assert_array_equal(future.result(5)[0]['policy_logits'][:, 0], np.arange(17) + offset)
            values = bulk.result(5)
            assert values['ane'][0]['policy_logits'][0, 0] == 5
            assert values['gpu'][0]['policy_logits'][0, 0] == 3
    finally:
        runtime.close()
