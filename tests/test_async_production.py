"""Production scheduler contracts: routing, backpressure and failure cleanup."""
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from transformer_go.inference import InferenceServer
from transformer_go.inference_cache import InferenceCache
from transformer_go.coreml_dual import DeviceRuntime
from tests.test_inference import ArrayEvaluator, arrays, client, init_spawned_client, spawned_request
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


def costed_provider(ane_cost=.041, gpu_cost=.018, **kwargs):
    provider = DeviceProvider(**kwargs)
    for device, seconds in [('ane', ane_cost), ('gpu', gpu_cost)]:
        provider.views[device].coreml = SimpleNamespace(estimate_seconds=lambda size, count, s=seconds: s)
    return provider


def request_batch(key='model', values=(1,), size=3):
    features, legal = arrays(values, size)
    return [(0, 1, key, features, legal)]


@pytest.mark.parametrize('ane,gpu,expected', [(.041, .018, 'gpu'), (.01, .03, 'ane'), (None, None, 'ane')])
def test_idle_device_choice_uses_cost_and_keeps_unknown_cost_order(ane, gpu, expected):
    server = InferenceServer({'model': costed_provider(ane, gpu)}, 1, multiprocessing.get_context('spawn'))
    with server:
        batches = {device: request_batch() for device in ('ane', 'gpu')}
        assert server._choose_device(batches, {}, 10, 1) == (expected, None)


@pytest.mark.parametrize('now,pending_count,expected,delay', [
    (10.005, 1, 'ane', None),  # waiting for GPU would finish later
    (10.025, 1, None, .005),  # waiting for GPU would finish earlier
    (10.031, 1, 'ane', None),  # overdue estimate cannot keep ANE idle
    (10.025, 2, 'ane', None),  # backlog keeps the second device working
])
def test_busy_device_choice_is_bounded_and_does_not_defer_backlog(now, pending_count, expected, delay):
    server = InferenceServer({'model': costed_provider(.041, .030)}, 2, multiprocessing.get_context('spawn'))
    with server:
        batches = {device: request_batch() for device in ('ane', 'gpu')}
        inflight = {'gpu': (Future(), request_batch(), 10)}
        device, wait = server._choose_device(batches, inflight, now, pending_count)
        assert device == expected
        assert wait is None if delay is None else wait == pytest.approx(delay)


def test_estimates_use_request_model_geometry_and_batch_size():
    providers = {'a': costed_provider(), 'b': costed_provider()}
    calls = []
    providers['b'].views['gpu'].coreml.estimate_seconds = lambda size, count: calls.append((size, count)) or .012
    server = InferenceServer(providers, 1, multiprocessing.get_context('spawn'))
    with server:
        assert server._estimate_batch_seconds('gpu', request_batch('b', (1, 2, 3), 5)) == .012
        assert calls == [(5, 3)]


def test_cost_scheduler_dispatches_both_devices_with_a_backlog():
    gpu_entered, ane_entered, release = threading.Event(), threading.Event(), threading.Event()

    class Blocking(ArrayEvaluator):
        def __init__(self, entered):
            super().__init__()
            self.entered = entered

        def evaluate_arrays(self, features, legal):
            self.entered.set()
            assert release.wait(5)
            return super().evaluate_arrays(features, legal)

    provider = costed_provider(10, 1, ane=Blocking(ane_entered), gpu=Blocking(gpu_entered))
    server = InferenceServer({'model': provider}, 3, multiprocessing.get_context('spawn'), 16, 0)
    with server, ThreadPoolExecutor(3) as pool:
        try:
            first = pool.submit(client(server, 0).evaluate_arrays, *arrays(range(16)))
            assert gpu_entered.wait(5)
            rest = [pool.submit(client(server, i).evaluate_arrays, *arrays(range(16))) for i in (1, 2)]
            assert ane_entered.wait(5)
        finally:
            release.set()
        for future in [first, *rest]:
            np.testing.assert_array_equal(future.result(5)[1], np.arange(16))
    assert all(server.device_calls[d] > 0 for d in ('ane', 'gpu'))
    assert server.stats()['model']['device_selection'] == 'estimated-completion-time'


def test_cost_scheduler_waits_for_completion_and_wakes_without_polling(monkeypatch):
    entered, release, deferred = threading.Event(), threading.Event(), threading.Event()

    class Blocking(ArrayEvaluator):
        def evaluate_arrays(self, features, legal):
            entered.set()
            assert release.wait(5)
            return super().evaluate_arrays(features, legal)

    provider = costed_provider(10, 1, gpu=Blocking())
    server = InferenceServer({'model': provider}, 2, multiprocessing.get_context('spawn'), 16, 0)
    choose = server._choose_device

    def track(*args):
        device, delay = choose(*args)
        if delay is not None:
            deferred.set()
        return device, delay

    monkeypatch.setattr(server, '_choose_device', track)
    with server, ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(client(server, 0).evaluate_arrays, *arrays(range(16)))
            assert entered.wait(5)
            second = pool.submit(client(server, 1).evaluate_arrays, *arrays(range(16)))
            assert deferred.wait(5)
        finally:
            release.set()
        first.result(5)
        second.result(5)
    assert server.device_calls == {'ane': 0, 'gpu': 2}
    assert server.device_waits > 0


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
    assert stats['a']['scheduler_wakeup'] == 'request-or-completion-event'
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


def test_all_waiting_clients_flush_partial_batches_without_timer():
    providers = {key: DeviceProvider() for key in ('a', 'b')}
    server = InferenceServer(providers, 3, multiprocessing.get_context('spawn'), 16, 60_000)
    with server, ThreadPoolExecutor(3) as pool:
        barrier = threading.Barrier(3)
        def run(index, key, size):
            barrier.wait(5)
            return client(server, index, key).evaluate_arrays(*arrays([index], size))
        futures = [pool.submit(run, i, key, size)
                   for i, (key, size) in enumerate([('a', 3), ('b', 3), ('a', 5)])]
        for i, future in enumerate(futures):
            np.testing.assert_array_equal(future.result(5)[1], [i])
    assert sum(s['positions'] for s in server.stats().values()) == 3


def test_single_request_does_not_copy_batch_and_keeps_collection_window(monkeypatch):
    provider = DeviceProvider()
    server = InferenceServer({'model': provider}, 2, multiprocessing.get_context('spawn'), 16, 40)
    def unnecessary_copy(*args, **kwargs):
        raise AssertionError('single request should not concatenate input arrays')
    monkeypatch.setattr('transformer_go.inference.np.concatenate', unnecessary_copy)
    with server:
        began = time.monotonic()
        outputs = client(server, 0).evaluate_arrays(*arrays([7]))
        assert time.monotonic() - began >= .03
        np.testing.assert_array_equal(outputs[1], [7])
    assert not any(t.name == 'inference-requests' for t in threading.enumerate())


def test_event_driven_server_stops_while_idle():
    server = InferenceServer({'model': DeviceProvider()}, 1, multiprocessing.get_context('spawn'))
    with server:
        pass
    assert not server.thread.is_alive()
    assert not any(t.name == 'inference-requests' for t in threading.enumerate())


def test_event_scheduler_routes_real_spawned_workers():
    context = multiprocessing.get_context('spawn')
    server = InferenceServer({'model': DeviceProvider()}, 2, context, 16, 1000)
    with server, ProcessPoolExecutor(2, mp_context=context, initializer=init_spawned_client,
                                    initargs=(server.channels, context.Barrier(2))) as pool:
        futures = [pool.submit(spawned_request, value) for value in (3, 7)]
        assert [future.result(15) for future in futures] == [[3], [7]]
    assert server.stats()['model']['positions'] == 2
    assert not any(t.name == 'inference-requests' for t in threading.enumerate())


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


@pytest.mark.parametrize('phase', ['selfplay', 'evaluation'])
def test_coreml_final_game_skips_collection_once(phase):
    provider = DeviceProvider()
    provider.backend = 'coreml'
    events = []
    with InferenceServer({'model': provider}, 4, multiprocessing.get_context('spawn'),
                         16, 60000, report=events.append, phase=phase) as server:
        server.update_coreml_tail(2)
        assert server.max_wait == 60
        server.update_coreml_tail(1)
        server.update_coreml_tail(1)
        assert server.max_wait == 0
        np.testing.assert_array_equal(client(server, 0).evaluate_arrays(*arrays([3]))[1], [3])
    assert events == [{'event': phase + '_tail_batching', 'pending_games': 1,
                       'inference_wait_ms': 0.0}]


def test_coreml_tail_does_not_override_torch_wait():
    with InferenceServer({'model': ArrayEvaluator()}, 4, multiprocessing.get_context('spawn'),
                         16, 12) as server:
        server.update_coreml_tail(1)
        assert server.max_wait == pytest.approx(.012)


def test_single_ane_dispatches_physical_batch_before_aggregate_limit():
    provider = ArrayEvaluator()
    provider.backend = 'coreml'
    provider.coreml = SimpleNamespace(batch_size=16, stats=lambda: {})
    with InferenceServer({'model': provider}, 4, multiprocessing.get_context('spawn'),
                         256, 60000) as server:
        result = client(server, 0).evaluate_arrays(*arrays(range(16)))
        np.testing.assert_array_equal(result[1], range(16))
        assert provider.batches == [16]


def test_dual_coreml_full_request_can_pass_collecting_model_without_mixing():
    providers = {'candidate': DeviceProvider(), 'baseline': DeviceProvider(ArrayEvaluator(100),
                                                                          ArrayEvaluator(100))}
    for provider in providers.values():
        provider.backend = 'coreml'
    with InferenceServer(providers, 4, multiprocessing.get_context('spawn'), 16, 60000) as server:
        # Send in FIFO order. Client 0 cannot finish until client 2 fills its batch.
        server.requests.put((0, 1, 'candidate', *arrays([7])))
        result = client(server, 1, 'baseline').evaluate_arrays(*arrays(range(16)))
        np.testing.assert_array_equal(result[1], np.arange(16) + 100)
        result = client(server, 2, 'candidate').evaluate_arrays(*arrays(range(15)))
        np.testing.assert_array_equal(result[1], range(15))
        key, sequence, outputs, error = server.responses[0].get(timeout=5)
        assert (key, sequence, error) == ('candidate', 1, None)
        np.testing.assert_array_equal(outputs[1], [7])
    assert server.stats()['candidate']['cross_client_batches'] == 1
