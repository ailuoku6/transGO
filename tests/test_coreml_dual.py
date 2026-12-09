"""Real spawned protocol tests without requiring Apple hardware."""
from pathlib import Path
from types import SimpleNamespace
import os
import time

import numpy as np
import pytest

from transformer_go.config import ModelConfig
from transformer_go.coreml import OUTPUT_NAMES
from transformer_go.coreml_dual import DeviceRuntime, DualCoreMLBackend, choose_split, input_view
from transformer_go.model import PolicyValueNet
from transformer_go.search import Evaluator


def fake_device(connection, device):
    registry = {}
    try:
        while True:
            sequence, operation, payload = connection.recv()
            if operation == 'load':
                key, packages, size, channels = payload
                registry[key] = (size, sorted(packages))
                result = {n: n * (.002 if device == 'ane' else .001) for n in packages}
            elif operation == 'predict':
                key, source, *requested = payload
                with input_view(source) as array:
                    features = array.copy()
                marker = float(features[0, 0, 0, 0])
                if marker == -1:
                    connection.send((sequence, None, 'injected device failure'))
                    continue
                if marker == -2:
                    os._exit(7)
                if marker == -3:
                    time.sleep(10)
                n = len(features)
                size, sizes = registry[key]
                values = features[:, 0, 0, 0]
                # Include geometry in results to detect model/geometry routing mistakes.
                result = ({name: np.repeat((values + size)[:, None], 2, axis=1)
                           for name in (requested[0] if requested else OUTPUT_NAMES)}, [(sizes[-1], sizes[-1], .01)] * (n // sizes[-1]) +
                          ([(next(b for b in sizes if b >= n % sizes[-1]), n % sizes[-1], .01)] if n % sizes[-1] else []))
            elif operation == 'unload':
                for key in payload:
                    registry.pop(key)
                result = None
            else:
                result = payload
            connection.send((sequence, result, None))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


@pytest.fixture
def dual_runtime(monkeypatch):
    import transformer_go.coreml as coreml
    import transformer_go.coreml_dual as dual
    monkeypatch.setattr(coreml, 'require_coreml', lambda: SimpleNamespace(__version__='test'))
    monkeypatch.setattr(DualCoreMLBackend, 'export_package', lambda self, n, b: Path(f'/tmp/fake-{n}-{b}'))
    monkeypatch.setattr(coreml.CoreMLBackend, 'export_package', lambda self, n, b: Path(f'/tmp/fake-gpu-{n}-{b}'))
    runtime = DeviceRuntime(target=fake_device, shared_inputs=False)
    def acquire(owner):
        runtime.owners.add(owner)
        return runtime
    monkeypatch.setattr(dual, '_acquire', acquire)
    yield runtime
    runtime.close()


def features(n, size=3):
    result = np.zeros((n, 21, size, size), np.float32)
    result[:, 0, 0, 0] = np.arange(n)
    return result


def make_backend():
    return DualCoreMLBackend(PolicyValueNet(ModelConfig(width=16, layers=2, heads=4)),
                            64, adaptive=True)


def test_default_evaluator_selects_dual_and_ane_is_explicit(dual_runtime):
    model = PolicyValueNet(ModelConfig(width=16, layers=2, heads=4))
    evaluator = Evaluator(model, 'cpu', backend='coreml')
    assert isinstance(evaluator.coreml, DualCoreMLBackend)
    assert evaluator.coreml.gpu_exporter.layout == 'linear'
    assert evaluator.coreml.device_batch_size == 16
    assert not isinstance(Evaluator(model, 'cpu', backend='coreml', coreml_execution='ane').coreml,
                          DualCoreMLBackend)
    with pytest.raises(ValueError, match='execution'):
        Evaluator(model, 'cpu', coreml_execution='all')
    evaluator.close()


@pytest.mark.parametrize('requested,adaptive,expected', [
    (64, True, [1, 8, 16]), (64, False, [16]), (4, True, [1, 4]),
    (12, True, [1, 8, 12]), (1, False, [1]),
])
def test_dual_physical_buckets_respect_16_cap(dual_runtime, requested, adaptive, expected):
    model = PolicyValueNet(ModelConfig(width=16, layers=2, heads=4))
    backend = DualCoreMLBackend(model, requested, adaptive=adaptive)
    assert backend.batch_sizes == expected
    assert backend.device_batch_size == min(16, requested)
    backend.close()


def test_split_uses_padding_and_small_requests_do_not_split():
    sizes = [1, 8, 16, 32, 64]
    costs = {'ane': {n: n*.002 for n in sizes}, 'gpu': {n: n*.001 for n in sizes}}
    assert choose_split(1, sizes, costs) == 0
    assert choose_split(8, sizes, costs) == 0
    assert choose_split(128, sizes, costs) == 32
    assert choose_split(64, sizes, costs) == 0  # splitting ties; avoid extra IPC
    # Dispatching both devices cannot beat one fast unpadded call here.
    assert choose_split(10, [64], {'ane': {64: .2}, 'gpu': {64: .1}}) == 0


def test_cost_estimates_use_prepared_buckets_and_update_online(dual_runtime):
    backend = make_backend()
    try:
        assert backend.estimate_device_seconds('gpu', 3, 1) is None
        assert backend.runtime is None  # estimating never compiles/starts devices
        backend.prepare(3)
        backend.prepare(5)
        assert backend.estimate_device_seconds('gpu', 3, 2) == pytest.approx(.008)
        assert backend.estimate_device_seconds('ane', 3, 16) == pytest.approx(.032)
        assert backend.estimate_device_seconds('gpu', 3, 33) == pytest.approx(.033)
        backend.predict_device('gpu', features(16))
        assert backend.estimate_device_seconds('gpu', 3, 16) == pytest.approx(.8 * .016 + .2 * .01)
        assert backend.estimate_device_seconds('gpu', 5, 16) == pytest.approx(.016)
        assert backend.estimate_device_seconds('ane', 3, 16) == pytest.approx(.032)
        from transformer_go.coreml_dual import CoreMLDeviceView
        view = CoreMLDeviceView(backend, 'gpu')
        assert view.estimate_seconds(3, 16) == backend.estimate_device_seconds('gpu', 3, 16)
    finally:
        backend.close()


def test_spawned_devices_preserve_order_tails_geometry_and_shared_lifetime(dual_runtime):
    first, second = make_backend(), make_backend()
    first.prepare(3)
    second.prepare(5)
    assert first.runtime is second.runtime
    for n in (1, 8, 16, 33, 64, 80, 128, 193):
        result = first.predict(features(n))
        for value in result.values():
            np.testing.assert_array_equal(value[:, 0], np.arange(n)+3)
    stats = first.stats()
    assert stats['parallel_dispatches'] > 0
    assert all(stats['devices'][d]['positions'] > 0 for d in ('ane', 'gpu'))
    first.close()
    assert not dual_runtime.closed
    np.testing.assert_array_equal(second.predict(features(17, 5))['score_mean'][:, 0], np.arange(17)+5)
    second.close()
    assert dual_runtime.closed
    assert all(not p.is_alive() for p in dual_runtime.processes.values())
    with pytest.raises(RuntimeError, match='closed'):
        second.predict(features(1))


@pytest.mark.parametrize('marker,message', [(-1, 'injected device failure'), (-2, 'exited|disconnected')])
def test_device_failure_reaps_both_processes(dual_runtime, marker, message):
    backend = make_backend()
    data = features(1)
    data[0, 0, 0, 0] = marker
    with pytest.raises((RuntimeError, EOFError), match=message):
        backend.predict(data)
    assert dual_runtime.closed
    assert all(not p.is_alive() for p in dual_runtime.processes.values())
    backend.close()


def test_timeout_reaps_processes(dual_runtime):
    backend = make_backend()
    backend.prepare(3)
    data = features(1)
    data[0, 0, 0, 0] = -3
    with pytest.raises(TimeoutError):
        dual_runtime.call('predict', {'gpu': (backend._keys[3], data)}, timeout=.05)
    assert all(not p.is_alive() for p in dual_runtime.processes.values())
    backend.close()


@pytest.mark.skipif(os.environ.get('TRANSFORMER_GO_TEST_SHARED_MEMORY') != '1', reason='shared memory requires OS access')
def test_shared_input_reuse_growth_and_unlink(dual_runtime):
    from multiprocessing.shared_memory import SharedMemory
    dual_runtime.shared_inputs = True
    backend = make_backend()
    for n in (16, 128, 193, 1):
        actual = backend.predict_search(features(n))
        assert set(actual) == {'policy_logits', 'value_logits', 'score_mean'}
        for value in actual.values():
            np.testing.assert_array_equal(value[:, 0], np.arange(n) + 3)
    names = [memory.name for memory in dual_runtime._input_memory.values()]
    assert names
    backend.close()
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)


def test_equal_finish_time_prefers_less_device_work():
    sizes = [1, 8, 16, 32, 64]
    costs = {'ane': {1: 1, 8: 2, 16: 3, 32: 4, 64: 5},
             'gpu': {1: .5, 8: 1, 16: 2, 32: 3, 64: 4}}
    # 40..64 ANE rows all finish in 5 units. 64/64 avoids an extra GPU call.
    assert choose_split(128, sizes, costs, minimize_work=True) == 64


@pytest.mark.skipif(os.environ.get('TRANSFORMER_GO_TEST_SHARED_MEMORY') != '1', reason='shared memory requires OS access')
@pytest.mark.parametrize('marker', [-1, -2])
def test_shared_input_failure_unlinks_buffers(dual_runtime, marker):
    from multiprocessing.shared_memory import SharedMemory
    backend = make_backend()
    dual_runtime.shared_inputs = True
    backend.predict(features(16))
    names = [memory.name for memory in dual_runtime._input_memory.values()]
    data = features(1)
    data[0, 0, 0, 0] = marker
    with pytest.raises(RuntimeError):
        backend.predict(data)
    assert dual_runtime.closed
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
    backend.close()


def test_search_output_filter_keeps_values_and_validates_omitted_heads():
    from transformer_go.coreml_dual import _predict, SEARCH_OUTPUT_NAMES
    calls = []
    invalid = False
    def predict(inputs):
        calls.append(inputs['features'])
        values = inputs['features'][:, 0, 0, 0].copy()
        result = {name: values[:, None].copy() for name in OUTPUT_NAMES}
        if invalid:
            result['ownership_logits'][:] = np.nan
        return result
    models = {4: SimpleNamespace(predict=predict)}
    inputs = features(4)
    full, _ = _predict(models, inputs)
    compact, _ = _predict(models, inputs, SEARCH_OUTPUT_NAMES)
    assert set(compact) == set(SEARCH_OUTPUT_NAMES)
    for name in compact:
        np.testing.assert_array_equal(compact[name], full[name])
    assert np.shares_memory(calls[0], inputs)  # full batch needs no padding copy
    inputs[:] = 99
    np.testing.assert_array_equal(compact['score_mean'][:, 0], np.arange(4))
    invalid = True
    with pytest.raises(RuntimeError, match='ownership_logits'):
        _predict(models, inputs, SEARCH_OUTPUT_NAMES)
