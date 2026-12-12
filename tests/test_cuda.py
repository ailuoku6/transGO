"""CPU semantic tests plus opt-in NVIDIA execution/continuation tests."""
from copy import deepcopy
import json
import os

import numpy as np
import pytest
import torch

from transformer_go.config import CUDAConfig, from_dict, load_config, training_configs_match
from transformer_go.model import PolicyValueNet


@pytest.mark.parametrize("size,global_every", [(3, 1), (9, 2), (19, 3)])
def test_sdpa_preserves_heads_masks_and_every_parameter_gradient(size, global_every):
    config = load_config("configs/smoke.yaml")
    config.model.global_every = global_every
    torch.manual_seed(123)
    reference = PolicyValueNet(config.model).train()
    optimized = deepcopy(reference)
    for block in optimized.blocks:
        block.use_sdpa = True
    features = torch.randn(2, 21, size, size)
    legal = torch.ones(2, size * size + 1, dtype=torch.bool)
    legal[:, 0] = False
    expected = reference(features, legal)
    actual = optimized(features, legal)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-6)
    def objective(out):
        return sum(value[..., 1:].square().mean() if name == "policy_logits" else value.square().mean()
                   for name, value in out.items())
    objective(expected).backward()
    objective(actual).backward()
    for (name, a), (_, b) in zip(reference.named_parameters(), optimized.named_parameters()):
        assert a.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, rtol=5e-4, atol=2e-5, msg=name)
    assert reference.state_dict().keys() == optimized.state_dict().keys()


def test_runtime_switches_preserve_learning_protocol_validation():
    saved = load_config("configs/transfer-19x19.yaml")
    requested = deepcopy(saved)
    requested.device = "cuda:1"
    requested.train.backend = "torch"
    requested.cuda.train_precision = "fp32"
    requested.cuda.compile_train = False
    assert training_configs_match(saved, requested)
    for section, key, value in [("train", "batch_size", 128), ("train", "lr", 0.002),
                                ("search", "simulations", 200), ("model", "width", 384)]:
        changed = deepcopy(requested)
        setattr(getattr(changed, section), key, value)
        assert not training_configs_match(saved, changed)
    old = saved.to_dict()
    old.pop("cuda")
    assert from_dict(old).cuda == CUDAConfig()
    requested.cuda.inference_fused_ffn_layers = list(range(1, requested.model.layers))
    assert training_configs_match(saved, requested)


@pytest.mark.parametrize("values", [{"train_precision": "fp8"}, {"train_compile_mode": "typo"},
                                   {"prefetch": "true"}, {"inference_batch_sizes": []},
                                   {"inference_batch_sizes": [16, 8]},
                                   {"inference_batch_sizes": [True]},
                                   {"evaluation_zero_wait_max_games": -1},
                                   {"evaluation_zero_wait_max_games": True},
                                   {"inference_fused_ffn_layers": [-1]},
                                   {"inference_fused_ffn_layers": [2, 1]},
                                   {"inference_fused_ffn_layers": [1, 1]},
                                   {"inference_fused_ffn_layers": [True]}])
def test_cuda_settings_reject_invalid_runtime_contract(values):
    with pytest.raises(ValueError):
        CUDAConfig(**values)


HARDWARE = os.environ.get("TRANSFORMER_GO_TEST_CUDA") == "1" and torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not HARDWARE, reason="set TRANSFORMER_GO_TEST_CUDA=1 on NVIDIA hardware")


@cuda_only
def test_cuda_evaluation_switches_to_zero_wait_once_at_tail(tmp_path):
    from transformer_go.checkpoint import save_checkpoint
    from transformer_go.evaluate import evaluate_parallel

    config = load_config("configs/smoke.yaml")
    config.cuda.compile_inference = False
    config.cuda.shared_memory = config.cuda.fused_inference = True
    config.cuda.async_inference = config.cuda.process_inference = True
    config.cuda.inference_batch_sizes = [1, 4, 8]
    config.cuda.evaluation_zero_wait_max_games = 2
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, PolicyValueNet(config.model), config)
    events = []
    result = evaluate_parallel(config, checkpoint, checkpoint, games=6, workers=2,
                               device="cuda:0", max_moves=4, report=events.append,
                               inference_batch_size=8, inference_wait_ms=2)
    switches = [event for event in events if event["event"] == "evaluation_tail_batching"]
    assert len(switches) == 1
    assert 1 <= switches[0]["pending_games"] <= 2
    assert switches[0]["inference_wait_ms"] == 0.0
    assert any(event["event"] == "evaluation_game" for event in events[:events.index(switches[0])])
    assert result["played"] == 6


def replay_arrays(size=3, count=12):
    from transformer_go._native import Board
    features = np.repeat(Board(size).features()[None], count, axis=0)
    return {"features": features, "legal": np.ones((count, size*size+1), bool),
            "policy": np.full((count, size*size+1), 1/(size*size+1), np.float32),
            "value": np.arange(count, dtype=np.int64) % 3,
            "score": np.zeros(count, np.float32), "ownership": np.ones((count, size, size), np.int64),
            "moves_left": np.ones(count, np.float32), "aux_mask": np.ones(count, np.float32)}


@cuda_only
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_cuda_step_resume_portability_and_nonfinite_rollback(tmp_path, precision):
    from transformer_go.cuda_runtime import CUDALearner
    from transformer_go.checkpoint import save_checkpoint, load_checkpoint
    config = load_config("configs/smoke.yaml")
    config.train.backend = "torch"
    config.cuda.train_precision = precision
    config.cuda.compile_train = False
    config.cuda.tf32 = False
    model = PolicyValueNet(config.model).cuda().train()
    learner = CUDALearner(model, config)
    batch = {k: torch.from_numpy(v).cuda() for k, v in replay_arrays().items()}
    learner.step(batch)
    path = tmp_path / "cuda.pt"
    save_checkpoint(path, model, config, 1, learner, training_state=learner.training_state())
    restored, _, payload = load_checkpoint(path, torch.device("cuda"))
    resumed = CUDALearner(restored.train(), config, payload["optimizer"], payload["training_state"])
    expected, actual = learner.step(batch), resumed.step(batch)
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], rel=2e-4, abs=2e-5)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    assert all(v.device.type == "cpu" for fields in payload["optimizer"]["state"].values()
               for v in fields.values() if torch.is_tensor(v))
    # Ordinary CPU AdamW accepts the exported CUDA optimizer state.
    cpu, _, _ = load_checkpoint(path, torch.device("cpu"))
    torch.optim.AdamW(cpu.parameters()).load_state_dict(payload["optimizer"])
    before = {key: value.clone() for key, value in model.state_dict().items()}
    batch["features"].fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="not updated"):
        learner.step(batch)
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    learner.close()
    resumed.close()


@cuda_only
@pytest.mark.parametrize('fused', [False, True])
def test_cuda_staged_pinned_inputs_preserve_mask_padding_and_outputs(fused):
    from transformer_go.cuda_runtime import CUDAInference
    config = load_config('configs/smoke.yaml')
    config.cuda.compile_inference = False
    config.cuda.inference_precision = 'fp16'
    config.cuda.fused_inference = fused
    config.cuda.inference_batch_sizes = [1, 4]
    runtime = CUDAInference(PolicyValueNet(config.model).cuda().eval(), 'cuda', config.cuda)
    arrays = replay_arrays(count=3)
    arrays['legal'][:, 0] = False
    expected = runtime.evaluate(arrays['features'], arrays['legal'])
    host = torch.zeros((4, *arrays['features'].shape[1:]), pin_memory=True)
    legal = torch.ones((4, arrays['legal'].shape[1]), dtype=torch.bool, pin_memory=True)
    host[:3].copy_(torch.from_numpy(arrays['features']))
    legal[:3].copy_(torch.from_numpy(arrays['legal']))
    actual = runtime.evaluate(arrays['features'], arrays['legal'], pinned_inputs=(host, legal))
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    assert np.all(actual[0][:, 0] == 0)
    runtime.close()


@cuda_only
@pytest.mark.parametrize("prefetch", [False, True])
def test_cuda_prefetch_preserves_batches_and_exact_sampling_rng(prefetch):
    from transformer_go.cuda_runtime import CUDABatches
    from transformer_go.data import ReplayWindow, augment
    replay = ReplayWindow([replay_arrays()])
    a, b = np.random.default_rng(17), np.random.default_rng(17)
    batches = CUDABatches(replay, a, 4, 3, torch.device("cuda"), prefetch)
    try:
        for actual in batches:
            expected = augment(replay.sample(b, 4), b, copy=False)
            for key in actual:
                np.testing.assert_array_equal(actual[key].cpu().numpy(), expected[key])
    finally:
        batches.close()
    assert json.dumps(a.bit_generator.state) == json.dumps(b.bit_generator.state)


@cuda_only
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_cuda_inference_buckets_mask_and_split_match_full_heads(compiled, fused):
    from transformer_go.cuda_runtime import CUDAInference
    from transformer_go.search import Evaluator
    config = load_config("configs/smoke.yaml")
    settings = CUDAConfig(inference_precision="fp32", tf32=False,
                          compile_inference=compiled, inference_batch_sizes=[1, 4], fused_inference=fused)
    model = PolicyValueNet(config.model).cuda().eval()
    backend = CUDAInference(model, torch.device("cuda"), settings)
    backend.prepare(3, [1, 4])
    data = replay_arrays(count=7)
    data["legal"][:, 0] = False
    actual = backend.evaluate(data["features"], data["legal"])
    evaluator = Evaluator(model, torch.device("cuda"), cuda_config=settings)
    _, policy, _, value = evaluator.predict_arrays(data["features"], data["legal"])
    expected = (policy.cpu().numpy(), value.cpu().numpy())
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5)
    assert np.all(actual[0][:, 0] == 0)
    backend.close()
    evaluator.close()


@cuda_only
@pytest.mark.parametrize("compiled", [False, True])
def test_cuda_production_train_and_resume_keeps_budget(tmp_path, compiled):
    from transformer_go.data import write_shard
    from transformer_go.train import train
    from transformer_go.checkpoint import load_checkpoint
    config = load_config("configs/smoke.yaml")
    config.device = "cuda"
    config.cuda.compile_train = compiled
    write_shard(tmp_path / "replay", replay_arrays(), {"source": "selfplay", "board_size": 3,
                "adjudication_version": "katago-boardhistory-v1"})
    model = PolicyValueNet(config.model).cuda()
    path = tmp_path / "model.pt"
    metrics = train(config, model, torch.device("cuda"), tmp_path / "replay", path, 2, report=lambda _: None)
    assert metrics["summary"]["cuda_execution"]["compile"] == compiled
    model, _, payload = load_checkpoint(path, torch.device("cuda"))
    metrics = train(config, model, torch.device("cuda"), tmp_path / "replay", path, 1, payload, report=lambda _: None)
    assert metrics["step"] == 3


def test_sdpa_loss_path_captures_as_one_dynamo_graph():
    # Captures production operations on CPU without requiring a CUDA compiler.
    from transformer_go.train import losses
    config = load_config("configs/smoke.yaml")
    model = PolicyValueNet(config.model).train()
    for block in model.blocks:
        block.use_sdpa = True
    batch = {key: torch.from_numpy(value) for key, value in replay_arrays().items()}
    model._geometry(batch["features"])
    def forward_loss(data):
        return losses(model(data["features"], data["legal"]), data, config.train)
    compiled = torch.compile(forward_loss, backend="eager", fullgraph=True, dynamic=False)
    actual = compiled(batch)
    expected = forward_loss(batch)
    torch.testing.assert_close(actual["total"], expected["total"], rtol=0, atol=0)
    actual["total"].backward()
    assert model.position.weight.grad is not None


def test_tuner_recommends_smallest_valid_batch_near_plateau():
    from benchmarks.cuda_tune import choose_trial
    rows = [{"status": "ok", "validation": {"passed": True}, "batch": count,
             "positions_per_second": rate, "median_seconds": count/rate}
            for count, rate in [(32, 500), (64, 960), (128, 1000), (256, 990)]]
    rows += [{"status": "ok", "validation": {"passed": False}, "batch": 512,
              "positions_per_second": 2000, "median_seconds": .1}]
    assert choose_trial(rows)["batch"] == 64
    assert choose_trial([{"status": "error"}]) is None


@pytest.mark.parametrize('fail_training', [False, True])
def test_tuner_never_installs_a_changed_learning_batch_or_failed_scope(tmp_path, monkeypatch, fail_training):
    from benchmarks import cuda_tune
    import sys
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    def fake_trial(spec, timeout):
        passed = not (fail_training and spec['kind'] == 'train' and spec['batch'] == 8)
        return {'status': 'ok' if passed else 'validation_failed', 'kind': spec['kind'],
                'batch': spec['batch'], 'precision': spec['precision'],
                'compile_mode': spec['compile_mode'], 'validation': {'passed': passed},
                'positions_per_second': 1000 if spec['batch'] > 8 else 100,
                'median_seconds': .1}
    monkeypatch.setattr(cuda_tune, 'run_isolated', fake_trial)
    report_path = tmp_path / 'report.json'
    monkeypatch.setattr(sys, 'argv', ['cuda_tune', '--config', 'configs/smoke.yaml',
        '--train-batches', '64', '--inference-batches', '16', '--precisions', 'bf16',
        '--compile-modes', 'eager', '--output', str(report_path)])
    if fail_training:
        with pytest.raises(SystemExit, match='original learning budget'):
            cuda_tune.main()
        assert not (tmp_path / 'tuned.yaml').exists()
        assert not json.loads(report_path.read_text())['usable']
    else:
        cuda_tune.main()
        tuned = load_config(tmp_path / 'tuned.yaml')
        assert tuned.train.batch_size == 8
        assert tuned.train.lr == load_config('configs/smoke.yaml').train.lr
        assert not tuned.cuda.compile_train
        assert json.loads(report_path.read_text())['best_microbenchmarks']['train']['batch'] == 64


@cuda_only
@pytest.mark.parametrize('transport', [False, True, 'compiled'])
def test_cuda_parallel_two_round_loop_uses_both_models_and_resumes(tmp_path, transport):
    from transformer_go.pipeline import run_pipeline
    from transformer_go.checkpoint import load_checkpoint
    config = load_config('configs/smoke.yaml')
    config.device = 'cuda'
    config.cuda.compile_train = config.cuda.compile_inference = False
    config.cuda.shared_memory = config.cuda.fused_inference = config.cuda.async_inference = bool(transport)
    if transport == 'compiled':
        config.cuda.compile_inference = True
        config.cuda.inference_compile_mode = 'reduce-overhead'
        config.cuda.inference_precision = 'fp16'
        config.cuda.process_inference = True
        config.cuda.inference_queue_depth = 2
    config.cuda.inference_batch_sizes = [1, 4, 8]
    run_pipeline(config, torch.device('cuda'), tmp_path, iterations=2,
                 selfplay_games=2, train_steps=2, eval_games=2,
                 selfplay_workers=2, eval_workers=2,
                 inference_batch_size=8, inference_wait_ms=.5, report=lambda _: None)
    _, _, payload = load_checkpoint(tmp_path / 'learner.pt', torch.device('cpu'))
    assert payload['step'] == 4
    for iteration in (1, 2):
        record = json.loads((tmp_path / f'iteration-{iteration:04d}.json').read_text())
        assert record['training']['cuda_execution']['precision'] == 'bf16'
        assert set(record['evaluation']['inference']) == {'candidate', 'baseline'}
        assert all(stats['positions'] > 0 for stats in record['evaluation']['inference'].values())
