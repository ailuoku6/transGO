import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from transformer_go._native import Board, Search, tactical_features
from transformer_go.config import load_config, SearchConfig
from transformer_go.coreml import ExportNetwork, OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork
from transformer_go.data import ReplayWindow, read_shard
from transformer_go.gating import gatekeeper_decision
from transformer_go.model import PolicyValueNet
from transformer_go.pipeline import run_pipeline
from transformer_go.search import search, winning_pass
from transformer_go.selfplay import TailBudget, future_targets
from transformer_go.value_calibration import staged_wdl
from transformer_go.checkpoint import load_checkpoint, model_version
from scripts.continue_learning import migrate


def test_pass_and_float_threshold():
    assert gatekeeper_decision(55,90,100,.55)=="accepted"
    assert gatekeeper_decision(54.5,90,100,.55)=="pending"
    board = Board(3, .5).play(9)
    assert winning_pass(board)
    result = search(board, None, SearchConfig(winning_pass=True))
    assert result["selection_policy"][-1]==1 and sum(result["visits"])==1
    assert not winning_pass(Board(3,-.5).play(9))
    assert not winning_pass(Board(3,0).play(9))


def test_budget_counter():
    budget = TailBudget(SearchConfig(tail_passes=2,tail_margin=5))
    b = Board(5,-7.5).play(25)
    budget.after_move(b)
    assert not budget.active
    b = b.play(1).play(25)
    budget.after_move(b)
    assert not budget.active
    b = Board(5,-7.5).play(25)
    budget.after_move(b)
    assert not budget.active


def test_pure_value_and_fpu():
    def probe(boards):
        return (np.ones((len(boards),10),np.float32),np.zeros(len(boards),np.float32),
                np.full(len(boards),.1,np.float32))
    result=Search(fpu_reduction=.2,score_scale=4).run(Board(3),probe,4,4,score_utility=.05)
    assert result["win_value"]==0 and result["value"]<0
    assert result["value"]==pytest.approx(-.05*np.tanh(.1*9/4))


def test_future_perspective_and_terminal():
    result=future_targets(np.array([.1,.6,-.2]),np.array([1,-1,1]),np.array([2,0,2]),[1,9])
    np.testing.assert_allclose(result,[[.4,0,.6],[.7,0,.3],[0,0,1]],atol=1e-6)


def test_fitted_keeps_draw_and_late():
    x=torch.zeros(3,21,19,19)
    x[:,20,0,0]=torch.tensor([0,180,300])/361
    logits=torch.tensor([[0.,1.,3.]]).repeat(3,1)
    raw=logits.softmax(1)
    probs=staged_wdl(logits,x,(3.25,1.75,1.))
    torch.testing.assert_close(raw[:,1],probs[:,1])
    torch.testing.assert_close(raw[2],probs[2])
    assert probs[0,2]<probs[1,2]<probs[2,2]


@pytest.mark.parametrize("pool",["attention","mean_max"])
def test_local_sparse_parity_and_pool(pool):
    cfg=load_config("configs/smoke.yaml").model
    a=PolicyValueNet(replace(cfg,pooling=pool)).eval()
    b=PolicyValueNet(replace(cfg,pooling=pool,sparse_local=True)).eval()
    b.load_state_dict(a.state_dict())
    x=torch.randn(2,21,7,7,requires_grad=True)
    expected=a(x)
    got=b(x)
    for k in expected:
        torch.testing.assert_close(got[k],expected[k],atol=1e-5,rtol=1e-5)
    for cls in (ExportNetwork,ChannelFirstNetwork):
        for k,v in zip(OUTPUT_NAMES,cls(b,7,2)(x)):
            torch.testing.assert_close(v,expected[k],atol=1e-5,rtol=1e-5)
    for result in (expected,got):
        result['value_logits'].sum().backward()
    torch.testing.assert_close(a.stem.weight.grad,b.stem.weight.grad,atol=1e-5,rtol=1e-5)


def test_tactical_capture():
    board=Board(3).play(1).play(0)
    x=board.features()[None]
    y=tactical_features(x)
    assert y.shape==(1,31,3,3)
    np.testing.assert_array_equal(y[:,:21],x)
    assert y[0,24,0,0] and y[0,27,1,0]


def test_combined_and_migration(tmp_path):
    cfg=load_config("configs/smoke.yaml")
    cfg.device="cpu"
    source=tmp_path/"old"
    run_pipeline(cfg,torch.device("cpu"),source,selfplay_games=2,train_steps=1,eval_every=4,report=lambda _:None)
    cfg.train=replace(cfg.train,validation_positions=3,outcome_per_phase=1,future_weight=.25,
                      consistency_weight=.1,score_weight=.1,future_steps=[1,2])
    cfg.model=replace(cfg.model,channels=31,pooling="attention",sparse_local=True)
    cfg.search=replace(cfg.search,winning_pass=True,fast_probability=.3,fast_visits=2,
                       tail_passes=2,tail_margin=0,fpu_reduction=.2,score_scale=4)
    target=tmp_path/"new"
    target.mkdir()
    original=source/"learner.pt"
    migrate(original,target/"best.pt",model_version(original),cfg,1)
    a=load_checkpoint(original,"cpu")[0]
    b=load_checkpoint(target/"best.pt","cpu")[0]
    x=Board(3).features()[None]
    torch.testing.assert_close(a(torch.from_numpy(x))["value_logits"],
                               b(torch.from_numpy(tactical_features(x)))["value_logits"])
    run_pipeline(cfg,torch.device("cpu"),target,selfplay_games=3,train_steps=2,eval_games=2,report=lambda _:None)
    rec=json.loads((target/"iteration-0001.json").read_text())
    assert rec["validation"]["games"]==3 and rec["training"]["end_step"]==3
    assert rec["sampling"]["outcomes"] <= 9
    from pathlib import Path
    counts = json.loads(Path(rec["sampling"]["family_counts_path"]).read_text())
    assert sum(r["draws"] for r in counts.values()) == 2 * cfg.train.batch_size
    assert all(max(r["outcomes_per_phase"]) <= 1 for r in counts.values())
    validation = json.loads((target / "validation-0001.json").read_text())
    assert len(validation["rows"][0]["predictions"]["learner"]["wdl"]) == 3
    assert "full_policy_labels_per_hour" in rec["production"]
    data,meta=read_shard(next((target/"replay").glob("*.npz")))
    assert data["features"].shape[1]==21 and "future_wdl" in data
    assert "policy_weight" in data and meta["future_steps"]==[1,2]
    old,_=read_shard(next((source/"replay").glob("*.npz")))
    mixed=ReplayWindow([old,data])
    rows=mixed.take([0,len(old["value"])])
    assert rows["policy_weight"][0]==1
    assert rows["future_wdl"][0,old["value"][0]]==1


def test_tail_trigger_and_reset():
    budget=TailBudget(SearchConfig(tail_passes=2,tail_margin=5))
    b=Board(5,-100).play(25)
    budget.after_move(b)
    assert not budget.active
    b=b.play(1).play(25)
    budget.after_move(b)
    assert budget.active
    budget.after_move(b.play(2))
    assert budget.active
    budget.after_move(Board(5,.5).play(25))
    assert not budget.active


def test_fork_suffix_and_validation(tmp_path):
    from transformer_go.selfplay import generate
    from transformer_go.search import Evaluator
    from transformer_go.sgf import parse
    cfg=load_config("configs/smoke.yaml")
    cfg.search.fork_probability=1.
    model=PolicyValueNet(cfg.model)
    evaluator=Evaluator(model,torch.device("cpu"))
    generate(cfg,evaluator,tmp_path,games=2,seed=1_001_042,min_moves=8,report=lambda _:None)
    paths=generate(cfg,evaluator,tmp_path,games=1,seed=2_001_042,min_moves=8,report=lambda _:None)
    data,meta=read_shard(paths[0])
    assert meta["prefix_moves"]>0 and meta["fork_parent"]
    actions=parse(paths[0].with_suffix(".sgf").read_text())[1:]
    assert len(actions)==meta["prefix_moves"]+meta["moves"]
    assert round(data["features"][0,20,0,0]*9)==meta["prefix_moves"]
    np.testing.assert_allclose((data["features"][:,20,0,0]+data["moves_left"])*9,
                               len(actions), atol=1e-5)


def test_empty_outcome_mask_preserves_policy_and_ownership():
    from transformer_go.train import losses
    cfg=load_config("configs/smoke.yaml")
    model=PolicyValueNet(cfg.model)
    x=torch.zeros(2,21,3,3)
    batch=dict(features=x, legal=torch.ones(2,10,dtype=torch.bool),policy=torch.eye(10)[:2],
               value=torch.tensor([0,2]),score=torch.zeros(2),ownership=torch.ones(2,3,3,dtype=torch.long),
               moves_left=torch.ones(2),aux_mask=torch.ones(2),outcome_weight=torch.zeros(2))
    metrics=losses(model(x),batch,cfg.train)
    assert metrics['value']==metrics['score']==0
    assert metrics['policy']>0 and metrics['ownership']>0
    metrics['total'].backward()
    assert model.value[2].weight.grad.abs().sum()==0


@pytest.mark.skipif(__import__("os").environ.get("TRANSFORMER_GO_TEST_MLX")!="1", reason="optional MLX")
@pytest.mark.parametrize("move_hints", [True, False])
def test_mlx_combined_reference(move_hints):
    import mlx.core as mx
    from transformer_go.mlx_model import MLXTrainingNetwork, mlx_losses
    from transformer_go.train import losses
    cfg=load_config("configs/smoke.yaml")
    cfg.model=replace(cfg.model,channels=31,pooling="attention",sparse_local=True,move_hints=move_hints)
    cfg.train=replace(cfg.train,future_weight=.25,consistency_weight=.3)
    model=PolicyValueNet(cfg.model)
    x=torch.randn(2,31,3,3)
    t=dict(features=x, legal=torch.ones(2,10,dtype=torch.bool),policy=torch.eye(10)[:2],
           value=torch.tensor([0,2]),score=torch.zeros(2),ownership=torch.ones(2,3,3,dtype=torch.long),
           moves_left=torch.ones(2),aux_mask=torch.ones(2),outcome_weight=torch.tensor([0.,1.]),
           future_wdl=torch.tensor([[.1,.2,.7],[.5,0,.5]]))
    expected=losses(model(x),t,cfg.train)
    expected["total"].backward()
    with mx.stream(mx.cpu):
        net=MLXTrainingNetwork(model,3)
        batch={k:mx.array(v.numpy()) for k,v in t.items()}
        def objective(p):
            return mlx_losses(net(p,batch["features"],batch["legal"]),batch,cfg.train)["total"]
        value,grad=mx.value_and_grad(objective)(net.parameters(model))
        np.testing.assert_allclose(float(value),expected["total"].detach().numpy(),atol=1e-5)
        for name,param in model.named_parameters():
            np.testing.assert_allclose(np.array(grad[name]),param.grad.numpy(),atol=2e-5,rtol=5e-4)


@pytest.mark.parametrize("side", [1, -1])
def test_relative_tactics_and_ko(side):
    def position(n, own, opponents):
        cells = [side if i in own else -side if i in opponents else 0 for i in range(n*n)]
        return Board.from_position(n, .5, cells, to_play=side)

    def planes(b):
        return tactical_features(b.features()[None])[0].reshape(31, -1)

    ko = position(5, [1, 5, 11], [6, 2, 8, 12])
    x = planes(ko)
    assert x[21,1] and x[22,5] and x[24,6] and x[25,2] and x[26,12]
    assert x[27,7] and x[28,7]
    recapture = planes(ko.play(7))
    assert not recapture[16,6] and not recapture[27,6] and not recapture[28,6]
    ladder = planes(position(7, [1, 7, 14], [8]))
    assert ladder[29,8] and ladder[30,9] == 1 and ladder[30,2] == -1


def test_relative_score_sign_reuse_and_depth():
    def probe(boards):
        # Same absolute score at root and leaves should cancel in either color.
        return (np.ones((len(boards), 10), np.float32), np.zeros(len(boards), np.float32),
                np.array([b.to_play * .3 for b in boards], np.float32))

    for side in (1, -1):
        tree = Search(relative_score=True, score_scale=4)
        b = Board.from_position(3, .5, [0]*9, to_play=side)
        result = tree.run(b, probe, 4, 4, score_utility=.05, reuse=True)
        assert result["value"] == result["win_value"] == 0
        assert result["new_depth_sum"] == 4 and result["new_max_depth"] == 1
        more = tree.run(b, probe, 6, 2, score_utility=.05, reuse=True)
        assert more["reused_simulations"] == 4 and more["value"] == 0
        assert not tree.advance(int(np.argmax(more["visits"])))
        result = tree.run(b, probe, 4, 4, score_utility=0, reuse=True)
        assert tree.advance(int(np.argmax(result["visits"])))


def test_recovery_search_options():
    from scripts.run_autodl_transfer import compatible_search
    from transformer_go.evaluate import _play_settings
    cfg = load_config("configs/learning-19x19.yaml")
    legacy = _play_settings(cfg, 1600)
    del legacy["search_options"]
    assert compatible_search(legacy, cfg, .05)
    cfg.search.relative_score = True
    assert not compatible_search(legacy, cfg, .05)
    current = _play_settings(cfg, 1600, score_utility=.05)
    assert not current["tree_reuse"] and compatible_search(current, cfg, .05)
    assert _play_settings(cfg, 1600, score_utility=0)["tree_reuse"]
    cfg.search.winning_pass = True
    assert not compatible_search(current, cfg, .05)


def test_frozen_holdout_cannot_train(tmp_path):
    from argparse import Namespace
    from benchmarks.learning import freeze, diagnose
    from transformer_go.data import load_replay_window

    cfg = load_config("configs/smoke.yaml")
    source = tmp_path / "run"
    run_pipeline(cfg, torch.device("cpu"), source, selfplay_games=2, train_steps=1,
                 eval_every=4, report=lambda _: None)
    frozen = tmp_path / "frozen"
    freeze(Namespace(config="configs/smoke.yaml", games=source/"replay", iteration=1,
                     count=2, output=frozen))
    with pytest.raises(ValueError, match="non-selfplay"):
        load_replay_window(frozen, cfg.board_size, 100)
    args = Namespace(checkpoint=source/"best.pt", games=frozen, positions=2, batches=0,
                     batch_size=1, output=tmp_path/"metrics.json")
    diagnose(args)
    assert json.loads(args.output.read_text())["games"] == 2
    next(frozen.glob("*.npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="holdout files changed"):
        diagnose(args)
