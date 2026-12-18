"""Create isolated ablations, compare fixed openings and audit outcome generalization."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from transformer_go.checkpoint import load_checkpoint, model_version
from transformer_go.config import from_dict, load_config
from transformer_go.evaluate import _play_evaluation_game
from transformer_go.search import Evaluator
from transformer_go.sgf import dumps, parse
from transformer_go.train import losses
from transformer_go.validation import features_for, validate_games
from transformer_go.data import read_shard


def presets(args):
    base = load_config(args.config).to_dict()
    catalog = yaml.safe_load(args.catalog.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    for name, overrides in catalog.items():
        raw = {**base}
        for section, values in overrides.items():
            raw[section] = {**base[section], **values}
        cfg = from_dict(raw)
        (args.output/f"{name}.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))


def paired(args):
    base, trial = load_config(args.config), load_config(args.trial)
    if (base.board_size,base.komi,base.rules,base.search.simulations) != (
            trial.board_size,trial.komi,trial.rules,trial.search.simulations):
        raise ValueError("need identical board, rules, komi and search budgets")
    if args.pairs <= 0 or args.plies < 0:
        raise ValueError("invalid paired match budget")
    roots = sorted(args.openings.glob("*.sgf"))
    openings = {}
    rng = np.random.default_rng(args.seed)
    for ix in rng.permutation(len(roots)):
        nodes = parse(roots[ix].read_text())
        n = base.board_size
        if int(nodes[0]["SZ"][0]) != n or len(nodes)<=args.plies:
            continue
        points = [node["W" if i%2 else "B"][0] for i,node in enumerate(nodes[1:args.plies+1])]
        if any(not p for p in points):
            continue
        line = tuple((ord(p[1])-97)*n+ord(p[0])-97 for p in points)
        openings[line] = roots[ix].name
        if len(openings)==args.pairs:
            break
    if len(openings)<args.pairs:
        raise ValueError("not enough distinct playable openings")
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(seed=args.seed,baseline=model_version(args.baseline),candidate=model_version(args.candidate),
                  base=base.to_dict(),trial=trial.to_dict(),pairs=[],backend=args.backend)
    with ExitStack() as stack:
        def evaluator(path,cfg):
            model, saved, _ = load_checkpoint(path,args.device,selfplay_only=True)
            if saved.model!=cfg.model or saved.board_size!=cfg.board_size:
                raise ValueError("wrong architecture or geometry")
            result = stack.enter_context(Evaluator(model,args.device,backend=args.backend,
                                                     staged_value=cfg.search.calibration))
            result.prepare(cfg.board_size)
            return result
        left,right = evaluator(args.baseline,base),evaluator(args.candidate,trial)
        if model_version(args.baseline)!=report["baseline"] or model_version(args.candidate)!=report["candidate"]:
            raise ValueError("checkpoint changed during load")
        for i,(opening,name) in enumerate(openings.items()):
            points, games = [], []
            start = time.perf_counter()
            for side in (1,-1):
                began = time.perf_counter()
                game = _play_evaluation_game(base,right,left,side,args.seed+i,.05,1600,
                                             opening=opening,candidate_search=trial.search)
                games.append(dict(trial_color=side, seconds=time.perf_counter()-began,
                                  moves=game["moves"], outcome=game["outcome"],
                                  forced_scored=game["forced_scored"], search=game["search_stats"]))
                points.append({"win":1.,"loss":0.}.get(game["outcome"],.5))
                text = dumps(base.board_size,base.komi,game["actions"],game["score"],base.rules,
                             black_name="trial" if side==1 else "base",white_name="base" if side==1 else "trial",
                             move_comments=game["move_comments"])
                (args.output/f"pair-{i:04d}-{side}.sgf").write_text(text)
            report["pairs"].append(dict(opening=name,actions=opening,points=points,games=games,seconds=time.perf_counter()-start))
            scores = np.array([np.mean(p["points"]) for p in report["pairs"]])
            report["mean"] = float(scores.mean())
            if len(scores)>1:
                boot = np.random.default_rng(args.seed).choice(scores,size=(5000,len(scores)))
                report["bootstrap95"] = np.quantile(boot.mean(1),[.025,.975]).tolist()
            (args.output/"match.json").write_text(json.dumps(report,indent=2))
            print(i+1,report["mean"],flush=True)


def freeze(args):
    """Copy one completed round's independent games outside replay, marking them validation-only."""
    from transformer_go.pipeline import selfplay_iteration_seed
    from transformer_go.selfplay import MAX_ATTEMPTS_PER_GAME

    cfg = load_config(args.config)
    first = selfplay_iteration_seed(cfg.seed, args.iteration)
    stop = selfplay_iteration_seed(cfg.seed, args.iteration + 1)
    if args.iteration < 1 or args.count < 1 or args.count * MAX_ATTEMPTS_PER_GAME > stop - first:
        raise ValueError("invalid holdout size or round")
    if args.games.resolve() in args.output.resolve().parents:
        raise ValueError("use a holdout directory outside replay")
    selected = {}
    for path in args.games.glob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
        if first <= meta["seed"] < stop and not meta.get("fork_parent") and meta["source"] == "selfplay":
            if meta["seed"] in selected:
                raise ValueError("duplicate holdout seed")
            selected[meta["seed"]] = path
    if len(selected) != args.count:
        raise ValueError(f"expected {args.count} independent games, found {len(selected)}")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for seed, path in sorted(selected.items()):
        data, meta = read_shard(path)
        if (meta["board_size"], meta["rules"], meta["komi"]) != (cfg.board_size, cfg.rules, cfg.komi):
            raise ValueError("holdout game configuration differs")
        meta["source"] = "holdout"
        target = args.output / path.name
        np.savez_compressed(target, **data, metadata=np.asarray(json.dumps(meta)))
        files[target.name] = model_version(target)
    manifest = {"iteration": args.iteration, "files": files}
    (args.output / "holdout.json").write_text(json.dumps(manifest, indent=2))


def diagnose(args):
    model, cfg, _ = load_checkpoint(args.checkpoint,"cpu",selfplay_only=True)
    if getattr(args, "config", None):
        trial = load_config(args.config)
        if ((cfg.board_size, cfg.rules, cfg.komi, cfg.model)
                != (trial.board_size, trial.rules, trial.komi, trial.model)):
            raise ValueError("diagnostic config differs from checkpoint geometry, rules or model")
        cfg = trial
    cfg.train.validation_positions = args.positions
    paths = sorted(args.games.glob("*.npz"))
    manifest = args.games / "holdout.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text())["files"]
        if expected != {p.name: model_version(p) for p in paths}:
            raise ValueError("holdout files changed")
    if not paths or args.positions < 1 or args.batches < 0 or args.batch_size < 1:
        raise ValueError("need games and positive sampling budgets")
    report = validate_games(paths,{"model":args.checkpoint},cfg)
    report["gradient_norms"] = []
    weights = dict(policy=1.,value=1.,score=cfg.train.score_weight,
                   ownership=cfg.train.ownership_weight,moves=cfg.train.moves_weight)
    rng = np.random.default_rng(492)
    for _ in range(args.batches):
        batch = []
        for i in rng.choice(len(paths),min(args.batch_size,len(paths)),replace=False):
            d,meta = read_shard(paths[i])
            k = rng.integers(len(d["value"]))
            row = {name:v[k] for name,v in d.items()}
            row.setdefault("policy_weight",1.)
            row.setdefault("future_wdl",np.eye(3,dtype=np.float32)[row["value"]])
            batch.append(row)
        data = {key:np.stack([row[key] for row in batch]) for key in batch[0]}
        data["features"] = features_for(model,data["features"])
        t = {k:torch.from_numpy(v) for k,v in data.items()}
        result = losses(model(t["features"],t["legal"]),t,cfg.train)
        norms = {}
        for key,weight in weights.items():
            gradients = torch.autograd.grad(result[key]*weight,tuple(model.parameters()),allow_unused=True,
                                            retain_graph=key!="moves")
            norms[key] = float(sum(g.square().sum() for g in gradients if g is not None).sqrt())
        report["gradient_norms"].append(norms)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name,fn in (("presets",presets),("paired",paired),("freeze",freeze),("diagnose",diagnose)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("--output",type=Path,required=True)
        if fn==presets:
            p.add_argument("--config",default="configs/learning-19x19.yaml")
            p.add_argument("--catalog",type=Path,default=Path("configs/learning-experiments.yaml"))
        if fn==paired:
            for key in ("baseline","candidate","config","trial","openings"):
                p.add_argument("--"+key,type=Path,required=True)
            p.add_argument("--device",default="cpu")
            p.add_argument("--backend",choices=["torch","coreml"],default="torch")
            p.add_argument("--pairs",type=int,default=50)
            p.add_argument("--plies",type=int,default=12)
            p.add_argument("--seed",type=int,default=120)
        if fn==freeze:
            p.add_argument("--config", default="configs/learning-19x19.yaml")
            p.add_argument("--games", type=Path, required=True)
            p.add_argument("--iteration", type=int, required=True)
            p.add_argument("--count", type=int, required=True)
        if fn==diagnose:
            p.add_argument("--config", type=Path, help="override calibration and loss settings")
            p.add_argument("--checkpoint",required=True,type=Path)
            p.add_argument("--games",required=True,type=Path)
            p.add_argument("--positions",type=int,default=10)
            p.add_argument("--batches",type=int,default=3)
            p.add_argument("--batch-size",type=int,default=8)
    args = parser.parse_args()
    args.func(args)


if __name__=="__main__":
    main()
