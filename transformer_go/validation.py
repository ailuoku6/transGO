"""Read-only, pre-update diagnostics on complete games. No training RNG consumption."""
import numpy as np
import torch
from .data import read_shard
from .checkpoint import load_checkpoint, model_version
from .value_calibration import staged_wdl


def features_for(model, x):
    if model.config.channels == 31:
        from ._native import tactical_features
        return tactical_features(x, model.config.move_hints)
    return x


@torch.inference_mode()
def validate_games(paths, checkpoints, config):
    """Average within games first. Related branches are excluded from novel-game metrics."""
    versions = {key: model_version(path) for key, path in checkpoints.items()}
    with torch.random.fork_rng(devices=[]):
        models = {k: load_checkpoint(p, "cpu", selfplay_only=True)[0].eval() for k,p in checkpoints.items()}
    if versions != {key: model_version(path) for key, path in checkpoints.items()}:
        raise ValueError("validation checkpoint changed while loading")
    temperatures = config.search.calibration or (2., 1.5, 1.)
    games = []
    for path in paths:
        data, meta = read_shard(path)
        if meta.get("fork_parent"):
            continue
        if (meta["board_size"], meta["rules"], meta["komi"]) != (config.board_size, config.rules, config.komi):
            raise ValueError("validation data differs from configured board or rules")
        n = len(data["value"])
        count = min(config.train.validation_positions, n)
        if count <= 0:
            raise ValueError("validation needs positive positions")
        idx = ((np.arange(count)+.5)*n/count).astype(int)
        if "policy_weight" in data:
            eligible = np.flatnonzero(data["policy_weight"])
            if len(eligible):
                pi = eligible[((np.arange(min(count,len(eligible)))+.5)*len(eligible)/min(count,len(eligible))).astype(int)]
            else:
                pi = np.array([],int)
        else:
            pi = idx
        ids = np.union1d(idx,pi)
        vi, ti = np.searchsorted(ids,idx), np.searchsorted(ids,pi)
        row = {"game": meta["game_id"], "seed": meta["seed"], "positions": idx.tolist(),
               "outcomes": data["value"][idx].tolist(), "predictions": {}}
        for key, model in models.items():
            x = torch.from_numpy(features_for(model, data["features"][ids]))
            out = model(x, torch.from_numpy(data["legal"][ids]).bool())
            y = torch.from_numpy(data["value"][idx]).long()
            logits = out["value_logits"][vi]
            probs = logits.softmax(-1)
            calibrated = staged_wdl(logits, x[vi], temperatures)
            row["predictions"][key] = {"wdl": probs.tolist(), "calibrated": calibrated.tolist()}
            ownership = out["ownership_logits"][vi].argmax(-1)
            own_target = torch.from_numpy(data["ownership"][idx])
            one_hot = torch.nn.functional.one_hot(y, 3)
            pred = logits.argmax(1)
            values = dict(value_ce=float(torch.nn.functional.cross_entropy(logits,y)),
                          calibrated_ce=float(-calibrated[range(count),y].clamp_min(1e-30).log().mean()),
                          brier=float(((probs-one_hot)**2).sum(1).mean()),
                          calibrated_brier=float(((calibrated-one_hot)**2).sum(1).mean()),
                          ownership_accuracy=float((ownership == own_target).float().mean()),
                          confidence=float(probs.amax(1).mean()),accuracy=float((pred==y).float().mean()),
                          score_mae=float((out["score_mean"][vi]-torch.from_numpy(data["score"][idx])).abs().mean()*x.size(-1)**2))
            if len(pi):
                lp = out["policy_logits"][ti].log_softmax(-1)
                target = torch.from_numpy(data["policy"][pi])
                values.update(policy_ce=float(-(target*lp.masked_fill(~torch.isfinite(lp),0)).sum(1).mean()),
                              policy_top=float((target.argmax(1)==lp.argmax(1)).float().mean()))
            row[key] = values
        games.append(row)
    averages = {}
    for key in models:
        metrics = set().union(*(g[key] for g in games))
        averages[key] = {m:float(np.mean([g[key][m] for g in games if m in g[key]])) for m in sorted(metrics)}
    return {"checkpoints": versions, "temperatures": temperatures, "games":len(games),"skipped_forks":len(paths)-len(games),"averages":averages, "rows":games}
