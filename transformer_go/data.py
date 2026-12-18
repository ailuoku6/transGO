from pathlib import Path
import json
import os
import uuid
from zipfile import ZipFile
import numpy as np
from ._native import Board
from .sgf import parse

SCHEMA_VERSION = 1
ADJUDICATION_VERSION = "katago-boardhistory-v1"
FIELDS = ("features", "legal", "policy", "value", "score", "ownership", "moves_left", "aux_mask")
OLDEST_REPLAY_WEIGHT = 1.0
NEWEST_REPLAY_WEIGHT = 4.0


def _fields(data):
    return FIELDS + tuple(k for k in ("policy_weight", "future_wdl") if k in data)


def validate(data: dict):
    features = data["features"]
    if features.ndim != 4 or features.shape[1] != 21 or features.shape[2] != features.shape[3]:
        raise ValueError("invalid feature schema")
    count, _, n, _ = features.shape
    if count == 0:
        raise ValueError("empty shard")
    shapes = {"legal": (count, n*n+1), "policy": (count, n*n+1), "value": (count,),
              "score": (count,), "ownership": (count, n, n), "moves_left": (count,), "aux_mask": (count,)}
    if "policy_weight" in data:
        shapes["policy_weight"] = (count,)
        if not np.isin(data["policy_weight"], [0, 1]).all():
            raise ValueError("invalid policy weight")
    if "future_wdl" in data:
        shapes["future_wdl"] = (count,3)
        wdl = data["future_wdl"]
        if wdl.shape != (count,3) or (wdl<0).any() or not np.allclose(wdl.sum(1),1):
            raise ValueError("invalid future WDL")
    for key, shape in shapes.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"invalid {key}")
    if not np.isfinite(features).all():
        raise ValueError("nonfinite features")
    if not np.isin(data["legal"], [0, 1]).all() or not data["legal"].any(axis=1).all():
        raise ValueError("invalid legal mask")
    p = data["policy"]
    if (p < 0).any() or not np.allclose(p.sum(-1), 1, atol=2e-3) or (p[~data["legal"].astype(bool)] > 0).any():
        raise ValueError("invalid policy target")
    if not np.isin(data["value"], [0, 1, 2]).all() or not np.isin(data["ownership"], [0, 1, 2]).all():
        raise ValueError("invalid class target")
    if not np.isin(data["aux_mask"], [0, 1]).all() or (data["moves_left"] < 0).any():
        raise ValueError("invalid auxiliary targets")


def write_shard(directory: str | Path, data: dict, metadata: dict) -> Path:
    validate(data)
    if any(metadata.get("search", {}).get(k, 0) for k in ("fast_probability","tail_passes")) and "policy_weight" not in data:
        raise ValueError("mixed search replay requires policy_weight")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    game_id = str(uuid.uuid4())
    metadata = {**metadata, "schema_version": SCHEMA_VERSION,
                "adjudication_version": metadata.get("adjudication_version", ADJUDICATION_VERSION),
                "game_id": game_id}
    path = directory / f"{game_id}.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data, metadata=np.asarray(json.dumps(metadata)))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path


def read_shard(path: str | Path):
    with np.load(path, allow_pickle=False) as shard:
        data = {k: shard[k] for k in _fields(shard.files)}
        meta = json.loads(str(shard["metadata"]))
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported shard schema")
    validate(data)
    if any(meta.get("search", {}).get(k, 0) for k in ("fast_probability","tail_passes")) and "policy_weight" not in data:
        raise ValueError("mixed search replay requires policy_weight")
    return data, meta


def _relabel_legacy_shard(path: Path, data: dict, metadata: dict) -> tuple[dict, dict]:
    """Replay an old self-play SGF and cache corrected KataGo final targets.

    Old samples keep their states and MCTS policies; only outcome-dependent
    labels (WDL, score, ownership) change. The source NPZ/SGF are never edited.
    """
    cache = path.parent / ".adjudication-cache" / path.name
    if cache.exists():
        cached_data, cached_meta = read_shard(cache)
        if (cached_meta.get("game_id") == metadata.get("game_id") and
                cached_meta.get("adjudication_version") == ADJUDICATION_VERSION):
            return cached_data, cached_meta

    sgf_path = path.with_suffix(".sgf")
    if not sgf_path.exists():
        raise ValueError(
            f"legacy replay shard {path} has no matching SGF; cannot recompute KataGo final labels"
        )
    nodes = parse(sgf_path.read_text())
    root = nodes[0]
    n = int(root.get("SZ", [metadata.get("board_size", 0)])[0])
    komi = float(root.get("KM", [metadata.get("komi", 7.5)])[0])
    # The historical SGF writer used RU[Chinese] even when the engine was
    # configured for positional superko. Prefer shard metadata; when absent,
    # retain the original engine default rather than trusting that stale RU.
    rules = metadata.get("rules") or "chinese-area-psk"
    moves = []
    first_player = 1
    for node in nodes[1:]:
        if "B" in node:
            moves.append((1, node["B"][0]))
        elif "W" in node:
            moves.append((-1, node["W"][0]))
        else:
            continue
    if moves and moves[0][0] == -1:
        first_player = -1
    board = Board(n, komi, rules) if first_player == 1 else Board.from_position(
        n, komi, [0] * (n * n), to_play=-1, rules=rules
    )
    actions = []
    for player, coordinate in moves:
        if board.to_play != player:
            raise ValueError(f"SGF turn order mismatch in legacy replay {sgf_path}")
        if not coordinate or coordinate.lower() == "tt":
            action = n * n
        else:
            if len(coordinate) != 2 or not coordinate.isalpha():
                raise ValueError(f"unsupported SGF move in legacy replay {sgf_path}")
            x, y = ord(coordinate[0].lower()) - ord("a"), ord(coordinate[1].lower()) - ord("a")
            if not (0 <= x < n and 0 <= y < n):
                raise ValueError(f"SGF move outside board in legacy replay {sgf_path}")
            action = y * n + x
        board = board.play(action)
        actions.append(action)
    if len(actions) != len(data["value"]) or not board.terminal():
        raise ValueError(f"legacy replay {path} does not contain a complete replayable terminal game")

    formal = board.formal_result()
    winner = int(formal["winner"])
    score = float(formal["score_black"])
    ownership = np.asarray(formal["ownership"], dtype=np.int8).reshape(n, n)
    black_to_play = data["features"][:, 18, 0, 0] > 0.5
    players = np.where(black_to_play, 1, -1).astype(np.int8)
    corrected = {key: value.copy() for key, value in data.items()}
    corrected["value"] = (winner * players + 1).astype(np.int64)
    corrected["score"] = (score * players / (n * n)).astype(np.float32)
    corrected["ownership"] = np.stack([(ownership * player + 1).astype(np.int64) for player in players])
    corrected_meta = {
        **metadata,
        "adjudication_version": ADJUDICATION_VERSION,
        "adjudication_engine": formal["adjudication_engine"],
        "score_black": score,
        "winner": winner,
        "dead_stones": int(np.asarray(formal["dead_stones"], dtype=np.int8).sum()),
        "relabelled_from_adjudication_version": metadata.get("adjudication_version", "legacy-unversioned"),
    }
    validate(corrected)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, **corrected,
            metadata=np.asarray(json.dumps(corrected_meta, separators=(",", ":"))),
        )
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(cache)
    return corrected, corrected_meta


def _training_signature(path: Path):
    # CRC and size are only a fast candidate filter, never proof of equality.
    with ZipFile(path) as archive:
        keys = _fields({Path(n).stem for n in archive.namelist()})
        return tuple((archive.getinfo(f"{key}.npy").CRC,
                      archive.getinfo(f"{key}.npy").file_size) for key in keys)


def _same_training_arrays(first: Path, second: Path) -> bool:
    """Compare all serialized training arrays exactly after a signature match."""
    with ZipFile(first) as left, ZipFile(second) as right:
        if _fields({Path(n).stem for n in left.namelist()}) != _fields({Path(n).stem for n in right.namelist()}):
            return False
        for key in _fields({Path(n).stem for n in left.namelist()}):
            member = f"{key}.npy"
            with left.open(member) as a, right.open(member) as b:
                while True:
                    left_bytes, right_bytes = a.read(1 << 20), b.read(1 << 20)
                    if left_bytes != right_bytes:
                        return False
                    if not left_bytes:
                        break
    return True


def _replay_chunks(directory: str | Path, size: int, max_positions: int):
    """Yield a validated recent window, one shard at a time.

    Shards are read newest first, skipping identical training arrays even when
    their game IDs differ. Selection, legacy relabeling and duplicate handling
    are shared by the materialized public loader and compact training window.
    """
    count, seen, seen_contents = 0, set(), {}
    files = sorted(Path(directory).glob("*.npz"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in files:
        signature = _training_signature(path)
        candidates = seen_contents.get(signature, ())
        if candidates:
            with np.load(path, allow_pickle=False) as shard:
                meta = json.loads(str(shard["metadata"]))
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("unsupported shard schema")
            if meta.get("source") != "selfplay":
                raise ValueError(f"selfplay-only training rejects non-selfplay shard: {path}")
            if any(_same_training_arrays(path, candidate) for candidate in candidates):
                continue
        data, meta = read_shard(path)
        if data["features"].shape[-1] != size:
            continue
        if meta.get("source") != "selfplay":
            raise ValueError(f"selfplay-only training rejects non-selfplay shard: {path}")
        if meta["game_id"] in seen:
            continue
        if meta.get("adjudication_version") != ADJUDICATION_VERSION:
            data, meta = _relabel_legacy_shard(path, data, meta)
        seen.add(meta["game_id"])
        seen_contents.setdefault(signature, []).append(path)
        remaining = max_positions-count
        chunk = {k: v[-remaining:] for k, v in data.items()}
        count += len(chunk["value"])
        yield _Game(chunk, meta.get("fork_parent") or meta["game_id"], meta.get("future_steps"))
        if count >= max_positions:
            break
    if not count:
        raise ValueError(f"no replay positions for {size}x{size} in {directory}")


class _Game(dict):
    def __init__(self, data, family, horizons):
        super().__init__(data)
        self.family, self.horizons = family, horizons


def _sampling_weights(chunks):
    shard_count = len(chunks)
    weights = []
    for rank, chunk in enumerate(chunks):
        progress = rank / max(shard_count - 1, 1)
        weight = NEWEST_REPLAY_WEIGHT + progress * (OLDEST_REPLAY_WEIGHT - NEWEST_REPLAY_WEIGHT)
        weights.append(np.full(len(chunk["value"]), weight, dtype=np.float64))
    return np.concatenate(weights)


def load_replay(directory: str | Path, size: int, max_positions: int, *,
                return_sampling_weights=False):
    """Materialize the validated recent window for array-oriented callers."""
    chunks = list(_replay_chunks(directory, size, max_positions))
    replay = {k: np.concatenate([c[k] for c in chunks]) for k in FIELDS}
    if any("policy_weight" in c for c in chunks):
        replay["policy_weight"] = np.concatenate([
            c.get("policy_weight", np.ones(len(c["value"]), np.float32)) for c in chunks])
    if any("future_wdl" in c for c in chunks):
        replay["future_wdl"] = np.concatenate([
            c.get("future_wdl", np.eye(3,dtype=np.float32)[c["value"]]) for c in chunks])
    if not return_sampling_weights:
        return replay
    return replay, _sampling_weights(chunks)


class _ReplayChunk:
    """Lossless in-memory encoding, without changing NPZ or feature schema.

    Native features have 19 binary planes and two spatially constant planes.
    Noncanonical arrays fall back to their original representation.
    """
    def __init__(self, data):
        self.family = getattr(data, "family", None)
        self.horizons = getattr(data, "horizons", None)
        self.shapes = {key: value.shape[1:] for key, value in data.items()}
        self.dtypes = {key: value.dtype for key, value in data.items()}
        self.arrays = dict(data)
        self.packed_features = self.global_features = None
        features = data["features"]
        binary = features[:, :19]
        constants = features[:, 19:, :1, :1]
        if (np.logical_or(binary == 0, binary == 1).all()
                and np.array_equal(features[:, 19:], np.broadcast_to(constants, features[:, 19:].shape))):
            self.packed_features = np.packbits(binary.reshape(len(features), -1).astype(np.uint8), axis=1)
            self.global_features = constants[:, :, 0, 0].copy()
            del self.arrays["features"]
        for key in ("ownership", "value"):
            values = self.arrays[key]
            # Preserve unusual caller-provided data rather than quantizing it.
            if np.logical_or.reduce((values == 0, values == 1, values == 2)).all():
                self.arrays[key] = values.astype(np.uint8)
        self.nbytes = sum(value.nbytes for value in self.arrays.values())
        if self.packed_features is not None:
            self.nbytes += self.packed_features.nbytes + self.global_features.nbytes

    def __getitem__(self, key):
        return self.arrays[key]

    def take(self, key, indices):
        if key != "features" or self.packed_features is None:
            return self.arrays[key][indices]
        _, n, m = self.shapes["features"]
        result = np.empty((len(indices), 21, n, m), dtype=self.dtypes["features"])
        result[:, :19] = np.unpackbits(self.packed_features[indices], axis=1, count=19*n*m).reshape(-1, 19, n, m)
        result[:, 19:] = self.global_features[indices, :, None, None]
        return result


class ReplayWindow:
    """Keep validated shards in place; only materialize the sampled minibatch.

    Shards are compressed as they are read, avoiding both the full float32
    window and concatenation peak. Sampling preserves historical probabilities.
    """
    def __init__(self, chunks, *, distinct_games=False, stratified_replay=False):
        self.distinct_games = distinct_games
        chunks = self.chunks = [_ReplayChunk(chunk) for chunk in chunks]
        self.ends = np.cumsum([len(chunk["value"]) for chunk in chunks])
        weights = _sampling_weights(chunks)
        probability = weights / weights.sum()
        self.cdf = probability.cumsum()
        self.cdf /= self.cdf[-1]
        self.game_probability = np.diff(np.r_[0., self.cdf[self.ends-1]])
        self.game_probability /= self.game_probability.sum()
        self.starts = np.r_[0, self.ends[:-1]]
        self.strata = []
        if stratified_replay:
            # Age ranges count positions newest first, including split games.
            for lo, hi, share in ((0, 100_000, 5), (100_000, 400_000, 3),
                                  (400_000, 1_000_000, 2)):
                sizes = np.maximum(0, np.minimum(self.ends, hi) - np.maximum(self.starts, lo))
                if sizes.any():
                    self.strata.append((np.maximum(self.starts, lo), sizes, share))
        self.dtypes = {key: np.result_type(*(chunk.dtypes[key] for chunk in chunks)) for key in FIELDS}
        if any("policy_weight" in chunk.arrays for chunk in chunks):
            self.dtypes["policy_weight"] = np.dtype(np.float32)
        if any("future_wdl" in chunk.arrays for chunk in chunks):
            self.dtypes["future_wdl"] = np.dtype(np.float32)
        self.nbytes = sum(chunk.nbytes for chunk in chunks)
        self.outcome_cap = 0
        self.outcome_counts = {}
        self.channels = 21
        self.move_hints = True
        self.draw_counts = np.zeros(len(chunks), dtype=np.int64)

    def configure_training(self, config):
        self.channels = config.model.channels
        self.move_hints = config.model.move_hints
        self.outcome_cap = config.train.outcome_per_phase
        if config.train.future_weight:
            for chunk in self.chunks:
                if "future_wdl" in chunk.arrays and chunk.horizons != config.train.future_steps:
                    raise ValueError("future WDL horizons differ from training config")

    def __len__(self):
        return int(self.ends[-1])

    def sample(self, rng, count):
        if self.strata:
            return self._draw(self._stratified_indices(rng, count))
        # Generator.choice(p=...) builds this same CDF on every call. Cache it
        # once, retaining its random draws and right-sided search semantics.
        if self.distinct_games:
            # Weighted draws without replacement per batch. Small windows
            # start a fresh pass only once all available games were drawn.
            games = len(self.chunks)
            ids = np.concatenate([rng.choice(games, min(count-i, games), replace=False,
                                             p=self.game_probability)
                                  for i in range(0, count, games)])
            return self._draw(rng.integers(self.starts[ids], self.ends[ids]))
        indices = self.cdf.searchsorted(rng.random(count), side="right")
        return self._draw(indices)

    def _draw(self, indices):
        batch = self.take(indices)
        games = self.ends.searchsorted(indices, side="right")
        np.add.at(self.draw_counts, games, 1)
        if self.outcome_cap:
            # Reset once per training window/round. Branches share their parent's quota.
            weights = np.zeros(len(indices), np.float32)
            for i, game in enumerate(games):
                progress = (indices[i] - self.starts[game]) / (self.ends[game] - self.starts[game])
                key = (self.chunks[game].family or int(game), int(3*progress))
                count = self.outcome_counts.get(key, 0)
                if count < self.outcome_cap:
                    weights[i] = 1.
                    self.outcome_counts[key] = count+1
            batch["outcome_weight"] = weights
        if self.channels == 31:
            from ._native import tactical_features
            batch["features"] = tactical_features(batch["features"], self.move_hints)
        return batch

    def _stratified_indices(self, rng, count):
        # One random rounding offset keeps the batch full and quotas unbiased.
        cumulative = np.cumsum([s[2] for s in self.strata])
        cuts = (count * cumulative + rng.integers(cumulative[-1])) // cumulative[-1]
        used = np.zeros(len(self.ends), dtype=bool)
        rows = []
        for (start, sizes, _), quota in zip(self.strata, np.diff(np.r_[0, cuts])):
            weights = sizes.copy()
            weights[used] = 0
            n = min(quota, np.count_nonzero(weights))
            if not n:
                continue
            ids = rng.choice(len(weights), n, replace=False, p=weights / weights.sum())
            used[ids] = True
            age = rng.integers(start[ids], start[ids] + sizes[ids])
            # Each individual game is stored in chronological order.
            rows.extend(self.ends[ids] - 1 - (age - self.starts[ids]))
        # During warm-up, fill short tiers from other unused games first.
        while len(rows) < count:
            available = np.flatnonzero(~used)
            if not len(available):
                used.fill(False)
                continue
            ids = rng.choice(available, min(count - len(rows), len(available)), replace=False)
            used[ids] = True
            rows.extend(rng.integers(self.starts[ids], self.ends[ids]))
        return rng.permutation(np.asarray(rows, dtype=np.int64))

    def take(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError("replay indices must be a one-dimensional in-range array")
        first = self.chunks[0]
        result = {key: np.empty((len(indices), *first.shapes.get(key, (3,) if key=="future_wdl" else ())),
                                dtype=self.dtypes[key]) for key in self.dtypes}
        shard_ids = self.ends.searchsorted(indices, side="right")
        for shard_id in np.unique(shard_ids):
            rows = np.flatnonzero(shard_ids == shard_id)
            offset = self.ends[shard_id - 1] if shard_id else 0
            local = indices[rows] - offset
            chunk = self.chunks[shard_id]
            for key in result:
                if key == "future_wdl" and key not in chunk.arrays:
                    result[key][rows] = np.eye(3,dtype=np.float32)[chunk["value"][local]]
                elif key == "policy_weight" and key not in chunk.arrays:
                    result[key][rows] = 1
                else:
                    result[key][rows] = chunk.take(key, local)
        return result


def load_replay_window(directory: str | Path, size: int, max_positions: int, *,
                       distinct_games=False, stratified_replay=False):
    return ReplayWindow(_replay_chunks(directory, size, max_positions), distinct_games=distinct_games,
                        stratified_replay=stratified_replay)


def transform_spatial(x, symmetry: int):
    result = np.rot90(x, symmetry % 4, axes=(-2, -1))
    return np.flip(result, axis=-1) if symmetry >= 4 else result


def augment(batch: dict, rng, *, copy=True):
    if copy:
        batch = {k: v.copy() for k, v in batch.items()}
    n = batch["features"].shape[-1]
    symmetries = rng.integers(8, size=len(batch["value"]))
    for symmetry in range(8):
        rows = np.flatnonzero(symmetries == symmetry)
        if not len(rows) or symmetry == 0:
            continue
        batch["features"][rows] = transform_spatial(batch["features"][rows], symmetry)
        batch["ownership"][rows] = transform_spatial(batch["ownership"][rows], symmetry)
        for key in ("legal", "policy"):
            batch[key][rows, :-1] = transform_spatial(
                batch[key][rows, :-1].reshape(-1, n, n), symmetry).reshape(len(rows), -1)
    return batch
