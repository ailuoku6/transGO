import numpy as np
import torch
from ._native import Board, Search
from .config import SearchConfig
from .value_calibration import staged_wdl


class Evaluator:
    # Native MCTS may call evaluate_arrays with owned, contiguous input arrays.
    native_array_protocol = True

    def __init__(self, model, device, *, backend="torch", coreml_batch_size=16,
                 coreml_cache_dir="runs/coreml", coreml_layout="auto", coreml_batching="adaptive",
                 inference_cache_size=0, coreml_execution="dual", cuda_config=None, staged_value=None):
        if coreml_execution not in ("dual", "ane"):
            raise ValueError("coreml_execution must be dual or ane")
        if backend not in ("torch", "coreml"):
            raise ValueError("inference backend must be torch or coreml")
        self.model, self.device = model, device
        self.backend = backend
        self.staged_value = getattr(model, "staged_value", False) if staged_value is None else staged_value
        self.coreml = None
        self.cuda = None
        if backend == "torch" and torch.device(device).type == "cuda":
            from .cuda_runtime import CUDAInference
            self.cuda = CUDAInference(model, device, cuda_config, staged_value=self.staged_value)
        if backend == "coreml":
            from .coreml import CoreMLBackend
            if coreml_batching not in ("fixed", "adaptive"):
                raise ValueError("coreml_batching must be fixed or adaptive")
            if coreml_execution == "dual":
                from .coreml_dual import DualCoreMLBackend
                backend_class = DualCoreMLBackend
            else:
                backend_class = CoreMLBackend
            self.coreml = backend_class(model, coreml_batch_size, coreml_cache_dir,
                                       layout=coreml_layout, adaptive=coreml_batching == "adaptive")
        self.calls = 0
        self.positions = 0
        from .inference_cache import InferenceCache
        self.cache = InferenceCache(inference_cache_size)

    def close(self):
        if self.cuda is not None:
            self.cuda.close()
        if self.coreml is not None:
            self.coreml.close()

    def device_evaluators(self):
        if not hasattr(self.coreml, 'predict_device'):
            return None
        from .coreml_dual import CoreMLDeviceView
        result = {}
        for device in ('ane', 'gpu'):
            evaluator = Evaluator(self.model, self.device, inference_cache_size=self.cache.capacity,
                                  staged_value=self.staged_value)
            evaluator.coreml = CoreMLDeviceView(self.coreml, device)
            evaluator.backend = 'coreml'
            result[device] = evaluator
        return result

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def prepare(self, board_size):
        """Compile before starting workers with bounded RPC request timeouts."""
        if self.coreml is not None:
            self.coreml.prepare(board_size)
        if self.cuda is not None:
            self.cuda.prepare(board_size, self.cuda.settings.inference_batch_sizes)

    @torch.inference_mode()
    def predict(self, boards):
        return self.predict_arrays(np.stack([b.features() for b in boards]),
                                   np.asarray([b.legal_mask() for b in boards], dtype=bool))

    @torch.inference_mode()
    def predict_arrays(self, features, legal, *, search_only=False):
        if getattr(getattr(self.model, "config", None), "channels", 21) == 31 and features.shape[1] == 21:
            from ._native import tactical_features
            features = tactical_features(features, self.model.config.move_hints)
        if self.coreml is None:
            self.model.eval()
            features = torch.from_numpy(features).to(self.device)
            mask = torch.from_numpy(legal).to(self.device, dtype=torch.bool)
            if self.cuda is not None:
                from .cuda_runtime import autocast_context
                with autocast_context(self.cuda.dtype):
                    outputs = self.model(features, mask)
                outputs = {key: value.float() for key, value in outputs.items()}
            else:
                outputs = self.model(features, mask)
        else:
            predict = (getattr(self.coreml, "predict_search", self.coreml.predict)
                       if search_only else self.coreml.predict)
            outputs = {name: torch.from_numpy(value) for name, value in predict(features).items()}
            mask = torch.as_tensor(legal, dtype=torch.bool)
            outputs["policy_logits"] = outputs["policy_logits"].masked_fill(~mask, float("-inf"))
        policies = outputs["policy_logits"].softmax(-1)
        if self.staged_value:
            calibration_features = torch.as_tensor(features, device=outputs["value_logits"].device)
            wdl = staged_wdl(outputs["value_logits"], calibration_features, self.staged_value)
        else:
            wdl = outputs["value_logits"].softmax(-1)
        values = wdl[:, 2] - wdl[:, 0]
        self.calls += 1
        self.positions += len(features)
        return outputs, policies, wdl, values

    def __call__(self, boards):
        return self.evaluate_arrays(np.stack([b.features() for b in boards]),
                                    np.asarray([b.legal_mask() for b in boards], dtype=bool))

    def evaluate_arrays(self, features, legal):
        if self.cache.capacity:
            if self.coreml is not None:
                generation = ("coreml", id(self.coreml))
            else:
                # Direct API users may update a PyTorch model between calls.
                # Invalidate on parameter replacement, mutation or device/dtype changes.
                try:
                    generation = (id(self.model), repr(self.model.config), tuple(
                        (p.data_ptr(), p._version, p.device, p.dtype) for p in self.model.parameters()))
                except RuntimeError:  # inference tensors have no version counter
                    generation = object()
            return self.cache.evaluate(features, legal, self._evaluate_arrays, generation)
        return self._evaluate_arrays(features, legal)

    def _evaluate_arrays(self, features, legal):
        if self.cuda is not None:
            result = self.cuda.evaluate(features, legal)
            self.calls += 1
            self.positions += len(features)
            return result
        outputs, policies, wdl, values = self.predict_arrays(features, legal, search_only=True)
        scores = outputs["score_mean"]
        return (policies.cpu().numpy().astype(np.float32, copy=False),
                values.cpu().numpy().astype(np.float32, copy=False),
                scores.cpu().numpy().astype(np.float32, copy=False))


def analyze_position(board: Board, evaluator, config: SearchConfig, seed=0, score_utility=0.0):
    """Return MCTS plus model shape/value judgment for one position."""
    from .judgment import position_report

    outputs, policies, wdl, values = evaluator.predict([board])
    result = search(board, evaluator, config, seed=seed, score_utility=score_utility)
    own = outputs["ownership_logits"].softmax(-1)[0].cpu().numpy().astype(np.float32)
    prediction = {
        "wdl": wdl[0].cpu().numpy().astype(np.float32),
        "score_mean": float(outputs["score_mean"][0].cpu()),
        "score_logvar": float(outputs["score_logvar"][0].exp().cpu()),
        "moves_left": float(outputs["moves_left"][0].cpu()),
        "ownership": own,
    }
    result["model"] = position_report(board, prediction)
    result["model"]["policy"] = policies[0].cpu().numpy().astype(np.float32).tolist()
    return result


class SearchSession:
    """One game and one model's tree; advance after every actual move."""
    def __init__(self):
        self.tree = None
        self.parameters = None

    def advance(self, action):
        return self.tree.advance(action) if self.tree is not None else False

    def reset(self):
        if self.tree is not None:
            self.tree.reset()

    def prepare(self, config, seed):
        parameters = (config.c_puct, config.virtual_loss, config.fpu_reduction, config.score_scale, config.relative_score)
        if self.tree is None or parameters != self.parameters:
            self.tree = new_tree(config, seed)
            self.parameters = parameters
        self.tree.reseed(seed)
        return self.tree


def new_tree(config, seed):
    return Search(config.c_puct, config.virtual_loss, seed, config.fpu_reduction, config.score_scale, config.relative_score)


def winning_pass(board):
    action = board.size ** 2
    if board.passes and board.legal(action):
        end = board.play(action)
        return end.terminal() and not end.no_result() and end.result() == board.to_play
    return False


def search(board: Board, evaluator, config: SearchConfig, seed=0, noise=False, min_moves=0,
           score_utility=0.0, session=None, *, shaped_noise=False, policy_correction=False):
    if config.winning_pass and board.move_number >= min_moves and winning_pass(board):
        # Exactly one proven terminal edge. Do not report an invented network budget.
        edge = [0] * (board.size ** 2) + [1]
        if session is not None:
            session.reset()
        return dict(visits=edge, policy=edge, selection_policy=edge, selection_weights=edge,
                    action_values=edge, root_priors=edge, value=1., win_value=1., simulations=1,
                    new_simulations=1, reused_simulations=0, new_depth_sum=1, new_max_depth=1, proven_pass=True)
    tree = (new_tree(config, seed) if session is None
            else session.prepare(config, seed))
    schedule = None
    if (config.opening_halving and board.size == 19 and board.move_number == 0
            and config.simulations >= 55 and not any(board.cells)):
        from .opening import OpeningRounds
        schedule = OpeningRounds(seed)
    result = tree.run(
        board, evaluator, config.simulations, config.batch_size,
        config.dirichlet_alpha, config.dirichlet_epsilon if noise else 0.0, min_moves, score_utility,
        reuse=session is not None, shaped_noise=shaped_noise, policy_correction=policy_correction and schedule is None,
        **({"schedule": schedule} if schedule is not None else {}),
    )
    return schedule.finish(result) if schedule is not None else result


def choose_action(policy, temperature: float, rng: np.random.Generator) -> int:
    policy = np.asarray(policy, dtype=np.float64)
    if temperature <= 0:
        return int(policy.argmax())
    logits = np.full_like(policy, -np.inf)
    positive = policy > 0
    logits[positive] = np.log(policy[positive]) / temperature
    probs = np.exp(logits - logits.max())
    return int(rng.choice(len(policy), p=probs / probs.sum()))
