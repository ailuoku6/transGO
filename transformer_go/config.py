from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import yaml


@dataclass
class ModelConfig:
    channels: int = 21
    width: int = 192
    layers: int = 8
    heads: int = 6
    window: int = 5
    global_every: int = 2
    pooling: str = "mean"
    sparse_local: bool = False
    # Zero planes 27, 28 and 30 together, retaining tactical state planes.
    move_hints: bool = True

    def __post_init__(self):
        if self.width < 8 or self.heads < 1 or self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.layers < 1 or self.window < 1 or self.window % 2 == 0 or self.global_every < 1:
            raise ValueError("invalid Transformer configuration")
        if type(self.move_hints) is not bool:
            raise ValueError("move_hints must be boolean")
        if self.channels not in (21, 31):
            raise ValueError("expected 21 base or 31 tactical channels")
        if self.pooling not in ("mean", "mean_max", "attention") or type(self.sparse_local) is not bool:
            raise ValueError("invalid pooling or sparse_local")


@dataclass
class SearchConfig:
    simulations: int = 200
    batch_size: int = 16
    c_puct: float = 1.5
    virtual_loss: float = 1.0
    dirichlet_alpha: float = 0.15
    dirichlet_epsilon: float = 0.25
    temperature_moves: int = 20
    staged_value: bool = False
    fast_probability: float = 0.0
    fast_visits: int = 100
    value_temperatures: list[float] = field(default_factory=lambda: [2., 1.5, 1.])
    winning_pass: bool = False
    fpu_reduction: float = -1.
    score_scale: float = 0.
    relative_score: bool = False
    tail_passes: int = 0
    tail_margin: float = 40.
    tail_fast_probability: float = .8
    fork_probability: float = 0.
    opening_halving: bool = False
    random_opening_probability: float = 0.

    @property
    def calibration(self):
        return tuple(self.value_temperatures) if self.staged_value else False

    def reuse_tree(self, score_utility):
        return not (self.relative_score and score_utility > 0)

    def __post_init__(self):
        if (type(self.opening_halving) is not bool or type(self.winning_pass) is not bool or type(self.relative_score) is not bool or type(self.tail_passes) is not int or self.tail_passes < 0
                or not isinstance(self.value_temperatures, list) or len(self.value_temperatures) != 3
                or not all(type(v) in (int, float) and math.isfinite(v) and v>0 for v in self.value_temperatures)
                or not all(type(v) in (int, float) and math.isfinite(v) for v in
                           (self.fpu_reduction, self.score_scale, self.tail_margin, self.fork_probability,
                            self.tail_fast_probability, self.random_opening_probability))
                or (self.fpu_reduction < 0 and self.fpu_reduction != -1)
                or min(self.score_scale, self.tail_margin)<0 or not 0 <= self.fork_probability <= 1
                or not 0 <= self.random_opening_probability <= 1
                or self.random_opening_probability + self.fork_probability > 1
                or not 0 <= self.tail_fast_probability <= 1):
            raise ValueError("invalid search experiment settings")
        if (type(self.staged_value) is not bool or isinstance(self.fast_probability, bool)
                or not isinstance(self.fast_probability, (float, int))
                or not math.isfinite(self.fast_probability) or not 0 <= self.fast_probability < 1):
            raise ValueError("invalid staged_value or fast_probability")
        if type(self.fast_visits) is not int or self.fast_visits < 1 or (
                (self.fast_probability or self.tail_passes) and self.fast_visits >= self.simulations):
            raise ValueError("fast_visits must be positive and below full search when enabled")


@dataclass
class TrainConfig:
    backend: str = "torch"
    batch_size: int = 128
    lr: float = 0.0002
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    replay_positions: int = 2000000
    distinct_games: bool = False
    stratified_replay: bool = False
    preserve_policy_zeros: bool = False
    score_weight: float = 0.3
    ownership_weight: float = 0.2
    moves_weight: float = 0.1
    # KataGo-inspired calibration for the targets already present in replay.
    policy_soft_weight: float = 0.25
    policy_soft_exponent: float = 0.25
    value_label_smoothing: float = 0.02
    ownership_label_smoothing: float = 0.02
    ownership_neutral_smoothing: float = 0.15
    # Blend Gaussian NLL with a heavy-tailed Student-t score likelihood.
    score_robust_weight: float = 0.25
    score_student_t_df: float = 5.0
    outcome_per_phase: int = 0
    future_weight: float = 0.
    future_steps: list[int] = field(default_factory=lambda: [8, 32, 64])
    validation_positions: int = 0
    monitor_style: bool = False
    consistency_weight: float = 0.

    def __post_init__(self):
        if type(self.monitor_style) is not bool:
            raise ValueError("monitor_style must be boolean")
        if (not all(type(n) is int and n>=0 for n in (self.outcome_per_phase, self.validation_positions))
                or not isinstance(self.future_steps, list) or not self.future_steps
                or not all(type(n) is int and n>0 for n in self.future_steps)
                or not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in
                           (self.future_weight,self.consistency_weight,self.score_weight))
                or self.future_weight>1):
            raise ValueError("invalid outcome supervision settings")
        if type(self.stratified_replay) is not bool:
            raise ValueError("stratified_replay must be boolean")
        if self.stratified_replay and (not self.distinct_games or self.replay_positions != 1_000_000):
            raise ValueError("stratified replay requires distinct games and a 1M position window")
        if type(self.distinct_games) is not bool or type(self.preserve_policy_zeros) is not bool:
            raise ValueError("replay and soft target switches must be boolean")
        if self.backend not in ("torch", "mlx"):
            raise ValueError("training backend must be torch or mlx")
        probabilities = (
            self.value_label_smoothing,
            self.ownership_label_smoothing,
            self.ownership_neutral_smoothing,
            self.score_robust_weight,
        )
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("loss smoothing and blend weights must be in [0,1]")
        if (not math.isfinite(self.policy_soft_weight) or self.policy_soft_weight < 0.0 or
                not math.isfinite(self.policy_soft_exponent) or self.policy_soft_exponent <= 0.0):
            raise ValueError("policy soft weight must be nonnegative and exponent positive")
        if not math.isfinite(self.score_student_t_df) or self.score_student_t_df <= 0.0:
            raise ValueError("score_student_t_df must be positive")


@dataclass
class CUDAConfig:
    """Execution settings; excluded from learning-protocol compatibility."""
    train_precision: str = "bf16"
    inference_precision: str = "bf16"
    tf32: bool = True
    compile_train: bool = True
    compile_inference: bool = True
    train_compile_mode: str = "default"
    inference_compile_mode: str = "default"
    fused_adamw: bool = True
    prefetch: bool = True
    sdpa: bool = True
    shared_memory: bool = False
    fused_inference: bool = False
    async_inference: bool = False
    process_inference: bool = False
    inference_queue_depth: int = 1
    inference_batch_sizes: list[int] = field(default_factory=lambda: [1, 8, 16, 32, 64, 128, 256, 512])
    inference_fused_ffn_layers: list[int] = field(default_factory=list)
    evaluation_zero_wait_max_games: int = 0

    def __post_init__(self):
        for precision in (self.train_precision, self.inference_precision):
            if precision not in ("fp32", "bf16", "fp16"):
                raise ValueError("CUDA precision must be fp32, bf16 or fp16")
        for mode in (self.train_compile_mode, self.inference_compile_mode):
            if mode not in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
                raise ValueError("invalid CUDA compile_mode")
        for name in ("tf32", "compile_train", "compile_inference", "fused_adamw", "prefetch", "sdpa",
                     "shared_memory", "fused_inference", "async_inference", "process_inference"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"cuda.{name} must be boolean")
        if type(self.inference_queue_depth) is not int or not 1 <= self.inference_queue_depth <= 4:
            raise ValueError('CUDA inference_queue_depth must be an integer from 1 to 4')
        if type(self.evaluation_zero_wait_max_games) is not int or self.evaluation_zero_wait_max_games < 0:
            raise ValueError("CUDA evaluation_zero_wait_max_games must be a nonnegative integer")
        if (not self.inference_batch_sizes or
                any(type(n) is not int or n < 1 for n in self.inference_batch_sizes) or
                self.inference_batch_sizes != sorted(set(self.inference_batch_sizes))):
            raise ValueError("CUDA inference_batch_sizes must be positive, sorted and unique")
        if (any(type(index) is not int or index < 0 for index in self.inference_fused_ffn_layers) or
                self.inference_fused_ffn_layers != sorted(set(self.inference_fused_ffn_layers))):
            raise ValueError("CUDA inference_fused_ffn_layers must be nonnegative, sorted and unique")


@dataclass
class Config:
    board_size: int = 9
    komi: float = 7.5
    # KataGo-compatible rule name understood by the native rules engine.
    # Keep the historical default so existing checkpoints and replay shards
    # continue to load without migration.
    rules: str = "chinese-area-psk"
    device: str = "auto"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    cuda: CUDAConfig = field(default_factory=CUDAConfig)

    def __post_init__(self):
        if self.train.consistency_weight and self.rules != "chinese-area-psk":
            raise ValueError("ownership consistency requires chinese-area-psk")
        if (self.search.opening_halving or self.search.random_opening_probability) and self.board_size != 19:
            raise ValueError("opening experiments require 19x19")
        if self.search.staged_value and self.board_size != 19:
            raise ValueError("staged value calibration requires 19x19")
        if not 2 <= self.board_size <= 19:
            raise ValueError("board_size must be in [2,19]")
        if not isinstance(self.rules, str) or not self.rules.strip():
            raise ValueError("rules must be a non-empty string")

    def to_dict(self):
        return asdict(self)


def from_dict(raw: dict) -> Config:
    raw = dict(raw)
    for key, cls in (("model", ModelConfig), ("search", SearchConfig), ("train", TrainConfig), ("cuda", CUDAConfig)):
        raw[key] = cls(**raw.get(key, {}))
    return Config(**raw)


def load_config(path: str | Path) -> Config:
    return from_dict(yaml.safe_load(Path(path).read_text()) or {})


def training_configs_match(saved: Config, requested: Config) -> bool:
    """Permit execution/device switches; keep learning, model and rules strict."""
    left, right = saved.to_dict(), requested.to_dict()
    left["train"].pop("backend")
    right["train"].pop("backend")
    for raw in (left, right):
        raw.pop("device")
        raw.pop("cuda")
        raw["train"].pop("monitor_style")
    return left == right
