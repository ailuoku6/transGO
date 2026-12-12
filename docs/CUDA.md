# Linux NVIDIA CUDA training and inference

This path targets single-GPU RTX 3090 (24 GB), RTX 4090 (24 GB), and RTX 5090
(32 GB). The supplied profiles are starting points, not measured optima. The
implementation was developed on an Apple M5 without an NVIDIA GPU; run the
hardware tests and tuner on the actual machine before a long run. No measured
speedup or long-run playing-strength equivalence is claimed.

## Install and check

Use Linux, a current NVIDIA driver, Python 3.11+, a C++17 compiler, and a current
CUDA-enabled PyTorch wheel. Install PyTorch with the command from
<https://pytorch.org/get-started/locally/> for your system, then install this repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the CUDA PyTorch wheel selected on pytorch.org, before this command.
python -m pip install -e '.[dev]'
transformer-go doctor
TRANSFORMER_GO_TEST_CUDA=1 python -m pytest tests/test_cuda.py -q
```

For RTX 5090, use a wheel with CUDA 12.8 or newer and `sm_120` support. Merely
installing a system CUDA toolkit does not upgrade the kernels shipped inside
PyTorch. `doctor` prints device names, compute capabilities, wheel CUDA version,
VRAM, and compiled architecture list. Runtime setup rejects an old Blackwell
wheel rather than failing later inside a kernel.

## What executes on CUDA

- FP32 canonical weights and Adam moments, BF16 autocast by default; FP16 and
  FP32 selectable separately for learner and inference. FP16 saves/restores its
  GradScaler. BF16 needs no scaler.
- Explicit QKV + PyTorch SDPA reuses the exact MHA parameter names. Its boolean
  mask is inverted deliberately: MHA True blocks, SDPA True allows. Local
  layers retain the 5x5 Chebyshev neighborhood and pass isolation. PyTorch
  chooses eligible fused attention kernels; arbitrary local masks may require
  other SDPA kernels. This implementation does not claim every layer uses Flash.
- All losses run in FP32, including policy masking, score Gaussian/Student-t
  likelihoods, ownership and auxiliary reductions. Every step checks all losses
  and the clipped gradient norm before any parameter update; nonfinite values
  fail the run instead of silently corrupting a checkpoint. This intentional
  CPU readback bounds execution overlap but preserves the update guard.
- CUDA fused AdamW and `torch.compile(fullgraph=True, dynamic=False)` for the
  forward/loss. Compilation errors surface; there is no silent eager/CPU path.
- One bounded producer prepares the next CPU batch and transfers pinned tensors
  on a dedicated CUDA stream. Exactly the requested number of batches is drawn;
  normal completion does not consume an extra replay RNG sample. Sampling
  probabilities, augmentation order, loss logs and learning budget are retained.
- Inference compiles only policy/WDL/score results for search. Aux heads remain
  available through the full prediction API. Static batch buckets reuse pinned
  and device buffers, pad only tail rows and split requests beyond the cap.
  Mask, softmax, WDL combination and packed search response use FP32. One D2H
  transfer returns policy/value/score.
- Torch centralized batching flushes immediately when a compatible CUDA batch
  reaches its row limit. CPU search subprocesses each use one Torch thread.
  The service still uses synchronous requests per worker; more independent
  games supply larger batches. This is not an asynchronous learner/actor system.

`reduce-overhead` and `max-autotune` are available for experiments with
Inductor/CUDA Graphs; explicit standalone CUDA Graph capture is not implemented.
Support and benefit depend on kernels and PyTorch. Default compilation mode is
`default` to avoid assuming graph capture wins at every checkpoint transition.
First-time compilation and warmup can dominate a short 200-step training phase.
The tuner reports startup separately, so compare total phase time as well.

## Profiles and initial concurrency

| GPU | Config | Inference cap | Initial selfplay/eval workers | Initial wait |
| --- | --- | ---: | ---: | ---: |
| 3090 | `configs/cuda-3090-19x19.yaml` | 128 | 16 / 16 | 1 ms |
| 4090 | `configs/cuda-4090-19x19.yaml` | 256 | 32 / 32 | 0.5 ms |
| 5090 | `configs/cuda-5090-19x19.yaml` | 512 | 32 / 32, test 48/64 if CPU permits | 0.5 ms |

All profiles keep training batch32, LR 1e-4, 400 visits and 16 leaves per game.
The GPU's highest-throughput training batch is reported separately; changing
that batch changes the learning protocol. 200 steps at batch256 consume eight
times the samples of 200 steps at batch32. Reducing steps changes update count.
No automatic LR scaling or training-budget change is performed.

Tune CPU resources, not just GPU utilization. At 16 leaves per game, 16 workers
can supply at most about 256 rows before splitting by model, geometry, roots,
tails or readiness. Evaluation has two model keys and usually smaller batches.
Large caps cannot manufacture pending rows. Do not oversubscribe shared vCPUs
until measuring a benefit. Both 3090 and 4090 have 24 GB; their maximum feasible
batch is not determined by their relative TFLOPS. Local masked SDPA memory and
kernel selection can limit it. 5090's additional VRAM also does not prove a
512-row batch is fastest.

## Tune on each target GPU

Run without other GPU jobs. First do a small sweep; expand only promising modes.
Use real weights and a real selfplay replay directory for a useful numerical
check. Without replay the tuner uses synthetic targets and labels that fact.
Every trial is isolated in a subprocess; OOM/compile failures are recorded and
excluded from selection. Model weights, replay and loop artifacts are read-only.
Only diagnostic report/tuned YAML files are written.

```bash
python -m benchmarks.cuda_tune \
  --config configs/cuda-4090-19x19.yaml \
  --checkpoint runs/transfer-19x19/learner.pt \
  --data runs/transfer-19x19/replay \
  --train-batches 32 64 128 256 \
  --inference-batches 16 32 64 128 256 512 \
  --precisions bf16 fp32 --compile-modes eager default \
  --warmup 3 --repetitions 15 \
  --output runs/cuda-4090/report.json
```

Then measure real tree-reusing MCTS prefixes for **both** selfplay and two-model
routing. This sweep can take hours: each worker/wait/cap combination is a fresh
process with model warmup, and both phases run separately.

```bash
python -m benchmarks.cuda_tune \
  --config runs/cuda-4090/tuned.yaml \
  --checkpoint runs/transfer-19x19/learner.pt \
  --data runs/transfer-19x19/replay \
  --train-batches 32 --inference-batches 64 128 256 \
  --precisions bf16 --compile-modes default \
  --search-workers 8 16 32 --wait-ms 0 0.5 1 2 --moves 32 \
  --output runs/cuda-4090-search/report.json
```

The report includes hardware identity, checkpoint SHA, all failed trials, bounded
forward errors, compiled search-output errors, compiled training gradients vs
FP32 reference, peak allocated/reserved VRAM, startup time and timed samples.
The numerical gate uses probability max error <=0.005, normalized score mean
<=0.003, score logvar <=0.02 and moves <=0.003. Gradient relative L2 <=0.05 and
cosine >=0.99 are diagnostic thresholds, not a guarantee of equal strength.
Candidates failing any applicable gate are excluded. Inference benchmarks include
H2D/softmax/D2H; training includes sampling, augmentation, transfers, all losses,
backward, finite checks, clipping and optimizer; file logging/checkpoint I/O is
excluded. Search prefix wall time includes worker startup and shutdown.

`tuned.yaml` uses the smallest batch within 95% of the best validated measured
inference throughput. Its training execution choices are selected **only from
trials at the original training batch**. Larger training batch winners are
reported, never installed automatically. Search worker/wait recommendations
remain in the report, separately for the two phases. Microbenchmarks cannot
prove the best full-game/iteration setting; confirm the recommendation on full
games and compare `phase_seconds`, valid network rows/sec and moves/sec. Short
prefixes use two frozen identical copies for evaluation routing, not a strength
match between two trained candidates.

Try `--compile-modes eager default reduce-overhead max-autotune-no-cudagraphs
max-autotune` after the first sweep. Avoid launching the full Cartesian grid
blindly: every combination compiles separately. If a requested scope has no passing candidate at the original training batch,
the tuner exits nonzero and does not write a new tuned YAML. Inspect the report
and test the FP32/eager baseline; do not choose a failed faster result. With
`--kinds inference` only, the YAML retains the original, untested training
execution settings; `validated_scopes` identifies exactly what was tested.

## Continue the existing training run

Copy the complete loop directory to the Linux machine, including `best.pt`,
`learner.pt`, replay, seed ledger and completed iteration JSON. Never run two
learners against the same directory. Start with the matching profile; the
following 4090 example supplies concurrency only, leaving all established game,
step, evaluation, min-moves and promotion budgets at the original run's values:

```bash
transformer-go loop --config configs/cuda-4090-19x19.yaml \
  --output runs/transfer-19x19 --iterations 1 \
  --games 64 --steps 200 --eval-games 100 --min-moves 180 \
  --required-candidate-win-prop 0.55 \
  --inference-backend torch --inference-batch-size 256 \
  --inference-wait-ms 0.5 --selfplay-workers 32 --eval-workers 32
```

Those game/gate values are examples from the existing research protocol; verify
they match the run you copied. A fresh empty output directory creates random
weights; it does not import transfer weights automatically.

Device, Torch/MLX backend and the `cuda` execution block may change on resume;
model/rules/board/seed/loss/LR/batch/search settings remain strictly checked.
CUDA checkpoints keep ordinary FP32 tensors and CPU Adam moments with neutral
backend flags, making them loadable by CPU/MPS/MLX. CUDA RNG and FP16 scaler
state are additive fields; CPU/MLX can ignore them. Changing precision/device
can change floating point trajectories, even when all bounded checks pass.

The CUDA settings are ignored by CPU/MPS/Core ML execution. Existing Mac YAML
and CLI commands retain their execution paths. No running training process is
restarted or hot patched by these changes.
