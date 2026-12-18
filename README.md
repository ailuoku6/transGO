# transformerGo

[19 路训练实验与验证](docs/learning.md)涵盖搜索校准、混合预算、训练目标、模型迁移、固定留出和换色对局。

采用 AlphaGo Zero 式纯自博弈训练：网络从随机权重启动，训练数据全部来自自身 MCTS 对局。

Python / PyTorch Transformer 策略价值网络，C++17 围棋规则和批量 PUCT 蒙特卡洛树搜索。macOS 默认通过 **PyTorch MPS（Metal GPU）** 运行网络推理和训练，也可选择 **Core ML（GPU + Apple Neural Engine/NPU 双进程）** 进行网络推理；规则和搜索运行在 CPU。`device: auto` 优先选择 MPS，再选择 CUDA、CPU；`device: mps` 会在 Metal 不可用时明确报错。

项目已提供经过纯自博弈训练的 [9×9 v1 发布权重](weights/9x9-v1/README.md)（step 863,500，FP32，约 18.42 MiB），可直接用于人机对弈、GTP 和评估。发布目录包含配置、训练来源、内部晋级评测和 SHA-256 校验值；尚未标定人类段位或外部等级分。`smoke` 配置仍仅用于验证流程。完整研究方案见 [TECHNICAL_PLAN.md](TECHNICAL_PLAN.md)，实现状态见 [IMPLEMENTATION.md](IMPLEMENTATION.md)。

安装后可直接加载仓库中的发布权重：

```bash
.venv/bin/transformer-go play \
  --config weights/9x9-v1/config.yaml --checkpoint weights/9x9-v1/model.pt
```

## 安装

推荐 Apple Silicon、macOS 14+、Python 3.12。需要 Xcode Command Line Tools 中的 Apple Clang。也支持 Linux CPU/CUDA。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
transformer-go doctor
```

本工作区已经创建 `.venv` 并编译扩展，可直接运行 `.venv/bin/transformer-go`。修改 `cpp/native.cpp` 后执行：

```bash
.venv/bin/python setup.py build_ext --inplace
.venv/bin/python -m pytest -q
```

也提供 CMake 构建入口：配置时将 `Python_EXECUTABLE` 指向安装了 pybind11 的虚拟环境 Python。日常开发使用上面的 setuptools 命令即可。

`doctor` 应显示 `mps_available: true`、`selected: mps`。某些执行沙箱不允许枚举 GPU，会显示 CPU；在 macOS 普通终端运行可以区分设备权限问题。程序没有默认启用 MPS CPU 算子回退，防止掩盖不支持的算子。

## Linux NVIDIA CUDA 高吞吐路径

RTX 3090／4090／5090 可使用 CUDA 专用配置、BF16、SDPA、融合 AdamW、编译与预取，以及集中推理批量分档。安装、续训、硬件测试及自动调优命令见 [CUDA 使用说明](docs/CUDA.md)。三种卡的配置是起测值，当前没有 NVIDIA 实测吞吐或长期棋力结论；自动调优保留原训练 batch 和预算。

## Mac NPU / Neural Engine 推理

Apple Silicon、macOS 13+ 可安装可选依赖，在现有推理命令后添加 `--inference-backend coreml`：

```bash
.venv/bin/python -m pip install -e '.[coreml]'
.venv/bin/transformer-go doctor

# 先使用既有权重对照 MPS 与 Core ML；第一次转换/编译发生在预热阶段，不计入搜索耗时。
.venv/bin/transformer-go benchmark --config configs/tiny.yaml \
  --checkpoint runs/zero-9x9/best.pt --inference-backend torch
.venv/bin/transformer-go benchmark --config configs/tiny.yaml \
  --checkpoint runs/zero-9x9/best.pt --inference-backend coreml \
  --coreml-batch-size 16 --coreml-compute-plan

# 原有训练目录可继续接续；训练仍由 config.device 选择 PyTorch/MPS 设备。
.venv/bin/transformer-go loop --config configs/tiny.yaml --output runs/zero-9x9 \
  --iterations 1 --games 64 --steps 1000 --eval-games 200 \
  --inference-backend coreml --coreml-batch-size 16
```

`selfplay`、`eval`、`loop`、`play`、`gtp`、`json-rpc` 和 `benchmark` 均支持这些后端选项。默认仍是 `torch`，旧命令及 checkpoint/replay schema 不变；不需要修改 `device` 为 `npu`。自博弈/评估的并行 CPU worker 仍共用父进程中的集中推理服务。`loop` 当前按阶段执行，训练阶段使用 PyTorch MPS 或 MLX Metal、推理阶段使用 Core ML 双设备；训练和推理仍按阶段执行。

Core ML 推理默认 `--coreml-execution dual`：GPU（`CPU_AND_GPU`）使用独立 linear 导出，NPU（`CPU_AND_NE`）保留 ANE 布局。集中推理服务使用独立设备队列，每设备最多 16 行、一个在途任务；设备返回即可响应对应 worker 并接下一批，不等待另一设备。两个进程使用同一冻结权重版本；评估中的 candidate/baseline 复用这两个进程，按模型键隔离。`--coreml-execution ane` 恢复原单 NPU 路径。两个设置都允许 CPU 参与，不代表设备独占或实时利用率已验证。

并行自博弈/评估按模型和棋盘形状合批，默认每设备批量上限为 `min(16, --coreml-batch-size, --inference-batch-size)`；原命令即使传入 64/128 也会自动使用 16/16 队列。超过服务上限的请求由 worker 分段并恢复原顺序。日志 `scheduler=independent-device-queues`、`device_batch_sizes`、`device_dispatches`、`coreml.gpu_layout=linear` 和 `devices.ane/gpu` 可确认实际路径。异步 `forward_seconds` 是并发设备区间之和，可能超过墙钟，不能当作耗时占比。单进程直接预测 API 仍按预热/在线估计分配设备并同步返回完整结果，物理批量也不超过 16。单设备运行失败或超时会明确报错并回收两个进程，不静默切换计算路径。每个推理阶段结束后释放设备进程，再进入MLX训练。

双设备调度使用请求/完成事件唤醒（`scheduler_wakeup=request-or-completion-event`），不再每轮等待 0.5 ms 轮询。所有 worker 都已有未完成请求时，已有尾批直接获得派发资格；其他情况下仍遵守 `--inference-wait-ms` 合批窗口。单请求派发复用收到的数组，多个请求才拼接。此改动保持模型键隔离和 16/16 上限，不改变搜索预算或晋级规则。新启动的进程生效，运行中的训练不会热更新；本轮队列模拟验证不代表真实 GPU/NPU 或完整对局提速。

Core ML 并行自博弈和评估在只剩最后一局时停止等待合批，日志会记录 `selfplay_tail_batching` 或 `evaluation_tail_batching`。双设备模式中，如果队首小请求还在等待合批，后面已满的单个请求可以先发到空闲设备，队首的等待期限保持不变。单 ANE 模式中，首组请求凑齐完整物理批次后立即派发。以上调度随新进程自动生效，无需调整搜索预算、训练参数或评估频率。

设备选择默认使用预计完成时间（`device_selection=estimated-completion-time`）：按当前模型、棋盘及物理 batch 的预热耗时初始化，之后用实际预测耗时更新。两设备空闲时优先预计更快的设备；待处理请求超过一个批次时保持双设备并行。只剩一个待处理批次时，仅在“快设备剩余时间＋该批预测时间”更短的情况下等待；完成事件或预计完成时刻都会唤醒，超过原估计则立即使用空闲设备。`server_device_waits` 记录选择等待的次数，不是节省时间。缺少有效估计时沿用设备顺序且不主动等待。保持六头导出；新启动或正常续训进程自动使用此策略，运行中的进程不热更新。

C++ MCTS 对内置 `Evaluator` / `RemoteEvaluator` 直接组装连续 features/legal 数组，复用节点已计算的落子合法性，避免逐叶棋盘复制、重复合法着计算和 Python 堆叠。网络 mask 仍保留规则允许的 pass；`min_moves` 只作用于搜索选择。自定义棋盘回调保持兼容，只有显式声明 `native_array_protocol=True` 且提供 `evaluate_arrays` 才进入数组路径。此优化不改变模型、400 次搜索预算或 16/16 调度；CPU 基准使用模拟网络，不能等同于实际 GPU/NPU 对局加速。

MCTS 搜索只从设备进程回传策略、胜负和分数三个输出头，19路返回数组字节量减少约75%；分析/判局接口仍取得完整六头。网络计算和全部输出的有限值检查保持原样。满物理批量直接使用连续输入，尾批继续补齐；`input_bytes` / `returned_bytes` 记录实际输入和返回数组大小。默认仍用管道传输，共享内存实验未显示稳定搜索收益，未默认启用。

首次加载会为两个设备编译/预热所有批量，启动时间和内存高于单设备。GPU与NPU输出存在浮点差异；双设备不承诺与单NPU搜索结果逐位一致，也尚未证明长期棋力非劣。该模式不改变搜索次数、自博弈局数、训练步数或晋级规则。2026-12-06 的两轮 8盘×16手实验中，GPU 独立图＋异步16/16平均85.762→59.896秒，吞吐约+43.2%，这是短对局前缀结果；扩大数值检查存在部分概率差超过0.005，用户已明确要求接入，长期棋力非劣性尚未验证。详见 `.feature_memo/19路训练推理吞吐优化/四方案实测报告.md`。

`doctor.coreml.hardware_eligible` 仅报告平台条件；静态设备计划请使用 `benchmark --coreml-execution ane --coreml-compute-plan`。双设备模式不在父进程额外加载第三个设备运行时，报告执行模式和设备允许集合，不伪装成实时NPU利用率。

推理导出为 FP16 计算、float32 输入/输出，保留全部预测头；合法着 mask、softmax、WDL 价值组合仍在 CPU 执行。`--coreml-batch-size` 默认 16；dual 路径将物理上限限制为 16，ane 路径继续使用指定值。默认 `--coreml-batching adaptive` 在最大值内准备 1、8、16、32 等固定批量，选择能容纳请求的最小模型；超过最大值拆分，尾批也选择小模型，避免把单局请求补成大批。`--coreml-batching fixed` 可恢复全部补齐到最大批量的对照行为。`--inference-batch-size` 是集中服务上限，dual 实际采用它与每设备 16 行上限的较小值。显式开启精确输入缓存时，dual 为每设备分别维护缓存，避免混用不同设备的浮点结果。

默认 `--coreml-layout auto` 对 19 路使用通道优先布局，把线性投影等价改写为 1×1 卷积，保留原 LayerNorm、显式注意力和局部 mask；其他尺寸沿用原布局。`--coreml-layout linear` 可恢复原导出，`channel_first` 可显式选择新布局。新布局使用独立缓存。M5 上的固定权重实测：满批 64 的预测约 198→160 ms；8 worker、400 次搜索的 16 次搜索任务约 24.0→20.0 秒，吞吐约提升 20%，该组搜索策略与价值输出完全一致。局部基准不等于完整对局或每轮训练用时，详见 `.feature_memo/19路训练推理吞吐优化/验证报告.md`。

19路、物理batch64的通道优先导出还会将QKV和前馈门控投影分别执行，去掉16个显式split。固定实际权重的配对单批测量约提升2.5%～3.2%，七种请求长度的六个输出头与旧图逐位一致，三轮8进程MCTS策略和值一致。其他批量继续原图；64批量使用新的缓存指纹，首次有编译成本。低层 `CoreMLBackend(..., split_projections=False)` 可恢复上一版图做对照。算子、局部分块和设备分配的详细实验见 `.feature_memo/19路训练推理吞吐优化/算子级验证报告.md`。

可选 `--inference-cache-size 16384` 启用每个模型独立的精确输入 LRU 缓存，默认 `0` 关闭。键包含全部特征历史、合法动作 mask、shape 和 dtype，条目 payload 上限每模型 128 MiB（Python 对象和临时数组另占内存）；模型更新会失效。真实 19 路八局各 16 手自博弈短测只免除约 5.5% 的网络输入，耗时基本不变，因此不默认启用。不同后端/批量的浮点舍入仍需验证，精确键不等于跨后端数值保证。

10倍目标的追加审计见 `.feature_memo/19路训练推理吞吐优化/10倍目标全链路审计.md`。真实八局各16手前缀约97%的时间在推理forward；当前没有达到端到端10倍。GPU FP16映射有约2.2倍单批候选收益，但输出舍入改变，尚未通过训练非劣性验证；GPU完整FP32更慢。生产默认仍使用已验证的CPU_AND_NE路径。

转换结果默认缓存到 `runs/coreml/`，由权重、模型结构、棋盘尺寸、batch、导出及软件版本区分；可用 `--coreml-cache-dir` 改路径。首次转换和系统编译有额外启动耗时，每轮 candidate 权重变化需要新的转换。并行模式会在启动 worker 前准备模型，避免首次编译耗尽推理 RPC 超时。显式选择 Core ML 时，依赖、平台或预测失败会报错，不会静默切回 PyTorch。

自适应批量会增加首次准备时间与缓存空间；本机首次准备 19 路的 1/8/16/32/64 五种新图约 171 秒，长时间运行时摊薄这项成本。集中推理每约 30 秒输出 `inference_progress`，包含实际批量分布、预测耗时和 Core ML 有效行数/物理执行行数；`iteration-*.json` 记录自博弈、训练、评估的分阶段时间。实际合批已充分时，继续增加 worker 的收益会变小。

本机现有 9x9、192 维/8 层、step 327000 的 best 权重，在空盘、200 次搜索、预热后测量 3 次，MPS 搜索耗时中位数为 0.320 秒，Core ML batch 16 为 0.104 秒（约 3.1 倍）；Core ML 静态计划有 225 个算子首选 Neural Engine。batch 1 中位数约 0.205 秒。此为单一局面和本机的局部基准，不代表完整自博弈/训练吞吐或棋力提升，也没有测量功耗。该次空盘的 policy/value/score 最大绝对误差约为 `3.9e-4 / 9.0e-4 / 2.8e-5`。原始结果在 `.feature_memo/Mac神经网络引擎支持/benchmark.json`。

2026-12-06 对实际 19 路迁移权重验证了 Core ML 原生 SDPA。全层原生 SDPA 虽可转换并映射到 ANE，但带局部 mask 的层在本机运行时未通过数值验证，输出接近全局注意力；因此该路径不用于训练或对弈。保留的 `sdpa_global` 对照路径仅将无 mask 的全局层替换为原生 SDPA，局部层保持显式实现。batch 16/32/64 的多轮交替测量未确认稳定吞吐收益，因此 `--inference-backend coreml` 继续默认使用显式注意力，不自动切换。分块 Query 的内存优化对照也未确认稳定加速。原始测量和结论见 `.feature_memo/19路权重迁移初始化/SDPA验证报告.md`。

已优化默认 Core ML 路径的内存复制：满批输入直接使用连续数组，只有不足批才补零；输出直接写入拥有独立内存的结果数组，省去逐块复制后再次拼接；集中推理和远程响应的单请求路径跳过多余拼接。CPU softmax 微测为几十微秒，当前保留 PyTorch 实现。`--coreml-compute-plan` 包含按算子分类的设备偏好，以及系统提供时的 `estimated_cost_weights`。这些是静态计划和相对成本估算，`runtime_operator_latency_measured: false` 明确表示没有逐算子实测耗时，也不是硬件利用率。`--coreml-layout linear` 可以继续复用原有显式图的缓存。

可复现的原生 SDPA / 分块对照命令（需要 Apple Silicon；`sdpa_global` 需要 macOS 15+）：

```bash
.venv/bin/python -m benchmarks.coreml_attention \
  --checkpoint runs/transfer-19x19/initial.pt \
  --batches 16 32 64 --attention explicit sdpa_global chunked \
  --repetitions 17 --output runs/transfer-19x19/analysis/coreml-attention.json
```

可用 `--sgf PATH` 加入真实棋谱的第 100/200/300 手局面；不提供时只测空盘。该工具不修改训练权重或 replay，先验证各预测头及相对显式实现的概率/分数误差，再交替计时并输出设备计划；验证失败会返回非零状态。启动、转换、设备计划分析与稳定预测计时分开记录。测试期间其他进程若同时使用 ANE，会影响耗时，因此不要把单次结果当作完整自博弈速度。

验证命令：

```bash
.venv/bin/python -m pytest -q
# 需要可访问原生 Core ML 服务的 macOS 终端；普通 CI 默认跳过硬件测试。
TRANSFORMER_GO_TEST_COREML=1 .venv/bin/python -m pytest tests/test_coreml.py -q -k real_coreml
```

本机已用 PyTorch 2.14.1 / coremltools 9.0 验证。coremltools 可能提示该 PyTorch 版本超出其官方测试范围；项目使用固定形状、显式注意力导出绕过已发现的转换问题，升级依赖后应重跑硬件测试。执行沙箱可能限制系统编译缓存或硬件访问，在普通 macOS 终端运行可区分权限问题。

## 先运行最小闭环

```bash
.venv/bin/transformer-go selfplay \
  --config configs/smoke.yaml --output runs/demo/replay --games 2

.venv/bin/transformer-go train \
  --config configs/smoke.yaml --data runs/demo/replay \
  --output runs/demo/model.pt --steps 5

.venv/bin/transformer-go train \
  --config configs/smoke.yaml --data runs/demo/replay \
  --resume runs/demo/model.pt --output runs/demo/model.pt --steps 5
```

`smoke.yaml` 使用 3x3、41,610 参数网络、每步 8 次模拟，以快速验证接口。正式实验使用 `configs/tiny.yaml`：9x9、192 维、8 层、每步 200 次模拟。19x19 从零训练可使用 `configs/zero-19x19.yaml`，见下文；同一网络支持动态尺寸，训练回放每次只采样指定棋盘尺寸。

无需手动串联各步骤的闭环命令：

```bash
.venv/bin/transformer-go loop \
  --config configs/smoke.yaml --output runs/loop-smoke \
  --iterations 1 --games 2 --steps 3 --eval-games 2

.venv/bin/transformer-go loop \
  --config configs/tiny.yaml --output runs/9x9 \
  --iterations 5 --games 16 --steps 200 --eval-games 200
```

`loop` 保存独立的 `best.pt` 与 `learner.pt`：actor 使用 best；learner 不因候选模型未晋级而丢失训练进度。每轮保存 candidate、对局 replay 和评测 JSON。晋级现在采用 KataGo gatekeeper 的 match-point 规则：默认最多 200 盘，candidate 得分为胜局 1 分、和棋/无结果 0.5 分，达到 `--required-candidate-win-prop`（默认 0.5）即可接受，平分晋级；如果剩余对局无论结果如何都不能达到门槛，则提前拒绝，达到门槛也会提前接受。评估从空盘开始，候选黑白双方轮换，关闭根 Dirichlet 噪声，并使用 KataGo gatekeeper 示例的 0.5 到 0.2 温度衰减。Wilson 区间仍作为描述性字段输出，不参与晋级。2 盘 smoke 评测也遵循同一累计得分规则。

如果要复现 KataGo 示例 gatekeeper 的默认门槛，可以使用：

```bash
.venv/bin/transformer-go loop \
  --config configs/tiny.yaml --output runs/zero-9x9 \
  --iterations 500 --games 64 --steps 1000 --eval-games 200 \
  --min-moves 70 --required-candidate-win-prop 0.5
```

`--eval-games 50` 仍然可以用于较快评估；在默认 0.5 门槛下，50 盘完整比赛至少需要 25 个 match points，25 胜 25 负也会晋级。由于 gatekeeper 会提前停止，实际完成的对局数可能小于上限，iteration JSON 的 `played`、`candidate_points`、`target_points`、`stop_reason` 和 `promotion_policy` 是晋级审计依据。

当前闭环按轮执行，并非跨机器异步集群；不要同时对同一个 loop 目录启动多个 learner。

## 从 9x9 best 初始化 19x19

迁移训练使用 `configs/transfer-19x19.yaml`，当前已启用 `train.backend: mlx`：保留 192 维、8 层网络结构，每手 400 次搜索，训练 batch 32、学习率 `1e-4`、replay 窗口 10 万局面。初始化脚本只接受具有纯自博弈来源标记且网络配置完全一致的 checkpoint，完整复制模型参数，并重置优化器和目标阶段的训练步数。

MLX 训练依赖可通过 `.venv/bin/python -m pip install -e '.[mlx,coreml]'` 安装。`train.backend` 可选 `torch` / `mlx`，未指定时保持 `torch`；`transfer-19x19.yaml` 使用 MLX 编译训练和 FP32。`device: auto` 或 `mps` 使用 MLX Metal GPU，`cpu` 仅供参考验证，Metal 不可用会明确报错。

现有 `runs/transfer-19x19` 可直接沿用原 loop 命令，无需重新初始化或转换磁盘权重。续训允许仅切换 `train.backend`，其他配置仍严格检查；加载时转换 AdamW 一阶/二阶矩和步数，保留 replay 抽样随机状态。训练结果仍保存标准 `.pt` 模型和 AdamW 状态，兼容 Core ML、自博弈、评估以及切回 PyTorch。日志中的 `training_backend: mlx`、`device: mlx-gpu` 可确认生效。运行目录的初始化配置快照不代表后来启用的后端，以传入 YAML 和新训练日志为准。

M5 上相同 FP32 batch32 的短测中，MLX compiled 训练步约0.574秒，PyTorch MPS约0.763秒；这不是整轮加速保证。GPU数值和训练轨迹有差异，长期棋力非劣性尚未验证，详见 `.feature_memo/19路训练推理吞吐优化/训练后端迁移评估.md`。

只初始化一次，输出目录必须尚不存在：

```bash
.venv/bin/python scripts/initialize_transfer.py \
  --source runs/zero-9x9/best.pt \
  --config configs/transfer-19x19.yaml \
  --output runs/transfer-19x19
```

脚本会对源权重生成一致的临时快照，再写入新目录的 `best.pt`、`learner.pt` 和供固定基线评测使用的 `initial.pt`，三者初始内容相同；`initialization.json` 记录源路径、SHA-256、9 路训练 step 和完整目标配置，`config.yaml` 保存目标配置快照。源 checkpoint 和 9 路 replay 保持原样，不复制 replay。保留 `training_origin=random_init_selfplay` 表示继承的训练链来自随机初始化的纯自博弈；19 路阶段属于权重迁移，不是独立随机初始化。

初始化完成后，使用每轮 64 局自博弈、200 个训练步、最多 100 局晋级评估的命令启动或接续训练：

```bash
.venv/bin/transformer-go loop \
  --config configs/transfer-19x19.yaml --output runs/transfer-19x19 \
  --iterations 100 --games 64 --steps 200 --eval-games 100 \
  --min-moves 200 --selfplay-workers 2 --eval-workers 2 \
  --selfplay-policy katago --score-utility 0.05 \
  --inference-backend coreml --coreml-batch-size 16 \
  --inference-batch-size 32
```

Core ML 需要 Apple Silicon 和可选依赖；使用 PyTorch 推理时将 `--inference-backend coreml --coreml-batch-size 16` 替换为 `--inference-backend torch`。初始化过程在 CPU 上验证模型和 checkpoint，不启动自博弈、训练或 Core ML 转换。后续可以让新 `best.pt` 对战固定的 `initial.pt`，观察 19 路适应进展。长期训练参数仍需根据实际吞吐及棋力评测调整。

## 19x19 从零训练

`configs/zero-19x19.yaml` 是随机初始化、自博弈训练的起步配置：192 维、8 层、每手 400 次搜索，训练 batch 32、学习率 `2e-4`、近期 replay 窗口 10 万局面。网络结构沿用 9 路实验的规模，所有参数在新运行目录中随机初始化；训练数据全部由该 19 路模型的自博弈产生。

首次启动使用新的输出目录，例如 `runs/zero-19x19`。`loop` 在目录没有 `best.pt` 时随机创建权重，再初始化 learner；不需要导入 checkpoint 或复制 9 路 replay。同一目录再次执行命令会接续已有训练，因此真正重新从零开始时应另选新目录。

先验证一轮完整流程及硬件吞吐：

```bash
.venv/bin/transformer-go loop \
  --config configs/zero-19x19.yaml --output runs/zero-19x19 \
  --iterations 1 --games 8 --steps 50 --eval-games 10 \
  --min-moves 200 --selfplay-workers 2 --eval-workers 2 \
  --selfplay-policy katago --score-utility 0.05 \
  --inference-backend coreml --coreml-batch-size 16 \
  --inference-batch-size 32
```

上例适用于已经安装 Core ML 依赖的 Apple Silicon Mac；使用 PyTorch 推理时将 `--inference-backend coreml --coreml-batch-size 16` 替换为 `--inference-backend torch`。训练设备仍由 YAML 的 `device` 选择，Core ML 仅负责推理。首次 19 路转换和编译需要额外时间。

检查自博弈棋谱、完成一局的耗时、内存占用和 `truncated_game_discarded` 日志后，可在同一目录接续较长的实验：

```bash
.venv/bin/transformer-go loop \
  --config configs/zero-19x19.yaml --output runs/zero-19x19 \
  --iterations 1000 --games 64 --steps 200 --eval-games 100 \
  --min-moves 180 --selfplay-workers 2 --eval-workers 2 \
  --selfplay-policy katago --score-utility 0.05 \
  --inference-backend coreml --coreml-batch-size 16 \
  --inference-batch-size 32
```

这些参数是尚未经过长期 19 路棋力验证的起点。随机网络冷启动时，`--min-moves 200` 用于减少过早 pass，按黑白总手数计数；它不保证局面已经收完，也不约束晋级评估。评估从空盘按正常规则进行，早期模型可能很快双 pass，因此需结合棋谱判断进展。第一轮的 10 盘评估只用于验证闭环，后续晋级也不能代替独立棋力测评。不要把 100 轮视为达到特定棋力的预算；根据新局面产量调整每轮训练步数，避免少量数据被反复拟合。

19 路 10 万局面的原始 float32/整型数组约占 3.3 GiB。训练加载器现在逐棋谱无损压缩到内存：19 个二值特征平面按位存储、两个空间常数平面仅保存原精度常数，类别标签紧凑存储；抽取小批量时还原。现有 replay 测量推算 10 万局面约占 0.284 GiB 数据数组，避免原整窗拼接造成的双份峰值；这不含 MPS 激活、优化器或其他进程。非标准特征会保留原数组，不强制量化。磁盘 NPZ、采样权重、随机数序列和训练目标不变。训练还缓存棋盘几何、按对称分组增强、合并指标回传；默认仍使用 float32。窗口和 worker 数仍应结合设备总内存测量，局部注意力仍使用 dense mask。

空目录下可先运行 `.venv/bin/transformer-go benchmark --config configs/zero-19x19.yaml --inference-backend coreml --coreml-batch-size 16`，测量随机权重的 19 路空盘搜索。训练开始后使用 `--checkpoint runs/zero-19x19/best.pt` 测量实际权重；checkpoint 会覆盖命令行配置中的棋盘及搜索设置。`loop` 续跑只允许 `train.backend` 切换，其余 Config 仍严格校验，因此包括 batch、学习率、搜索次数在内的 YAML 参数应在首次长跑前确定；需要改变时应显式处理 checkpoint 配置，不能只修改 YAML 后直接续跑。`--games`、`--steps`、worker 数和 `--min-moves` 等运行时参数可以在续跑时调整。

## 自博弈探索策略

`selfplay` 和 `loop` 默认使用 `--selfplay-policy katago`。该运行时选项不进入 Config/checkpoint，因此可以接续原来的 `best.pt`、`learner.pt` 和 replay。新策略包含：

- 落子温度从 `0.75` 平滑衰减到 `0.15`，公式为 `T(t)=0.15+0.60×0.5^(t/N)`，`t` 是已落子总手数，`N` 是棋盘边长；9 路半衰期为 9 手。较低温度减少低访问点合计占据大量采样概率的情况，仍保留探索。
- 根节点使用按网络策略塑形的 Dirichlet 噪声，总 concentration 为 `10.83`，一半均匀、一半按截断后的 log policy 分配；混合权重沿用 `search.dirichlet_epsilon`。
- 搜索完成后，参照 KataGo 回顾性修正减少低效探索的选点权重。实际落子从修正权重按温度抽样，训练策略目标则是修正权重直接归一化，**不再按落子温度锐化**。低访问但高价值的候选仍可保留，不设置一刀切的 1% 概率门槛。

这部分对照本地 KataGo `d91ea855` 的 `cpp/configs/training/selfplay1_maxsize9.cfg`、`searchhelpers.cpp`、`searchresults.cpp` 和 `searchexplorehelpers.cpp`。温度/噪声方案取自该示例，权重修正则适配本项目简化 PUCT，是近似移植；尚未移植 LCB、分叉局和廉价搜索等完整训练机制。当前 tiny 配置的 200 次访问预算不变。十轮损失函数对照结果见 [实验报告](runs/ab-loss-coreml-20261029/continuation-10rounds/REPORT.md)：新损失得分率 52.00%，描述性 95% 区间包含 50%，尚不足以确认棋力提升。

原始 `visits`、`policy` 和树复用统计保持搜索的真实访问数；新增 `selection_weights`、`selection_policy` 表示修正后的选点/目标权重。replay 元数据保存 `exploration` 和 `policy_correction_stats`，`game_completed` 也输出平均修正量与单访问点的权重占比。评估/晋级仍用既有无根噪声协议，独立 `eval --temperature 0` 仍选原始最高访问次数。

需要对照旧方案时，在原命令末尾添加 `--selfplay-policy legacy`，恢复前 `search.temperature_moves` 手温度 1、此后 0.1、对称 Dirichlet 噪声和原始访问分布目标。旧 replay 保留原有策略标签，新数据随生成逐步进入 replay window。

本次修改包含 C++ 搜索，需使用重新编译的 native 扩展。运行中的旧 loop 不会热加载新策略；在合适的轮次边界结束后重新启动原命令，默认即使用新策略并接续已有训练状态。

## 每轮训练 loss

`loop` 自动保存 loss，不需要额外参数。例如 `--output runs/zero-9x9`：

```text
runs/zero-9x9/training-loss.csv
runs/zero-9x9/training/iteration-NNNN/steps-起始步数-唯一后缀/steps.jsonl
runs/zero-9x9/training/iteration-NNNN/steps-起始步数-唯一后缀/summary.json
```

- `training-loss.csv`：每次完成训练追加一行，包含轮次、起止训练 step、采样池局面数、`loss_version`，以及各项的整轮均值和最后一步值。训练结束即写入，无需等待评估完成；旧行在公式切换时版本列为空，新实现记录为版本 2。
- `steps.jsonl`：每个训练步记录 `total/policy/value/score/ownership/moves/grad_norm`，逐步 flush；训练中断时已写步骤仍保留。
- `summary.json`：训练和 candidate checkpoint 保存成功后原子写入，包含上述指标的 mean/min/max/last、各损失权重、设备和日志路径；完整轮次的 `iteration-NNNN.json` 也包含该汇总。

续训会创建新的日志子目录。若一轮在评估期间中断、重跑同一轮，CSV 保留不同训练尝试，以起止 step 和 `summary_path` 区分，不覆盖旧日志。训练中途失败的尝试没有 completed summary，也不追加完成行。

单独 `train` 默认写到 `OUTPUT_PARENT/training/OUTPUT_STEM/steps-*`，可通过 `--metrics-dir` 指定目录。终端仍输出训练进度，训练完成时额外输出 `training_summary`。新日志从运行更新后的代码开始记录，旧版本未持久化的逐步 loss 不能从 checkpoint 还原。

各分项 loss 为加权前数值；`total` 是按 summary 中权重求和的优化目标，`grad_norm` 是裁剪前梯度范数。replay 分布会随训练变化，因此 loss 趋势需要结合评估结果判断，不能单凭下降认定棋力提高。

训练目标在现有五个输出头上增加了轻量校准：策略 loss 混合原始 MCTS 软标签 CE 与 `target^0.25` 的低访问量平滑 CE（混合权重 `0.25`）；WDL 标签使用 `0.02` label smoothing；ownership 使用三分类 CE，对中立点额外以 `0.15` 混合“双方归属各半”的软目标；score 使用 `0.75` Gaussian NLL + `0.25` Student-t NLL（自由度 `5`），降低终局分数极端误差对梯度的影响。score、ownership、moves 仍分别乘 `0.3/0.2/0.1`，总目标仍以 policy/value 为主。所有新参数位于 `train` 配置中，可通过 YAML 覆盖；它们只改变损失计算，不改变模型结构或 replay 格式。

正式 `tiny.yaml` 配置默认启用这套损失。它针对现有自博弈标签做稳健性校准，不代表棋力已得到提升；判断训练效果应看固定协议的完整评测，并结合 value/score 校准，而不能仅看训练 loss 数值。

### 一键绘制 loss 曲线

```bash
# 默认读取 runs/zero-9x9/training-loss.csv，生成离线 HTML
python3 scripts/plot_loss.py

# 生成后直接在浏览器打开
python3 scripts/plot_loss.py --open

# 等价的 Makefile 入口
make plot-loss
make plot-loss ARGS="--recent 100 --open"

# 指定其他 run、CSV 或输出路径
python3 scripts/plot_loss.py --root runs/另一个运行目录 --recent 100
python3 scripts/plot_loss.py --csv /path/to/training-loss.csv --output /path/to/loss.html
```

默认输出为 `runs/zero-9x9/analysis/loss-curve.html`；自定义数据源时输出到 CSV 所在目录下的 `analysis/loss-curve.html`。脚本仅使用 Python 标准库，HTML 的数据与绘图代码全部内嵌，无需安装绘图库或联网。也可以直接执行 `./scripts/plot_loss.py`；默认 run 以脚本位置为准，不依赖当前工作目录，显式传入的相对路径则相对于当前工作目录。

曲线包含总 loss 完整历史、最近 50 次训练放大、五个分项 loss 和裁剪前梯度范数；鼠标移动或触摸可查看具体轮次、step 和均值。横轴使用训练 step，重跑产生的同名轮次会分别保留。每次执行读取最新 CSV 快照并原子更新报告，不修改训练日志、权重或训练进程；尚未完成训练的逐步日志不计入曲线，正在追加的最后一条不完整 CSV 记录会暂时跳过并提示。

## 清理旧 checkpoint 和 replay

脚本默认预览 `runs/zero-9x9` 中修改时间早于当前时刻 24 小时的文件，添加 `--delete` 才实际删除：

```bash
.venv/bin/python scripts/cleanup_old_artifacts.py
.venv/bin/python scripts/cleanup_old_artifacts.py --delete
```

清理范围仅为运行目录根部的旧 `.pt`。始终保留根部 `best.pt`、`learner.pt`，并跳过符号链接；`replay/` 下的 `.npz`、`.sgf`，以及评估/观棋目录、训练 loss 和 iteration JSON 均保留。删除前会再次检查文件年龄，已更新的文件跳过。

“一天之前”按滚动 24 小时计算，不是当天零点。可用 `--older-than-hours 48` 改为两天前，或用 `--root runs/另一个运行目录` 指定 run；默认目录相对于脚本位置确定，不依赖启动时的当前目录。输出包含截止时间、文件清单及总字节数。训练、评估或对弈正在使用 checkpoint 时，应等当前进程完成后再执行删除，避免它在后续阶段需要重新读取某个待删除文件。

## 回放精确去重

先暂停读取或写入回放目录的训练进程，再执行预览和删除：

```bash
.venv/bin/python scripts/dedupe_replay.py --replay-dir runs/zero-9x9/replay
.venv/bin/python scripts/dedupe_replay.py --replay-dir runs/zero-9x9/replay --delete
```

脚本以训练数组为准判断重复，忽略每局随机生成的 `game_id` 等元数据。它先用数组 CRC 和大小筛选候选，再逐字节比较全部训练数组；CRC 碰撞不会导致误删。每组优先保留有 SGF 的回放，再保留修改时间较新的回放。默认仅预览；`--delete` 会先在 `analysis/` 写入 JSONL 删除清单，再删除重复的 `.npz`、对应的 `.sgf` 和判定缓存。目录在扫描期间若有回放增删或内容变化，脚本拒绝删除；删除后可再次运行预览确认重复数为零。

## 并行自博弈与评估

```bash
.venv/bin/transformer-go selfplay \
  --config configs/tiny.yaml --checkpoint runs/9x9/best.pt \
  --output data/replay --games 8 --workers 2 --min-moves 40
```

使用 spawn CPU 搜索进程，父进程只加载一份网络并集中合批推理，树和 Go 规则状态仍留在各 worker。同一局里选中着法的子树会升为下一手根节点；保留访问计入该手预算，只补足到 `search.simulations`。不同局面请求按模型和棋盘尺寸合批。并发数默认 1；多进程时可用 `--inference-batch-size` 限制单次推理上限（默认 256 局面），`--inference-wait-ms` 控制合批等待（默认 2 ms）。父进程转发每盘 `game_completed`，并报告推理批次统计和 `inference_summary`。MPS 共享内存的设备适用性、batch 等待和 worker 数需用目标硬件测量。

完整 `loop` 也支持把自博弈和评估分别放入多进程池：

```bash
.venv/bin/transformer-go loop \
  --config configs/tiny.yaml --output runs/zero-9x9 \
  --iterations 500 --games 64 --steps 1000 --eval-games 200 \
  --min-moves 70 --selfplay-workers 2 --eval-workers 2
```

`--selfplay-workers` 控制 CPU 搜索进程数，`--eval-workers` 控制并行评测局数；两者默认都是 `1`，旧命令保持串行兼容。并行模式下父进程分别持有 self-play 网络，或 candidate 与 baseline 两个独立网络；子进程提交 CPU 特征和合法 mask，不加载 GPU 模型。请求按模型分别合批，评测局每走一步都会同时推进两棵搜索树；candidate 的访问统计不会混入 baseline。父进程预先生成黑白轮换与随机种子，并按该顺序汇总 match points，晋级结果不受完成顺序影响。gatekeeper 已经确定结果时，通过进程共享事件通知未计分的棋局，在下一次网络请求前退出；已提交的网络请求会收完响应，推理服务保持运行直到 worker 退出。丢弃局不计入 `played`，晋级门槛和按种子顺序计分的规则不变。

`--inference-batch-size` 和 `--inference-wait-ms` 是并行模式的运行时参数，不写入 checkpoint 配置。`evaluate_parallel` 会在结果中记录每个模型的 forward 数、位置数、最大/平均 batch 和跨 worker 合批次数。树只在同一局、同一模型与完整合法历史匹配时复用；变更 `min_moves`、score utility 或评估器会使旧树失效。若旧树已有的访问超过新预算，保留访问会原样返回，不会为了凑预算丢弃搜索统计。

也可以单独并行评估两个 checkpoint：

```bash
.venv/bin/transformer-go eval \
  --config configs/tiny.yaml --candidate runs/new.pt \
  --baseline runs/zero-9x9/best.pt --games 200 --workers 2 \
  --required-candidate-win-prop 0.5
```

集中合批只在多个 worker 时启用；单 worker 直接调用模型，也会自动复用子树。MPS/Metal 可先从 2～4 个 worker 测量，评估中每个模型要有多个请求同时就绪才能合批。`search.batch_size` 仍控制单树叶子批量，`--inference-batch-size` 是跨局面上限，增大上限本身不保证满批。checkpoint 提供完整的自博弈模型及搜索配置，`--config` 的 device 字段决定本次运行设备。训练器继续在父进程中单进程运行。

## 查看评估棋谱

新的 loop 进程会自动把每盘计分的评估对局保存到输出目录下的
evaluation/iteration-NNNN/match-SEED-唯一后缀/game-NNNN.sgf。
例如输出目录为 runs/zero-9x9 时，棋谱就在其 evaluation 子目录中。
每盘结束后立即写入，evaluation_game 日志含 sgf_path，iteration JSON 的
evaluation.sgf_dir 指向本次比赛目录。SGF 可用支持 SGF 的围棋看谱工具打开。
重跑同一轮会新建比赛目录；并行提前停止后被丢弃、未计分的局不导出。
评估棋谱与 replay 分开，不作为训练数据。

SGF 记录双方 checkpoint 名称及 SHA-256、执色、种子、胜负/目差、搜索预算和温度。
每手注释包含 MCTS 首选坐标、首选访问次数、实际着法访问次数、实际着法是否达到最高访问次数（含并列）。
达到手数上限时会标明 forced_scored 和 move_limit，只保存真实着法，不补造 pass；无结果记录为 Void，和棋为 0。

默认晋级评估关闭根噪声，但仍以 0.5 衰减到 0.2 的温度抽样，因此并非每手都下访问次数最多的点。
想看当前 best 在每手都选择 MCTS 最高访问次数时的棋风，可独立运行两盘观棋对局：

~~~bash
.venv/bin/transformer-go eval \
  --config configs/tiny.yaml \
  --candidate runs/zero-9x9/best.pt \
  --baseline runs/zero-9x9/best.pt \
  --games 2 --workers 2 --temperature 0 \
  --score-utility 0.05 --sgf-dir runs/zero-9x9/inspection
~~~

独立 eval 默认保存到 runs/evaluation，可用 --sgf-dir 改位置。
--temperature 0 只表示当前模型和搜索预算下的访问次数首选，不保证客观最优；也不等于原始网络策略概率最高的点。
该参数仅用于独立诊断，不能与 --required-candidate-win-prop 同时使用，loop 的晋级规则不变。
双方用同一模型、空盘和零温度时，对局可能重复，不适合用这种对局的胜率判断棋力提升。

评估棋谱导出本身只涉及 Python；自博弈策略更新还涉及 native 编译。已经运行的 loop 不会自动加载修改，需在合适的轮次边界退出后重新启动原命令；
新进程会接续已有 checkpoint。此前未保存的评估对局不能直接补回，重新对战属于新生成的棋谱。

## 从零开始的训练路线

空的运行目录会随机初始化网络，随后反复执行：

```text
随机初始化 θ₀
  -> 当前 best 网络 + MCTS 自博弈
  -> 保存 (局面 s, 搜索访问分布 π, 终局胜负 z)
  -> learner 用 replay 数据更新网络
  -> candidate 对战 best
  -> 达到门槛后晋级，继续自博弈
```

无需下载人类棋谱或预训练权重。策略目标来自 MCTS 访问权重（默认经过回顾性修正），价值目标来自实际终局；目数、归属和剩余手数也只从同一盘自博弈生成。最早几轮随机网络可能很弱或频繁 pass，这是冷启动阶段需要用探索、更多对局与评测观察的问题。

```bash
.venv/bin/transformer-go loop \
  --config configs/tiny.yaml --output runs/zero-9x9 \
  --iterations 5 --games 16 --steps 200 --eval-games 200 --min-moves 40 \
  --score-utility 0.05
```

`--min-moves` 只约束自博弈：达到指定的总手数前，搜索会屏蔽 `pass`；如果棋盘上已经没有合法的非 `pass` 落子，则仍允许 `pass` 防止对局卡死。达到该手数后恢复正常双 `pass` 终局。它按黑白双方合计的 ply 计数，例如 `--min-moves 40` 表示前 40 手不能主动 pass，通常最早在第 42 手结束。评测对局不使用此限制，仍按正常规则进行。该参数是运行预算，可以在同一 `loop` 目录续跑时修改；它会写入 replay 元数据和迭代记录，便于审计。

`--score-utility` 把网络的 `score_mean` 以一个很小的权重加入 PUCT 叶节点 utility。默认 CLI 值为 `0.05`，用于让搜索同时关注胜负和归一化目数；它不修改模型结构、checkpoint 配置或已有 replay，可以直接在现有 9x9 目录续跑。设为 `0` 可恢复只有 WDL value 的旧搜索行为。自博弈和评估使用同一个值，避免评测协议不一致；每个 replay shard 和 iteration JSON 都会记录该参数。

同一命令再次运行会续接该目录的 learner/best；用新的空目录开始独立实验。这个命令是启动实验的例子，不能把 5 轮当作达到指定棋力的训练预算。

训练器只接受 `source=selfplay` 的 replay shard，拒绝人类棋谱和来源缺失的数据。用于自博弈或续训的 checkpoint 必须带 `training_origin=random_init_selfplay`。此前旧版本没有记录该标记的 checkpoint 仍可用于对弈/查看，但不会自动进入新的 Zero 训练链；请用新的运行目录从随机权重开始。来源字段是工程追踪记录，不是对外部伪造文件的真实性认证。

SGF 仅用于导出和查看自博弈记录，已移除将外部 SGF 转为训练样本的入口。采用 Transformer 与 KataGo 辅助目标是本项目的结构选择；不使用人类数据的训练原则与 AlphaGo Zero 一致，网络和搜索工程仍是本项目自己的实现。

## 对弈与分析接口

直接使用浏览器与本地引擎对弈：

```bash
.venv/bin/transformer-go play
```

默认从 `runs/` 下选择修改时间最新的 `best.pt`，并使用 checkpoint 自带的棋盘、规则和 200 次 MCTS 搜索配置。终端会显示本机地址，浏览器打开后可改选其他 `best.pt`、`candidate-*.pt`、`learner.pt` 或 checkpoint；切换权重在新对局时生效。可选择黑白、9/13/19 路棋盘和每手搜索预算，默认 200 次，也支持悔棋、停一手、认输、局面分析和 SGF 导出。服务仅监听本机回环地址。

例如指定某个 checkpoint 和端口：

```bash
.venv/bin/transformer-go play --checkpoint runs/closed-loop-v2/best.pt --port 8766
```

对局时引擎每手使用最高访问次数落子；增加搜索预算会增加每手搜索量，但网页显示的网络胜率仍只是模型估计，不是正式棋力评级。终局胜负和目差来自现有 KataGo 规则核心。

GTP 2 标准输入/输出接口：

```bash
.venv/bin/transformer-go gtp --config configs/tiny.yaml --checkpoint runs/9x9/best.pt
```

支持 `boardsize`、`komi`、`clear_board`、`play`、`genmove`、`undo`、`showboard`、`final_score`、`final_status_list alive/dead` 等命令，支持编号和注释。坐标跳过 I 列，例如 `play b D4`。`komi` 在开局前设置；`final_score` 只能在当前规则阶段正式结束后查询（日式规则会经过两轮 encore）。

OGS 9×9 机器人接入已提供本地启动器和锁定版本的官方桥接依赖：

```bash
npm ci --ignore-scripts --prefix integrations/ogs
.venv/bin/python scripts/ogs.py --init
.venv/bin/python scripts/ogs.py --check  # 离线验证，不需要账号或 API Key
# 机器人账号获批后，在 integrations/ogs/ogs.local.json 填写 API Key
.venv/bin/python scripts/ogs.py
```

本地配置已存在时跳过 `--init`。默认读取 `runs/zero-9x9/best.pt`，只接受 9×9、无让子、单局并发、每步/读秒至少 30 秒的不计分挑战；启动时冻结权重并记录指纹。GTP 增加规则同步、剩余用时处理和分批搜索软时限。账号申请、Core ML 设置和兼容补丁见 [OGS 接入说明](integrations/ogs/README.md)。

本地 GUI 可使用逐行 JSON-RPC 2.0 接口：

```bash
.venv/bin/transformer-go json-rpc --config configs/tiny.yaml --checkpoint runs/9x9/best.pt
```

请求示例：

```json
{"jsonrpc":"2.0","id":1,"method":"new_game","params":{"size":9,"komi":7.5}}
{"jsonrpc":"2.0","id":2,"method":"play","params":{"action":30}}
{"jsonrpc":"2.0","id":3,"method":"analyze","params":{}}
```

`analyze` 返回各动作 `visits`、归一化 `policy`、当前玩家视角 `value` 和模拟次数，不自动落子。动作编码为行优先 `row*N+col`，`N*N` 是 pass。此接口是本地进程协议，尚未实现 HTTP 服务。

`analyze` 还返回 `model` 形势报告：`wdl`、`winrate`、`score_mean`、`score_std`、`moves_left`、逐点 `ownership`、ownership 置信度和 `likely_dead` 预测。`likely_dead` 只是网络对“继续合理下棋后的归属”的判断，不会修改棋盘，也不会改变正式胜负。棋局结束后，`state` 会附带 `adjudication`，其中 `winner`、`score_black`、`ownership`、`dead_stones`、`territory` 和 `seki` 全部来自 KataGo `BoardHistory` 规则核心；GTP 还支持 `final_status_list alive|dead|seki`。

## 评测与性能测量

```bash
.venv/bin/transformer-go eval \
  --config configs/tiny.yaml --candidate runs/new.pt \
  --baseline runs/old.pt --games 40

.venv/bin/transformer-go benchmark --config configs/tiny.yaml
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q tests/test_mps.py
```

benchmark 包含一次预热并同步 GPU，报告该配置下的搜索速度、推理调用数和参数量。小棋盘、小 batch 的 Metal 调度成本可能高于 CPU；需要在 9x9/19x19 和实际 batch 下测量，不能用 smoke 数值推断正式吞吐。

搜索复用与集中推理可用 `.venv/bin/python -m benchmarks.search_optimizations --config configs/tiny.yaml --device mps --board-size 9 --simulations 200 --workers 4` 做对照；结果含树复用前后的访问/推理量、单机并行的启动与搜索时间、平均推理 batch 和跨进程合批数。当前工具沙箱若报告 MPS 不可用，可使用 `--device cpu` 验证功能，但不能从 CPU 小盘吞吐推断 GPU 加速。CPU smoke 网络（5x5、8 手、每手 64 模拟、4 worker）只观察到调用 548→138、平均 batch 3.8→15.0，搜索阶段 0.281→0.442 秒；它证明请求确实合并，且说明低负载 CPU 下 IPC/同步成本能抵消合批收益。

## 数据、视角与规则约定

- 默认使用 KataGo `Chinese-OGS` 规则：面积计分、禁止自杀、**位置超级劫（PSK）**、双 pass 终局；`rules: japanese` 使用 KataGo 的 territory + seki tax + 三阶段 encore；也可传 KataGo 的 JSON/legacy rules 字符串。
- C++ 原生规则层直接编译 KataGo 的 `Board`、`BoardHistory`、`Rules` 及其依赖。终局裁定会按 pass-alive/Benson、独立生命区域、seki、死子归属、territory encore、ko/suicide/button 配置计分；网络 ownership 只用于分析预测，不参与正式裁定。完整 KataGo 引擎还包含神经网络、分布式搜索和更多赛事协议，本项目只复用规则核心。KataGo 按许可证随项目一并分发所需源文件，版本和归属见 `cpp/vendor/katago/UPSTREAM.md`。
- C++ 通过 KataGo 的精确棋盘/历史状态保存超级劫和 encore 历史，另提供确定性 Zobrist hash。特征含最近 8 个棋盘、合法点、最近落子、黑方行棋标志、视角贴目和进度，共 21 通道。
- 策略为搜索访问权重分布（`katago` 使用修正权重，`legacy` 使用原始访问次数），胜负类顺序为 `负/和/胜 = 0/1/2`；价值、目数与归属均以样本当前行棋方为视角。
- score 和 moves-left 除以棋盘面积归一化；ownership 是 `对手/中立/当前方 = 0/1/2`。自博弈正常终局样本的 `aux_mask=1`。
- 达到最大手数仍未终局的自博弈局丢弃；不会用强制 pass 制造训练标签。
- 评估 gatekeeper 使用 KataGo 的 `maxMovesPerGame` 风格强制计分：超过评估手数上限的局面通过 `BoardHistory` 当前分数计入 match points；无结果局按 0.5 分计入双方。自博弈仍丢弃未正式终局的局，避免把强制评估裁定混入训练标签。
- NPZ shard 不使用 pickle，包含 schema、UUID、模型 SHA256、种子、搜索配置和规则元数据。写入先落临时文件再原子替换。float32 特征保留贴目与进度精度；未来规模化时再量化/迁移为流式 shards。
- 训练使用近期 replay window，并按 shard 新鲜度加权采样：最新选中的 shard 权重为最旧 shard 的 4 倍，同一 shard 内仍均匀；同时使用 D8 对称增强、AdamW、梯度裁剪和 float32。Checkpoint 保存权重、优化器、训练步数、配置、采样 RNG，支持恢复训练。规则核心升级不会删除 `runs/` 下已有 checkpoint；继续同一 9x9 目录时，旧 replay 会通过 SGF 在 KataGo 规则下重放，只重算 value/score/ownership 标签，并写入 `.adjudication-cache/`，原 NPZ/SGF 与权重保持不变。新生成的 shard 会记录 `adjudication_version=katago-boardhistory-v1`。
- 局部注意力当前用 dense attention mask 实现，表达局部先验但没有稀疏窗口算子的性能收益；C++ 单树批量搜索使用叶子预留/虚拟损失，尚未实现多线程共享树。

## 已验证

2026-10-21：KataGo 式自博弈探索和 loss 持久化已编译并通过全套测试，138 passed、5 skipped（当前工具环境 MPS 不可用）。独立临时目录真实 CLI 完成并行 `katago` 一轮，再以串行 `legacy` 续跑一轮；训练 step 2→4，保存 4 局 replay、4 局评估棋谱和 2 行 loss 汇总，原 Config 一致。日志均值/极值/最后值、断点续训不覆盖、失败保留逐步日志已验证。尚未进行棋力 A/B 或本次 GPU 实测。

2026-10-15 在当前 Apple Silicon Mac 上验证了：C++ 编译、独立 Python 规则 oracle 对照、提子/禁入/超级劫/计分、搜索访问数与价值视角、SGF 往返、CPU 自博弈与断点续训、并行 actor、完整候选评测闭环，以及真实 Metal 自博弈训练。Metal 专项测试覆盖 9x9/13x13/19x19 前向/反向和优化器续训。没有进行长期棋力训练，也没有验证达到任何业余段位或专业强度。
