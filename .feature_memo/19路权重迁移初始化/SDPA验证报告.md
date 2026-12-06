# 19 路 Core ML 原生 SDPA 验证

日期：2026-12-06。结论：保留 `explicit` 为 Core ML 默认导出。带局部 mask 的全层原生 SDPA 实机数值错误；正确的全局层 SDPA 尚未证明稳定提速。默认路径已接入减少内存复制的优化。

## 环境、权重与方法

- Apple Silicon、macOS 27.2、PyTorch 2.14.1、coremltools 9.0；Core ML 使用 FP16、`CPU_AND_NE`。另用 `CPU_ONLY` 诊断 mask。
- 固定权重 `runs/transfer-19x19/initial.pt`，step 0，SHA-256 `2b9d01a51c7695fd64fc9d2334430340619c903d699619a8c166b982a202bc48`。不使用持续变化的 best 做对照。
- 网络 width192/layers8/heads6/window5/global_every2：4 层局部、4 层全局注意力，361 个棋盘 token。
- 实际权重对照包含空盘，以及真实自博弈棋谱第 100/200/300 手。输入按局面循环组成 batch16/32/64。FP32 CPU 参考只计算独立局面，再按相同索引组成 batch。
- 转换、编译、设备计划与稳定预测耗时分开记录。每个图预热两次，之后交替顺序重复测量，最终 batch64 复测 17 次。报告所有六个预测头的原始误差，以及 policy/WDL/ownership 归一化概率误差。
- 测试开始时用户训练正在运行，后续观察到负载变化；没有停止或重启用户进程，也没有修改训练权重、配置或 replay。因此这些结果不是隔离环境下的性能保证，更不是完整自博弈吞吐。

## 全层原生 SDPA：转换成功，硬件数值失败

macOS15 deployment target 可以保留 8 个原生 SDPA 算子。PyTorch FP32 导出图相对原网络最大误差约 `7.6e-6`，但这不足以证明编译后正确。

实际 19 路权重在 Core ML 编译后，相对 FP32 参考的最大差异如下：

| 输出 | 全层原生 SDPA 最大误差 |
| --- | ---: |
| policy 概率 | 0.06438 |
| WDL 概率 | 0.94792 |
| ownership 概率 | 0.85464 |
| policy logits | 5.31689 |
| score_mean | 0.24332 |

浮点 mask、布尔 mask、展平 batch×heads、显式展开四维 mask 均未解决。MIL 中存在局部层 `attn_mask` 输入，但 `CPU_ONLY` 和 `CPU_AND_NE` 的结果都表现得像未使用局部 mask；与将所有层改为全局注意力的 PyTorch 对照接近正常 FP16 误差。这将问题定位到本机软件组合的编译后 mask 路径，不能外推成所有 Core ML/Apple 硬件的普遍结论。

这些全层原生变体没有暴露在生产后端选项中。历史实验源代码保存在 `coreml-experimental-variants.py`；`diagnose_masked_sdpa.py` 依赖其中历史变体，当前生产后端会主动拒绝这些模式。原始证据见 `sdpa-hardware-b16.json`、`sdpa-mask-layout-b16.json`、`sdpa-hybrid-b16.json`、`sdpa-cpu-ane-mask-diagnostic.log`。

## 全局层 SDPA：数值通过，收益未稳定

`sdpa_global` 只替换没有 mask 的 4 层全局注意力，局部层继续显式 QK → softmax → AV。需要 macOS15+，独立导出缓存，不影响默认图。

batch64 相对原显式 Core ML 的最大差异：policy 概率 `0.0003051`，WDL 概率 `0.0000768`，ownership 概率 `0.0030054`，score_mean `0.0002441`，moves_left `0.0009766`，score_logvar `0.0078125`。通过本轮相对基线门槛：概率差不超过 0.005，score_mean/moves_left 差不超过 0.003；所有头的原始误差也完整记录。

这里的门槛是相对原显式 FP16 导出。原显式图对 FP32 的 ownership 概率最大误差本来约为 `0.02562`，混合图约 `0.02708`，不能声称全部输出相对 FP32 均小于 0.005。棋力变化没有做长期对战验证。

| batch / 测量 | 显式中位耗时 ms | 全局 SDPA 中位耗时 ms | 中位耗时推算吞吐增幅 | 配对比值的描述性 95% 重采样区间 |
| --- | ---: | ---: | ---: | --- |
| 16 | 61.085 | 59.389 | +2.85% | 0.959～1.049 |
| 32 | 116.750 | 116.200 | +0.47% | 0.992～1.079 |
| 64，第一轮 | 209.575 | 204.589 | +2.44% | 0.990～1.076 |
| 64，复测 | 216.906 | 203.125 | +6.78% | 0.983～1.072 |

区间针对配对耗时比的中位数，与“两组中位耗时之比”不是同一统计量。相邻采样可能相关，重采样只是波动描述，不是独立实验的正式置信区间。所有区间都包含 1，跨轮收益也有波动，当前证据没有满足“有性能提升才默认启用”的条件。汇总见 `sdpa-decision-summary.json`。

## 内存搬运、softmax 与硬件映射

### 已接入默认路径的复制优化

- 满批输入直接使用连续 float32 数组；只有不足批时才分配、补零。
- Core ML 输出直接写入一次分配的独立结果数组，删除逐块 `.copy()` 后再 `concatenate` 的重复复制。保留有限值检查，输出不会引用运行时复用的缓冲区。
- Evaluator 对已经是 float32 的结果使用 `astype(copy=False)`。
- 集中推理单请求直接使用输入；远程单响应直接返回，跳过无必要的拼接。多请求仍按原协议合批。

batch64、19 路的复制微测：旧路径 `153.54 µs`，新路径 `20.46 µs`；输入 1,940,736 bytes、输出 371,456 bytes。该测量排除 Core ML 预测和有限值检查，节省约 `0.133 ms/批`，不能换算为整个约 200 ms 模型预测的同倍加速。跨进程传输及 Core ML 内部内存搬运仍存在，没有实现端到端零复制。见 `coreml-copy-microbenchmark.json`。

### Query 分块对照

`chunked` 每次计算 64 个 Query，对所有 Key/Value 做完整注意力，局部 mask 保持原语义。batch64 的单个逻辑注意力中间矩阵从约 96 MiB 降至约 17 MiB；这不是实测进程峰值 RAM。

实际输入上输出与显式图逐位相同。batch64 中位耗时 `205.419 ms`，同轮显式 `216.906 ms`，中位耗时推算吞吐 +5.59%；配对比值重采样区间 `0.969～1.126`，仍未证明稳定提速。分块增加 slice、concat 和算子调度，目前只保留为对照模式，不默认启用。见 `coreml-memory-attention-b64.json`。

### softmax

模型外 362 个动作的 CPU softmax 微测（30 次中位数）：

| batch | PyTorch µs | NumPy µs |
| --- | ---: | ---: |
| 16 | 36.31 | 25.10 |
| 64 | 53.38 | 83.00 |
| 128 | 70.96 | 160.23 |

这是几十微秒级开销，NumPy 在较大 batch 更慢，保留 PyTorch。模型内 attention softmax 已在 Core ML 图中；全局 SDPA 和 Query 分块对照已经覆盖其融合与中间矩阵优化，没有证据支持继续以独立 CPU softmax 为主要优化目标。见 `coreml-softmax-microbenchmark.json`。

### 硬件映射

编译后静态计划：显式图 16 matmul / 8 softmax；混合图 8 matmul / 4 softmax / 4 SDPA；分块图 96 matmul / 48 softmax。上述计算算子均首选 ANE，未见计算算子静态回落 CPU 的证据。unknown 项主要为常量，不代表这些算子在 CPU 上执行。

`compute_plan_report` 已增加逐算子设备统计。静态偏好不是运行时硬件利用率；本次没有测量 ANE 带宽、功耗或内部拷贝次数。映射已经覆盖主要计算，当前没有依据强制迁移某个 softmax/matmul 来获得收益。下一步若继续投入，应先在空闲设备按实际批量分布做端到端搜索/自博弈复测，并使用 Instruments 确认调度及内部搬运；不根据静态算子数推断速度。

## 兼容性与验证

- `--inference-backend coreml` 继续默认显式注意力；原 fingerprint/导出版本不变，已有显式缓存可复用。
- `sdpa_global`、`chunked` 仅为程序化/基准选项，使用独立缓存；未新增训练 CLI 开关。
- 网络参数、训练算法、checkpoint、训练配置均未改变。代码不会热更新已启动的 Python 进程，之后启动的新进程使用复制优化。
- 全套 `.venv/bin/python -m pytest -q`：**262 passed, 14 skipped**。跳过项主要为需显式启用的硬件测试。
- 实机 `TRANSFORMER_GO_TEST_COREML=1 .venv/bin/python -m pytest -q tests/test_coreml.py -k real_coreml`：**9 passed**，覆盖 3/9/19 路 × 三种安全导出、数值、跨批补齐及缓存复用。
- FP32 图对照覆盖 2/3/9/13/19 路、多种 global_every、全部预测头；额外测试运行时复用输出缓冲区时的独立内存所有权。
- 基准命令 `--help`、`git diff --check` 通过。基准数值门槛失败会以非零状态退出。

复现真实局面与三种安全实现：

```bash
.venv/bin/python -m benchmarks.coreml_attention \
  --checkpoint runs/transfer-19x19/initial.pt \
  --sgf runs/transfer-19x19/replay/68fc5106-f3c5-4f09-9e81-a9ec145b44fd.sgf \
  --batches 16 32 64 --attention explicit sdpa_global chunked \
  --repetitions 17 \
  --output runs/transfer-19x19/analysis/coreml-attention.json
```

棋谱不存在时可指定其他同尺寸实际自博弈棋谱；去掉 `--sgf` 只测空盘。可选 `--search` 额外比较 3 次固定 seed 的 400 次搜索；本报告的性能表是 backend.predict，不是搜索或完整对局耗时。
