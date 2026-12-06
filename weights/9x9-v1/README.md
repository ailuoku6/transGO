# transformerGo 9×9 v1

2026-12-06 发布的 9 路纯自博弈训练权重，来自 `runs/zero-9x9/best.pt`，训练步数 **863,500**，对应第 **1,726** 轮晋级。适用于本项目的人机对弈、GTP、JSON-RPC 和模型评估。

## 模型与文件

| 项目 | 内容 |
| --- | --- |
| 棋盘 / 规则 / 贴目 | 9×9 / `chinese-area-psk`（中国数子、局面超级劫）/ 7.5 |
| 网络 | Transformer，192 维，8 层，6 个注意力头，局部窗口 5，每 2 层全局注意力 |
| 输入 | feature schema 1，21 通道，`[batch, 21, 9, 9]` |
| 参数量 / 精度 | 4,821,898 / FP32，114 个张量，未量化 |
| 默认搜索 | 每手 200 次模拟，叶子 batch 16 |
| 模型文件 | `model.pt`，19,315,883 字节，约 18.42 MiB |
| 原始训练 checkpoint | 58,001,155 字节，约 55.31 MiB |
| 训练来源标记 | `random_init_selfplay`，从随机初始化开始的纯自博弈 |

文件用途：

- `model.pt`：可直接由 `load_checkpoint(..., weights_only=True)` 底层加载的 PyTorch checkpoint，兼容 schema 1；保留模型、原始配置、训练步数、来源和原始软件版本。
- `config.yaml`：完整的有效配置快照，包含当前默认值，可用于命令行的 `--config`。模型中的原始配置未改写。
- `manifest.json`：发布文件和源文件的 SHA-256、精确大小、原始软件版本及逐张量一致性校验结果。
- `evaluation.json`：与源文件 SHA-256 匹配的该轮内部晋级评测，保留对手指纹及评测设置。
- `validation.json`：该发布文件在 CPU 上与源模型的预测、搜索对照和 GTP 检查结果。
- `SHA256SUMS`：本目录发布文件的 SHA-256 清单（不包含清单自身）。

导出仅移除了优化器、PyTorch / NumPy 随机状态，体积减少约 **66.7%**。模型参数与源文件逐张量、逐位相同，未进行 FP16 转换、量化或重新训练。发布文件的 SHA-256 与原始 best 不同，这是重新封装和移除训练状态的结果。

## 安装和运行

从仓库根目录执行；安装和原生 C++ 扩展编译要求见[项目 README](../../README.md#安装)。以下命令使用本项目的 CLI，不能把这个 `.pt` 文件直接交给 KataGo 等其他引擎。

```bash
# 校验本目录所有发布文件；macOS 使用 shasum，Linux 也可用 sha256sum -c。
(cd weights/9x9-v1 && shasum -a 256 -c SHA256SUMS)

# 浏览器人机对弈，打开终端打印的本机地址。
.venv/bin/transformer-go play \
  --config weights/9x9-v1/config.yaml \
  --checkpoint weights/9x9-v1/model.pt

# GTP，用于棋盘 GUI 或机器人桥接；锁定 9 路。
.venv/bin/transformer-go gtp \
  --config weights/9x9-v1/config.yaml \
  --checkpoint weights/9x9-v1/model.pt \
  --board-size 9 --simulations 200

# JSON-RPC。
.venv/bin/transformer-go json-rpc \
  --config weights/9x9-v1/config.yaml \
  --checkpoint weights/9x9-v1/model.pt
```

配置使用 `device: auto`，按运行环境选择 MPS、CUDA 或 CPU。PyTorch 是默认推理后端；CPU 已完成此次发布校验。Apple Silicon 可安装 `.[coreml]`，并在上述命令中添加 `--inference-backend coreml --coreml-batch-size 16`，首次运行会在本机转换和缓存模型。发布物为通用 PyTorch FP32 权重，不附带平台相关的 Core ML 编译缓存；本次没有重新验证 Core ML / CUDA 的数值或性能。

Python 加载示例：

```python
import torch
from transformer_go.checkpoint import load_checkpoint

model, config, metadata = load_checkpoint(
    "weights/9x9-v1/model.pt", torch.device("cpu")
)
model.eval()
assert config.board_size == 9
assert metadata["step"] == 863500
```

`load_checkpoint` 内部使用 `torch.load(..., weights_only=True)`；它的公开参数为路径、设备及可选的 `selfplay_only`。原始保存环境是 Python 3.12.14 / PyTorch 2.14.1，引擎版本 0.1.0；此次导出和 CPU 验证环境为 Python 3.12.16 / PyTorch 2.14.1。其他 PyTorch 版本遵循项目依赖约束，未逐版本测试。

## 训练、评测与适用范围

训练数据来自自身 MCTS 对局。来源标记用于工程追踪，不构成第三方认证。网络虽支持动态棋盘，本次发布只针对 **9×9、贴 7.5 目、中国数子规则**；13 / 19 路需要单独训练和评估。

对应第 1,726 轮的 candidate 相对当时 best，在最多 100 盘的晋级赛中提前接受：实际完成 97 盘，**56 胜、41 负、0 和**，得分率 **57.73%**，描述性 Wilson 95% 区间 **47.79%～67.08%**。晋级门槛为计划 100 盘的 55% 得分；此次因浮点阈值实际达到 56 分后结束。对局从空盘开始，双方轮换执黑，每手 200 次模拟，不加根噪声，使用温度衰减，Core ML 集中推理。完整设置及上一版 best 指纹见 `evaluation.json`。

这次内部晋级赛有提前停止机制，区间仅作描述；它不能给出模型相对人类、KataGo 或外部机器人等级分的结论，也不能保证不同搜索预算、规则及后端下的棋力。

该文件是**推理发布物**，没有优化器和随机状态，不能直接使用 `train --resume` 精确续训。原始 `runs/zero-9x9/` 训练目录保留原状。如需以此模型开始新训练阶段，应通过项目的 `scripts/initialize_transfer.py` 创建新的运行目录，显式重置训练步数、优化器和随机状态；见[迁移初始化说明](../../README.md#从-9x9-best-初始化-19x19)。

## 导出与验证

导出命令从仓库根目录运行，要求输出目录尚不存在：

```bash
.venv/bin/python scripts/export_weights.py \
  --source runs/zero-9x9/best.pt \
  --output weights/9x9-v1 \
  --board-size 9 \
  --evaluation runs/zero-9x9/iteration-1726.json

.venv/bin/python -m pytest -q tests/test_export_weights.py
```

脚本先对打开的源文件制作一致快照，再验证棋盘尺寸、来源、所有参数为有限值及晋级记录的指纹；写出模型后重新通过现有加载器读取，并逐张量检查精度与数值相同。脚本生成 `model.pt`、`config.yaml`、`manifest.json`、可选的 `evaluation.json` 及初始校验清单；本说明和 `validation.json` 是此次发布补充的文件，最后统一更新 `SHA256SUMS`。重复导出会记录新的时间戳；若源 best 已更新，应使用新版本目录和匹配的新晋级记录。

本次实际权重验证记录在 `validation.json`：5 个合法局面（空盘、12 / 36 / 60 手和 pass 后局面）的全部 6 个原始输出完全一致且为有限值；合法着 mask 后的策略概率、WDL 和价值也完全一致；空盘和 36 手局面各完成 200 次模拟，源模型和发布模型的访问数、策略及价值一致。独立 CLI 进程通过 GTP 协议查询、设定 9 路、清空棋盘和 200 次搜索生成黑棋着手，并正常退出。
