# 19路权重迁移初始化

- Status: done
- Last updated: 2026-12-06
- Current focus: 已完成原生 SDPA 实机验证及内存复制优化；Core ML 默认保留显式注意力。
- Workspace: `transformerGo`

## 文档索引

- `../recording-preferences.md`：项目记录偏好，无额外记录要求。
- `brief.md`：用户目标和验收范围。
- `tech.md`：实现和约束。
- `protocol.md`：产物、配置和来源校验和。
- `files.md`：涉及文件。
- `decisions.md`：最终决策。
- `changes.md`：实施验证。
- `handoff.md`：接续入口。
- `SDPA验证报告.md`：最新实机数值、吞吐、复制、softmax 与硬件映射结论。

## 最新状态

- 用户最终选择 9 路 best 迁移，替代先前独立从零方案。
- `runs/transfer-19x19` 已就绪：来源 step863500，目标 step0，完整继承权重，重置优化器，未复制 replay。
- 11 项测试通过；实际 19 路 CPU 前向/反向通过。

## 后续

- 用户要求启动时使用 README 迁移训练命令，每轮64局。
- 后续测量 Core ML 吞吐及棋力，保留 initial.pt 固定基线。
- 未决问题：无初始化阻塞。

## 2026-12-06 性能诊断更新

- 用户已启动迁移训练，第一轮selfplay进行中。配置和进程未改动。
- 诊断见 `performance-2026-12-06.md`，实测见 `performance-2026-12-06.json`。
- Core ML搜索约98%耗时在推理，MPS短测更慢；每局403～429手进一步放大成本。

## 注意力执行探测

- 见 `attention-optimization-2026-12-06.md`。实际19路权重原生SDPA的CPU数值对照和macOS15 MIL转换通过；尚未验证硬件提速。

## SDPA 实机验证完成（2026-12-06）

- 以上可行性探测是早期状态；最新结论见 `SDPA验证报告.md`，统计见 `sdpa-decision-summary.json`。
- 全层原生 SDPA 的局部 mask 在本机编译后数值失败，生产禁止；仅全局层 SDPA 数值通过，但 batch16/32/64 未确认稳定收益，故保持 explicit 默认。
- Query 分块输出正确、减少逻辑中间矩阵，但收益波动，只保留对照。
- 默认路径已接入复制优化；CPU softmax 保留；静态计算算子首选 ANE。
- 全套 262 passed/14 skipped；真实 Core ML 9 passed。未改权重或训练配置，未停止/重启训练。

## 后续整体吞吐优化（2026-12-06）

- 最新实现与验证转至 `../19路训练推理吞吐优化/index.md`。19路使用通道布局和自适应批量，attention仍为explicit；训练replay现已无损压缩内存，不再使用完整float32窗口拼接。
- 实机8worker搜索吞吐约+20%，完整报告见新目录的验证报告.md。此前SDPA数值失败结论仍有效。
