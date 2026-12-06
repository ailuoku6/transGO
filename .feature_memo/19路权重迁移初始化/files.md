# 文件

- `scripts/initialize_transfer.py`：新增，可复用初始化入口。
- `tests/test_initialize_transfer.py`：新增，验证参数、重置、拒绝覆盖和真实小盘loop接续。
- `configs/transfer-19x19.yaml`：新增，实际迁移使用的配置。
- `README.md`：迁移说明及每轮64局启动命令。
- `runs/transfer-19x19/`：已生成best/learner/initial checkpoint、config.yaml、initialization.json。
- `configs/zero-19x19.yaml`：之前的独立从零配置，保留；不可用于本次迁移目录续训。
- `transformer_go/checkpoint.py`、`pipeline.py`：只读，复用已有逻辑。
- `runs/zero-9x9/best.pt`：只读来源，初始化后SHA-256未变。

## 2026-12-06 SDPA 验证

- `transformer_go/coreml.py`：安全导出对照、默认复制优化、逐算子设备报告，显式缓存兼容。
- `transformer_go/search.py`、`transformer_go/inference.py`：减少结果转换及单请求拼接复制。
- `tests/test_coreml.py`：多模式/尺寸图对照、输出所有权、真实 Core ML 数值和缓存回归。
- `benchmarks/coreml_attention.py`：固定权重和局面、交替计时、数值门槛、设备计划、可选搜索。
- `SDPA验证报告.md`、`sdpa-decision-summary.json`：当前结论与汇总；其他 sdpa/coreml JSON/log 为原始证据。
- `coreml-experimental-variants.py`：被拒绝的全层原生 SDPA 历史实现，仅供诊断；`diagnose_masked_sdpa.py` 依赖其中历史模式，不能直接使用现生产后端运行。
