# 实施记录

## 2026-12-06

- 添加迁移配置、初始化脚本、测试、README命令，实际初始化runs/transfer-19x19。
- 命令：`.venv/bin/python scripts/initialize_transfer.py --source runs/zero-9x9/best.pt --config configs/transfer-19x19.yaml --output runs/transfer-19x19`。
- `.venv/bin/python -m pytest -q tests/test_initialize_transfer.py tests/test_zero_training.py tests/test_model.py`：11 passed。
- 测试包含初始化后的真实小盘自博弈/训练/晋级闭环，step0→1且initial.pt不变；拒绝覆盖、来源不明和模型配置不符均通过。
- 实际19路三份checkpoint校验和相同，配置与YAML一致，逐张量参数与源快照相同，源文件校验和未变。
- 实际CPU输出policy[1,362]、ownership[1,19,19,3]，使用现有losses反向，全部损失及梯度有限；未保存训练更新。
- git diff --check通过；未实测19路CoreML、未生成replay、未启动长训练。

## 性能诊断更新（2026-12-06）

用户已启动19路loop，仍在第一轮自博弈。本次只读采样及短测定位网络推理约占98%，Core ML快于MPS；详见performance-2026-12-06.md/json。未修改配置、权重、运行进程。之前“尚未启动”的描述为初始化完成时状态。

## 注意力可行性（2026-12-06）

实际权重19路batch1空盘/随机输入原生SDPA对照通过，MIL图8个原生SDPA。原始数据见sdpa-feasibility-2026-12-06.json。未改生产导出及运行训练；硬件吞吐待测。

## SDPA 实机验证与复制优化完成（2026-12-06）

- 上述“硬件吞吐待测”为早期状态。现已补齐 actual initial.pt 的 FP32 / Core ML CPU_ONLY / CPU_AND_NE 对照；全层原生 SDPA 的局部 mask 编译后数值错误，结果接近无 mask 网络。归档实验源码，生产拒绝这些变体。
- 新增安全 sdpa_global、chunked 程序化对照，独立缓存，原显式默认缓存兼容。混合 SDPA 数值通过，但交替计时与 batch64 复测未确认稳定收益，按用户条件保留 explicit 默认。
- 优化 Core ML 满批输入、输出缓冲区写入、Evaluator float32 转换和集中推理单请求拼接。复制微测 153.54→20.46 µs，不代表完整预测同比加速。
- 扩展逐算子静态设备报告，新增 benchmarks/coreml_attention.py、README 与 SDPA验证报告.md，保留全部测量 JSON。
- 全套pytest：262 passed/14 skipped；独立启用真实CoreML：9 passed。基准help与git diff --check通过。
- 权重、训练配置、replay未改，未停止/重启训练；基准开始存在用户训练竞争，不是隔离测量。
