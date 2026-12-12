# 变更与验证

## 2026-12-12

- 已接入 CUDA learner 和推理，配置/续训/日志/硬件报告，四份起测配置，调优工具，文档和测试。
- 初步相关回归149 passed/22 skipped；fullgraph CPU Dynamo 捕获前向损失并反传成功。
- 首次全量420 passed/47 skipped/1 failed：evaluator_options 辅助函数无 args.config，已修复并重跑。最终结果补充于 handoff.md。
- CUDA 测试需要 TRANSFORMER_GO_TEST_CUDA=1，并在目标GPU上运行；本机不可执行。

- 全量重跑421 passed/47 skipped（仅TorchScript弃用警告），随后增加2项调优配置输出测试及1项CUDA双轮并行闭环测试。
- 调优失败的scope不输出新tuned.yaml，保持原batch/LR；增加相应回归。
- 3090/4090/5090三份配置均通过与现有transfer-19x19的严格学习协议兼容检查。
- CLI帮助/doctor/无CUDA时明确失败检查通过；未启动/停止任何现有训练。

- 最终本地验证：`.venv/bin/python -m pytest -q` → 423 passed、48 skipped、4项既有TorchScript弃用警告；`git diff --check`通过。48跳过包括10项CUDA硬件用例及已有其他硬件用例。CPU侧SDPA输出/所有参数梯度、Dynamo fullgraph捕获、调优选项/学习预算保持均已验证。
