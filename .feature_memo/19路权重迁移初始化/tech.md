# 技术方案

- `scripts/initialize_transfer.py` 用CPU加载源checkpoint，校验纯自博弈来源及完全一致的ModelConfig。
- 通过单个打开的源文件句柄创建临时快照，允许9路loop原子替换best；通过fstat检测复制期间原地修改。
- 目标路径必须不存在。先在临时目录构建、验证文件，再独占创建目标目录并移入文件，拒绝覆盖已有目录。
- 保存目标Config、step0、optimizer=None、numpy_rng=None；目标随机种子重置。
- 不修改原网络、checkpoint schema和训练闭环；loop不会修改固定initial.pt。
- 网络width192/layers8/heads6/window5/global_every2；19路、贴目7.5、chinese-area-psk。
- 当前全窗口RAM加载、dense attention限制仍存在，配置batch32/replay100000。

## 2026-12-06 Core ML 执行优化

- ExportNetwork/CoreMLBackend 的 attention 选项为 explicit（默认）、sdpa_global（无mask层原生SDPA，macOS15+）、chunked（每64个Query、完整K/V及mask）。不修改训练模型，不新增训练CLI开关。
- 全层原生SDPA在本机编译后mask错误，生产禁止；历史代码留诊断，不能用PyTorch图正确替代实机验证。
- predict仅不足批补零，输出一次分配、按块写入，保留独立所有权和有限值检查；Evaluator用astype(copy=False)，集中推理单请求跳过concatenate。
- IPC和CoreML内部搬运仍存在，不是端到端零复制。Query分块减小逻辑单矩阵，不是峰值RAM实测。
- 逐算子计划仅报告静态设备偏好，runtime_utilization_measured仍false；详见SDPA验证报告.md。
