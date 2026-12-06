# 产物与约定

- 目录：`runs/transfer-19x19/`。
- best.pt、learner.pt、initial.pt初始内容完全一致：19路、step0、无优化器状态。
- initialization.json记录源路径、SHA-256、step、board_size、训练来源、目标完整配置及初始checkpoint校验和。
- config.yaml是完整目标配置快照，与configs/transfer-19x19.yaml加载结果一致。
- training_origin=random_init_selfplay继承源纯自博弈训练链；manifest.initialization=checkpoint_weight_transfer明确19路属于迁移。
- 源step863500，源SHA-256：`5e2a2fc5a27d32b00a59309040b348c5828867017ae27ae271d2ad0c841132e2`。
- 初始19路SHA-256：`2b9d01a51c7695fd64fc9d2334430340619c903d699619a8c166b982a202bc48`。
- YAML：lr1e-4、训练batch32、搜索400、replay100000；完整Config严格校验，不可只改YAML续跑。
- 启动：games64/steps200/eval-games100/min-moves200/selfplay-workers2/eval-workers2；CoreML batch16、集中batch32。
- runs/被Git忽略，产物仅保存在当前工作区磁盘。

## 2026-12-06 Core ML 兼容性

- 默认 `--inference-backend coreml` 仍显式导出，EXPORT_VERSION=1和原fingerprint元数据兼容；安全对照模式将attention加入identity，隔离缓存。
- 程序化attention仅允许explicit/sdpa_global/chunked；sdpa_global要求macOS15+。无新训练CLI开关。
- 输出继续float32且独立拥有内存；补批、合法动作mask、集中推理三元返回协议不变。
- compute_plan_report增加operators/attention字段，保留原字段和错误协议；不是实时利用率。
- 固定权重基准相对显式门槛：概率最大差≤0.005、score_mean/moves_left≤0.003；六个头原始误差全部记录。失败返回非零；绝对FP32误差单列，不把相对门槛当作FP32精度保证。
- 本次未修改训练配置/权重/replay，未停止/重启训练。复制优化由新Python进程加载，不热更新已有进程。
