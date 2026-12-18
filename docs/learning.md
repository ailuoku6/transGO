# 19 路训练实验与验证

生产配置保留原参数。55 分提前停止的浮点修复对所有新启动的晋级赛生效。其余搜索、训练和结构实验默认关闭。原生扩展有新接口，新环境请先按 README 安装依赖并重新编译。以下命令从仓库根目录执行，输出目录选用新路径。

## 生成对照配置

```sh
.venv/bin/python setup.py build_ext --inplace
.venv/bin/python -m benchmarks.learning presets --output runs/ablation-configs
```

[19 路基线](../configs/learning-19x19.yaml)使用每手 400 次访问、16 路叶子批量、每批 64 手、100 万手分层回放和 MLX。全套配置由[实验目录](../configs/learning-experiments.yaml)展开。各组均开启训练前新棋验证，每盘最多 10 个等距位置。可用同一检查点分别测搜索设置。改变模型结构或训练目标请先迁移到独立目录。

|配置|实验内容与读数|
|---|---|
|baseline、safe-pass|对手停一手后，合法跟停可直接终局、有结果且己方获胜才选停一手，遵守自博弈最少手数。记录确定的单一动作和监督分布，不计入完整搜索标签数。|
|calibration、fitted|按已走 180、300 手分段，温度分别为 2 / 1.5 / 1 和 3.25 / 1.75 / 1。对胜负 logit 差校准，保留和棋概率。|
|fpu10、fpu20、fpu30|未访问动作估值取父节点价值减去系数乘已探索先验质量的平方根。系数为 0.1、0.2、0.3，默认 -1 沿用零初始化。|
|scale20、scale40、scale80、relative|以目为尺度计算搜索目差效用。relative 使用 40 目，减去已换算至叶节点视角的根预测。效用非零时换根丢弃旧树。同根追加访问仍可复用。|
|mixed20、mixed40、tail|自博弈按 20% 或 40% 全局概率快搜。tail 在最近五次停一手均为同一方、且每次跟停均使对方输超过 40 目时进入尾段，之后有 80% 概率用 100 次预算。下一次不满足条件的停一手会重置计数。保留子树可能超过快搜预算。快搜屏蔽策略标签，保留结果监督，正常终局。评估保持完整预算。|
|fork|20% 概率从历史主线中间重放开局，偏向策略分散的局面。SGF 保留前缀以恢复劫争历史，回放只存新后缀，验证排除分支。|
|score10、score05|目差损失系数由 0.30 调为 0.10 或 0.05。搜索效用系数由命令行单独设置。|
|outcomes|一轮内把每盘样本按进度分为三段，每段最多三次胜负和目差监督，分支与主线共享配额。分头按有效权重归一化，策略、归属和手数不受配额影响。|
|future|将 25% 胜负目标换为未来 8、32、64 手纯搜索胜负值的平均，转换到当前方视角。未到终局使用胜减负标量构造二分类软标签，越过终局使用实战结果，含和棋。旧回放缺少该字段时回退到终局标签。|
|consistency|在中国面积计分下，对预测目差与归属概率推算的目差加平方误差，计入贴目。|
|tactical|回放和跨进程传输保留 21 平面，按需生成双方 1 至 3 气、提子、打劫、征子和攻逃提示共 10 个附加平面。合法性由原棋盘裁定。|
|attention、mean-max、sparse|注意力池化、均值加最大值投影、分块聚集局部窗口。PyTorch 和 MLX 可用稀疏路径，Core ML 导出使用等价的稠密掩码。实际速度和峰值内存需按设备另测。|
|combined|组合开关用于联调和迁移检查，单项收益用各自基线衡量。|

## 训练与恢复

以下为单独比较目差权重的示例。使用已完成轮次作为边界，从候选恢复学习器、从当时的正式模型恢复自博弈方，并复制截至该轮的历史回放。模型扩展按参数名迁移 AdamW，一并保留步数和随机数状态。新增输入权重、池化参数及对应动量初始化为零。迁移后的哈希见 continuation.json。

```sh
.venv/bin/python -m scripts.continue_learning \
  --source runs/transfer-19x19 --iteration 230 \
  --config runs/ablation-configs/score10.yaml --output runs/ablation-score10

.venv/bin/python -m transformer_go.cli loop \
  --config runs/ablation-score10/config.yaml --output runs/ablation-score10 \
  --games 64 --steps 200 --iterations 4 --min-moves 180 --score-utility 0.05 \
  --selfplay-workers 4 --eval-workers 4 --inference-backend coreml --coreml-execution dual \
  --eval-every 2 --eval-games 100 --required-candidate-win-prop 0.55
```

评估频率对照用两个独立 baseline 目录，仅把其中一个的 `--eval-every` 改成 4。该参数按绝对轮号取模。比较完整周期内独立主线数、完整策略标签数与总墙钟时间的比值，包含验证和晋级开销。每轮的 validation 文件记录更新前两个模型的哈希、逐盘预测、目标及指标。即使搜索关闭校准，验证仍会附带默认温度的离线对照。启用配额时，训练日志目录的 outcomes.json 记录各主线及其分支的实际抽样和分段监督量。

## 固定留出与换色对局

```sh
.venv/bin/python -m benchmarks.learning freeze \
  --games runs/transfer-19x19/replay --iteration 231 --count 64 --output runs/holdout-231
.venv/bin/python -m benchmarks.learning diagnose \
  --games runs/holdout-231 --checkpoint runs/transfer-19x19/candidate-0230.pt \
  --config runs/ablation-configs/fitted.yaml --batches 3 --batch-size 4 \
  --output runs/holdout-231-fitted.json
```

freeze 按标准轮次种子区间选取独立主线，核对盘数，输出标记为 holdout 的副本及 SHA-256 清单。训练加载器拒绝该来源。原训练目录仍保留原谱，因此只能用来检验从未训练过这些棋的模型。跨轮长期测试请用独立目录和独立种子生成专用自博弈棋，始终与训练回放隔离。diagnose 会校验清单，按盘等权，随机抽批复算各头带权梯度范数。设 `--batches 0` 可跳过反向计算。

```sh
.venv/bin/python -m benchmarks.learning paired \
  --baseline runs/transfer-19x19/candidate-0224.pt --candidate runs/transfer-19x19/candidate-0224.pt \
  --config runs/ablation-configs/baseline.yaml --trial runs/ablation-configs/calibration.yaml \
  --openings runs/learning-0230-combined/replay --plies 12 --pairs 50 --seed 120 \
  --backend coreml --output runs/paired-calibration
```

开局目录使用固定的 SGF 快照。每对共享开局和随机种子，双方换色。match.json 保存检查点哈希、开局、双方设置、每盘耗时和新增访问深度统计。平均新增访问深度为 depth_sum / new_visits。得分按每对取平均，用 5,000 次按对重采样估计区间。固定对局用于比较，不自动晋级。复测校准时先比较原始与默认温度，再比较默认与拟合温度。评测训练候选时两边采用相同搜索参数和相同终局规则。
