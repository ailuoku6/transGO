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

## 关闭战术落点提示与棋风监控

当前 combined 保留 31 通道检查点结构，使用 `model.move_hints: false`。第 27、28、30 平面（从 0 编号）始终为零，保留双方气数和征子判断，实际有效 28 通道。旧模型缺少该字段时维持原行为。搜索的 `score_scale: 0` 沿用棋盘面积尺度（19 路为 361 目），`score_utility` 仍为 0.05。组合配置通过 `train.monitor_style: true` 启用只读统计，不加提子奖励或惩罚。

自博弈结束后，程序从本轮所有完成的回放分片读取统计，包含断点恢复的棋局。每轮生成 style-NNNN.json 并记录 selfplay_style 事件。主线与分支后缀分别汇总。晋级赛按实际计分对局汇总双方的指标，保存在 iteration-NNNN.json 的 evaluation.style 中，并记录 evaluation_style 事件。每盘原始计数保存在自博弈 NPZ 的 metadata.style 或晋级赛 SGF 根注释中。

```sh
.venv/bin/python scripts/style_report.py --root runs/transfer-19x19-optimized --last 10 --branches
```

- 可提手数按存在至少一处合法提子的位置计数，同一手有多处可提也只计一次。实提率是其中实际提子的比例。百手提子是每 100 手发生提子的次数，一手提多子仍算一次。提掉的总子数单独记录。
- 先验、访问、选择用相同的可提且确实搜索过的局面，排除规则直接判胜。先验是限制合法着及最少手数后、加根噪声前的提子点概率之和的均值。访问使用未经策略修正的访问占比。选择统计实际落子。非提子探索覆盖率按合法非提子落点数加权，排除 Pass。
- 领先时提子率按纯搜索胜减负值至少 0.8 分组。连续打吃率统计打吃手中同一方前一手也在打吃的比例，未追踪是否为同一块棋。首停后手数不含首次 Pass 本身。评估分组的每百手和首停后手数只计该模型所下的手。
- 一手被提至少 3 子后的胜率按每局每方最多一次统计，无法据此断定是否主动弃子。无有效分母的指标为 null，报表中显示为短横线。
- 比较同一来源、相近搜索预算下多轮趋势，同时检查换色对局和整体胜率。提子率升高本身不能证明棋风退化。

## 19 路开局搜索和监控

`combined` 启用 `search.opening_halving: true`、`search.random_opening_probability: 0.1` 和 `train.monitor_style: true`。两个开局开关在旧配置中默认关闭。可用 `opening-search`、`opening-prefix` 分别对照。更新原生扩展后重新生成预设，通过上面的独立续训步骤迁移，避免将不同协议的自博弈或晋级赛接到同一轮。

### 分轮搜索

仅对 19 路空盘的第一手使用。旋转和镜像将 361 点划成 55 类，每类按种子抽一个代表，先做等量搜索，后续根据根视角的平均效用 Q 和类内平均先验 P 排序，分轮保留约一半。400 次访问依次分配 55×2、27×3、13×5、6×12、3×24。根初始化单独计一次推理。子节点继续用批量 PUCT。空盘跳过快搜，实际落子后复用被选代表的子树。非空局面、少于 55 次的预算及按时钟增量搜索的 GTP 使用普通 PUCT。

- 排名分数为 `0.5 × log(max(P, 1e-12)) + (50 + 最大单点访问次数) × Q`。系数是本次实验的选择。自博弈选点使用加噪先验，评估不加噪声。最终在末轮代表点间按分数做 softmax，沿用各自的温度采样。首手不考虑停着。
- `visits` 和 `policy` 保留真实访问及占比，`decision_policy` 用于实际落子。`selection_policy` 是训练标签，用无噪先验及各代表的搜索 Q 重算分数，复制到同类所有落点后全盘做 softmax。同分时每个点等概率。首轮保底访问量不直接计作策略得票。其他手仍使用原策略修正。
- 该方法只保证比较机会，不设占角奖励，不改变计分或晋级条件。

### 自博弈前缀

每次尝试按种子分配互斥区间。组合配置约 70% 自由开局、20% 历史中盘分支、10% 随机前缀。没有合格历史主线时分支回退到自由开局。随机前缀按角、边、中腹、混合 4∶2∶2∶2 分配，前三类在同一区域内随机走 1–4 手，混合走 2–4 手并覆盖至少两个区域。只在生成前缀时避开一二线，按规则逐手检查合法性。晋级赛不生成随机前缀。

完整棋谱保留前缀。回放仅从前缀之后开始，metadata 记录 `opening_kind` 和 `prefix_moves`，不会成为历史分支的父局。随机开局的后续部分可正常训练。监控中 `prefixes` 和 `prefix_kinds` 单独统计这些棋局，主线 `main` 只含自由开局。原有中盘分支单列为 `branches`。

### 读布局报表

沿用上面的 `scripts/style_report.py` 命令。19 路四角各 5×5、中腹为中央 9×9，其余为边。星位指四颗角星。晋级赛按执黑模型分组，前 20 手指标计算双方落子。缺失数据或没有有效分母时显示短横线。

- `opening_{corner,side,center,star}_rate` 统计实际首手。`opening_first_corner_move` 只在进过角的棋局中取首次入角手数均值。`opening_empty_corners_20` 是走满 20 手且届时四角全空（从未进入）的比例，分母为走满 20 手的局数。`opening_outer_two_lines_rate` 统计前 20 手一二线手数占比。
- `opening_corner_visits` 为首手四角平均访问数，`opening_search_depth` 为首手每次新增访问平均深度。`opening_policy_entropy` 是首手策略标签的自然对数熵。JSON 中可分别查看各区域的 `prior`（无噪先验）、`visit`（原始访问份额）和 `policy`（策略标签）以及各自的熵。
- 比较布局变化时同时查看角先验、角策略和自由开局实际落角率。分轮搜索自带最低访问量，单看角访问数无法确定模型学会了占角。
