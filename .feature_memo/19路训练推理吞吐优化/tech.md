# 技术方案

- CoreML ChannelFirstNetwork继承固定几何导出，B,C,1,T布局，Linear→1×1 Conv，保留LayerNorm与显式注意力；auto仅19路启用。
- CoreMLBackend支持最大batch内1/8/16/32等桶。请求按最小可容纳图，超限分块后尾批也选桶；worker启动前prepare所有图。
- 新布局独立fingerprint，linear原缓存仍可复用；导出关闭tracer重复检查，独立数值测试承担验证。
- ReplayWindow逐棋谱验证/压缩，前19个二值plane packbits、后2个空间常数保留原dtype；类别紧凑存储，采样恢复原dtype，非标准输入保留原数组。
- 共用来源/去重/旧裁定修复与窗口逻辑；缓存CDF保持numpy.choice抽样/RNG，按对称分组增强。
- PolicyValueNet缓存非持久几何buffer，支持inference→train、dtype/设备/尺寸切换；不缓存学习参数投影。
- 合并训练指标CPU回传；集中推理增加批量直方图、forward时间、CoreML有效/物理行计数，30秒进度；pipeline记录各阶段耗时。
- CPU搜索/IPC和dense局部mask仍存在；主要实测瓶颈是网络执行。

- 新InferenceCache使用全features/legal字节、shape/dtype无损压缩键，保留输出所有权，按模型版本失效；默认关闭。
- gate共享Event随spawn initializer传入RemoteEvaluator，停止未计分局的后续请求。
- 全链路性能证据和局限见10倍目标全链路审计.md，不能由少数数值对照推导长期棋力。

## 训练后端评估追加（2026-12-06）

新增可微MLX实验网络与完整损失，位置/stem保留梯度；AdamW显式bias_correction=True。compiled梯度和优化器状态更新分别编译，更新前检查有限值。真实GPU差异与CPU公式参考分开验证。

## MLX正式切换（2026-12-06）

正式mlx_model/mlx_train实现全可微网络和编译learner；导入导出单组AdamW moments/step并校验，更新前非有限保护；每阶段结束同步PyTorch模型并释放MLX缓存。CLI和pipeline源模型保留CPU，推理按独立后端选项使用设备。

## GPU/NPU并行探测（2026-12-06）

双设备实验使用同一冻结权重的CPU_AND_NE和CPU_AND_GPU模型，独立spawn进程，分别处理不重叠局面再按原顺序返回。相同128输入、9轮交替计时；不使用ALL作为双设备并行保证。

## 双设备生产默认（2026-12-06）

新增coreml_dual共享双进程执行器，模型包导出与加载分离；候选/基线复用两进程，以模型键隔离。预热+EWMA按物理batch完成时间分配；显式序号Pipe、错误/崩溃/超时关闭整对进程，阶段结束清理。

## 双设备搬运审计（2026-12-06）

MCTS用predict_search仅返回policy/value/score；predict默认六头，全部头仍计算并校验。满批避免zeros/copy。DeviceRuntime低层shared_inputs支持共享内存但默认False；minimize_work调度实验默认False。
