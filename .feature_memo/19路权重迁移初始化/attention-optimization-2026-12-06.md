# 注意力执行优化可行性（2026-12-06）

- 用户询问注意力还能否优化，本次仅做可行性探测，未改生产代码、权重、配置及运行进程。
- 当前CoreML ExportNetwork显式QK/softmax/AV，minimum_deployment_target=macOS13；本机coremltools9支持macOS15/iOS18 opset的原生scaled_dot_product_attention。
- 临时原型保留全部参数及局部mask、pass自关注、4局部+4全局的语义，将显式注意力替换为F.scaled_dot_product_attention，使用默认scale和dropout0。
- 实际initial.pt（width192/layers8/heads6）在19路batch1空盘和随机输入上，全部六头CPU FP32输出通过rtol2e-5/atol5e-6对照；最大raw误差7.63e-6。
- 转为macOS15 FP16 MIL图成功，8个原生SDPA、0个matmul。只完成MIL转换，不证明CoreML最终编译、ANE映射、硬件数值和吞吐收益。
- 结果sdpa-feasibility-2026-12-06.json；复现脚本probe_native_sdpa.py。
- 计算量估计（不含norm/activation/softmax/heads/stem）：L362,d192，每层attention双矩阵50.32M MAC、QKV+输出投影53.38M、SwiGLU160.14M。attention双矩阵占约19.1%，不可把网络推理98%耗时当作attention98%。
- 19路5x5邻域有效注意力配对7922（含pass自配对），dense配对131044。4/8局部层改为完全稀疏可在理想条件下减少约9%的Transformer主要MAC，非整网十几倍提速。中间张量/带宽收益需单独测。
- batch64/head6/token362时，一份显式FP16注意力矩阵约96MiB；是逻辑张量尺寸，不是实测峰值或整网常驻内存。
- 推荐先做可选CoreML原生SDPA后端对照batch16/32/64，验证最终编译、设备分配、FP16概率及价值误差，再测有效局面/秒。保留旧导出兼容，更新导出缓存版本防止复用旧图。
- 真正局部滑窗需保留逐点重叠邻域、边界mask、pass仅关注自身的语义；简单不重叠分块或改变global_every会改变模型行为。
- PyTorch已使用MHA need_weights=False，可能走SDPA；不能声称仅换API即可加速。CUDA FlashAttention不能直接套到当前CoreML/ANE后端。
