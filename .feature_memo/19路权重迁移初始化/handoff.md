# 接续

从 index.md 恢复，最新性能结论见 SDPA验证报告.md。初始化与本轮 SDPA 验证已完成，没有待完成实施项。

- 用户选择9路best迁移19路，来源step863500。目标runs/transfer-19x19初始best/learner/initial为step0、优化器重置、完整继承参数；不要重新初始化。initial.pt是固定参考，SHA-256见protocol.md。
- configs/transfer-19x19.yaml：lr1e-4、replay100000、400 simulations，每轮64局。不能用zero配置接续，完整Config严格校验。
- 用户后来已启动loop，8/8 workers、CoreML batch64、集中batch128、min_moves150、晋级0.55。此次未停止/重启；基准后期未再见原进程，不能据此推断运行结果。
- 自博弈约98%耗时在完整网络推理，不是注意力占98%。见performance-2026-12-06.md。
- 全层原生SDPA：PyTorch/MIL通过，但本机编译后局部mask错误，生产禁止。历史源码coreml-experimental-variants.py及日志保留；diagnose_masked_sdpa.py依赖历史模式。
- 安全全局层SDPA和Query分块通过相对显式数值对照，未确认稳定收益，默认仍explicit。可用benchmarks/coreml_attention.py重测；安全变体只供程序化/基准。
- 默认已接入复制优化，显式缓存兼容，旧进程不会热加载。CPU softmax保留；计算静态首选ANE，未测实时利用率。
- 全套262 passed/14 skipped；实机CoreML 9 passed。未改训练权重、配置或replay，无需重复实机测试，除非改动相关代码。
