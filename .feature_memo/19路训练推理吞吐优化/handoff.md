# 接续

先读异步16正式接入.md和async-production.json。用户最新明确要求将GPU独立图＋异步16/16改入生产，已完成；此前“仅实验不默认”的决定已被新授权取代。

- CoreML dual现在GPU使用独立linear图，ANE沿用layout（19路auto为channel_first）。公共InferenceServer自动启用独立设备队列；每设备一个在途任务，实际上限min(16, coreml_batch_size, inference_batch_size)。旧64/128命令自动限制到16。自博弈和candidate/baseline评估均覆盖，模型键隔离。
- GPU/ANE共享DeviceRuntime但各有独立RPC锁，错误/超时回收双方，最后owner关闭设备；直接同步API兼容，物理桶也≤16。异步forward_seconds是设备并发区间总和。精确缓存按设备隔离。
- 核心文件coreml_dual.py、inference.py、search.py；actors/pipeline/cli和README记录实际设置。无benchmarks依赖，无MLX升级，torch默认后端选项仍未改。
- 正式19路两轮各16次400模拟搜索8.307/8.663秒；8种请求长度六头按同分配直接参考逐位一致；两轮3路自博弈→MLX训练→双模型评估通过，learner step2，设备全部回收。完整回归368 passed/38 skipped；日志计数更正后目标测试37 passed/11 skipped。
- 用户此前看到并明确要求采用存在FP16差异的候选；历史扩展数值超0.005门槛仍见四方案实测报告.md，不能声称棋力非劣。历史前缀吞吐+43.2%不是完整训练轮保证。
- 新启动CoreML dual命令自动生效；运行中进程不会热更新。本轮未见训练在运行，未重启任何用户任务，initial SHA不变。
