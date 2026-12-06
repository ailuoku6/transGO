# Technical Notes

- 架构：`scripts/ogs.py` -> Node `integrations/ogs/bridge.cjs` -> 官方 gtp2ogs -> Python CLI GTP -> native 搜索及本地推理。
- npm 依赖位于 `integrations/ogs`，package-lock 固定完整依赖；安装时禁用生命周期脚本。
- 官方 npm 9.0.2 未发送规则，上游 main 已有对应实现。bridge.cjs 在内存中添加清盘后、贴目前的规则同步；唯一匹配保护，未修改 node_modules。
- GTP 用同一 SearchSession 分批扩展当前局面；按单手 cap 和 clock 预算在批次之间停止，不改变训练搜索接口。
- 启动时快照 checkpoint，避免训练 best 更新改变长期挂机的棋力；公开 manifest 保存指纹与来源。
- 默认 torch/auto，Core ML 可选但当前执行环境无法验证硬件运行。
- 用时 cap 是软限制，不能抢占正在执行的 native 批次/forward；默认挑战用时至少 30 秒。
