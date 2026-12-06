# Files

| 路径 | 用途 |
| --- | --- |
| `scripts/ogs.py` | 本机配置初始化、自检、快照和启动 |
| `integrations/ogs/package.json` / `package-lock.json` | 锁定官方桥接依赖 |
| `integrations/ogs/bridge.cjs` | 内存规则同步补丁、离线配置验证 |
| `integrations/ogs/check.cjs` | 官方 Bot 类到真实 Python 引擎的离线往返 |
| `integrations/ogs/ogs.example.json` | 可提交配置模板 |
| `integrations/ogs/README.md` | 账号申请、启动、参数和限制 |
| `transformer_go/gtp.py` | 动态规则、时钟、分批搜索、棋盘尺寸锁 |
| `transformer_go/cli.py` | GTP 参数、预热、标准输出隔离、关闭推理资源 |
| `tests/test_ogs.py` | 16 项配置/规则/时钟/协议集成测试 |
| `.gitignore` / `README.md` | 忽略本机配置和依赖；使用入口 |

开始时已有大量训练/推理未提交改动，未重置或覆盖；cli.py 与 README.md 的变更在原工作区基础上增量加入。没有创建提交。
