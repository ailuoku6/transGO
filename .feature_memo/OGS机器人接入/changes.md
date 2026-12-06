# Changes

## 2026-12-06

- 完成本机启动器、版本锁、私有配置、GTP 规则/时间兼容、桥接内存补丁及使用文档。
- 安装：npm install --ignore-scripts --no-audit --no-fund，生成锁文件并安装 34 个依赖；未修改全局 npm。
- 测试：`.venv/bin/python -m pytest -q tests/test_ogs.py tests/test_pipeline.py tests/test_katago_adjudication.py tests/test_coreml.py` -> 142 passed、12 skipped（Core ML 硬件相关）。
- `.venv/bin/python scripts/ogs.py --check` -> 当前 runs/zero-9x9/best.pt 通过规则同步、simple/byoyomi 时钟、黑白落子、棋谱重放、终局计分与直接 GTP 输出自检。直接 GTP 含预热约 4.4 秒，空盘落子 E5；执行环境 torch 使用 CPU，不能视作 MPS/ANE 性能基准。
- `git diff --check` 和 Node 语法检查通过。本机配置权限 600，Git 忽略生效。无密钥默认启动返回明确提示，未联网。
- 早期离线配置检查因上游 fs.watch 保持进程而超时，已在检查模式显式退出；GTP 输出解析保留空成功响应后的空格，修复最终 quit 检查误报。
- 尚未进行真实 OGS 登录/线上对局；等待账号申请和本机填写 API Key。
