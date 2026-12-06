# 野狐围棋 AI 接入

本目录提供一个 macOS/Linux 可运行的野狐 AI 控制器，按野狐公开的 Fox AI TCP 协议与电脑版客户端通信，并通过 GTP 启动项目自己的 `transformerGo` 引擎。官方协议允许使用自编 Controller；官方 Windows FoxGTP 只是推荐方案。权重和推理都留在本机。

野狐账号必须先获得 AI 接入权限。请在野狐电脑客户端申请 AI 认证，或联系官方 `ai@foxwq.com`。未授权时不要连接真人对局。

## 配置

```bash
.venv/bin/python scripts/foxwq.py --init
```

`integrations/foxwq/foxwq.local.json` 权限为 `600`，已加入 Git 忽略。默认只接受 9 路、无贴子、无让子对局，监听 `127.0.0.1:6712`。

先进行离线检查：

```bash
.venv/bin/python scripts/foxwq.py --check
```

配置监听器后启动：

```bash
.venv/bin/python scripts/foxwq.py
```

然后在野狐电脑版的 AI 接入管理中连接 `127.0.0.1:6712`。只在本机监听，不需要公网开放端口。按 `Ctrl+C` 停止。

## 协议范围

- 校验野狐协议包的 XOR 校验码，处理状态、规则、着法、停着、计时和终局消息。
- 对局状态重放到 GTP 引擎；只有轮到 AI 时才搜索并回传落子。
- 默认关闭让子和非 9 路对局，避免不支持的局面被接收。
- 不会自动接受对局邀请或在野狐客户端中修改任何设置。
