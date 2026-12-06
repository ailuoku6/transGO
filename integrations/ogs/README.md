# OGS 9×9 机器人接入

使用官方 `gtp2ogs@9.0.2` 将本机 GTP 引擎连接到 [OGS](https://online-go.com/)。权重和推理始终在本机运行，平台只接收落子。接入入口是 `scripts/ogs.py`，从任何目录启动均可；下列命令按仓库根目录执行。

## 本地准备

项目 Python 环境需已安装、native 扩展可用，另外需要 Node.js（建议 22 或 24）。桥接依赖锁在本目录，不使用全局 npm 安装。

```bash
npm ci --ignore-scripts --prefix integrations/ogs
.venv/bin/python scripts/ogs.py --init
.venv/bin/python scripts/ogs.py --check
```

`--init` 创建权限为 `600` 的 `integrations/ogs/ogs.local.json`，已有文件不会覆盖。该文件已被 Git 忽略。当前工作区已创建此文件并安装依赖，后续直接执行 `--check` 即可。

`--check` 不连接外部服务器、不需要账号或 API Key，依次完成：

- 使用安装包本身的配置校验器验证生成配置。
- 使用真正的官方 Bot 类启动 Python GTP 子进程，仅替换网络 socket；验证规则同步、单步用时、日式读秒、落子解析、已有棋谱重放和终局计分。
- 直接运行真实 checkpoint 的 GTP 协议自检，检查标准输出不混入日志。

只查看启动参数、不加载权重：

```bash
.venv/bin/python scripts/ogs.py --dry-run
```

## 申请机器人账号

按 [OGS 官方桥接文档](https://github.com/online-go/gtp2ogs#obtaining-an-api-key)：

1. 注册一个自己的普通账号，再单独注册机器人账号。
2. 联系 OGS 版主，提供两个账号，请为机器人账号添加 bot 标记，并将自己设为运营者。
3. 用自己的普通账号打开机器人资料页，生成机器人 API Key。
4. 将 API Key 填入本机 `ogs.local.json` 的 `apikey` 字段；不要提交该文件或把密钥发到聊天中。也可用环境变量 `OGS_API_KEY` 覆盖该字段。

可向版主说明：

```text
Hello, I'd like to register a 9x9 Go bot.
Human/operator account: <your human account>
Bot account: <your bot account>
Engine: transformerGo, my own Transformer + MCTS engine, trained with self-play.
Connection: gtp2ogs; runs on my own computer.
Initially: unranked 9x9 games, no handicap, one concurrent live game.
Could you please flag the bot account and associate it with my operator account?
```

以上文本仅供你自行填写并发送，接入脚本不会替你发消息或创建账号。

## 连接和停止

填写 API Key 后运行：

```bash
.venv/bin/python scripts/ogs.py
```

启动时会把选定 checkpoint 复制到 `runs/ogs/session-*/model.pt`，计算 SHA-256，再运行本地预检；通过后才连接 OGS。所有对局使用这份固定权重，训练程序更新原来的 `best.pt` 不会改变本次机器人实例。`model-info.json` 记录来源、指纹和推理后端，OGS 的 engine 信息含权重指纹与搜索预算。

终端保持运行，本机需联网并保持唤醒。按 `Ctrl+C` 停止；请在对局结束后停止。退出会删除含 API Key 的临时 `bridge.json`；若进程被强制杀死，残留文件位于权限为 `700` 的 session 目录中，恢复后可自行删除。模型快照与公开记录会保留，长期使用可清理旧 session 以节省空间。

不需要开放本机端口，也不需要上传权重。

## 默认对局条件与参数

| 项目 | 默认值 |
| --- | --- |
| 权重 | `runs/zero-9x9/best.pt` |
| 棋盘 | 仅 9×9，同时在 GTP 层锁定并检查 checkpoint 尺寸 |
| 搜索 | 每手最多 200 次模拟，`score_utility=0.05`，无根噪声，访问次数首选 |
| 搜索用时 | 每手软上限 5 秒，结合剩余时间缩减并预留传输余量 |
| 推理 | `torch`，设备由项目已有的 `auto` 逻辑选择 |
| 同时对局 | 仅 live 档，最多 1 局；关闭 blitz、rapid 和 correspondence |
| 用时方式 | 每步 30–300 秒，或读秒 30–300 秒、1–10 次、主时间 0–3600 秒 |
| 让子 | 禁止 |
| 贴目 | 5.5–7.5 |
| 计分挑战开关 | `allow_ranked: false`，初期只接受不计分挑战 |
| 规则 | 按 OGS 对局同步 Chinese-OGS、Japanese、Korean、AGA、Ing、New Zealand |

建议先用 Chinese 规则、7.5 贴目、每步 30 秒做正常空盘对局。模型主要训练于中国规则，其他规则的实力要单独评估。不支持让子和任意预置局面。

`max_move_time` 是在推理批次之间检查的**软上限**，正在执行的 native 搜索批次/神经网络 forward 无法中途抢占，不能保证严格在该时间内返回。脚本在接受 GTP 命令前预热推理，并默认拒绝短用时对局。不要把该上限当作操作系统级超时保证。

参数在本机 JSON 中修改：

```json
{
  "apikey": "FILL_ME_IN",
  "server": "https://online-go.com",
  "checkpoint": "runs/zero-9x9/best.pt",
  "config": "configs/tiny.yaml",
  "inference_backend": "torch",
  "coreml_execution": "ane",
  "simulations": 200,
  "max_move_time": 5.0,
  "allow_ranked": false
}
```

`checkpoint` 和 `config` 的相对路径以仓库根目录为准。调整设置或权重后，等当前对局结束再重启。

Apple Silicon 上若已安装 Core ML 依赖，可改为 `"inference_backend": "coreml"`，先重新运行 `--check`。默认 `coreml_execution: ane`；也支持项目已有的 `dual` 模式。硬件耗时请在本机验证。

测试站用 `"server": "https://beta.online-go.com"`，需要在测试站单独申请 bot 标记和 API Key。

确认线上运行稳定后可将 `allow_ranked` 改为 `true`。这只是桥接客户端的挑战筛选开关：根据 [OGS 2026 年 4 月公告](https://online-go.com/whats-new/4)，人机对局不影响人类评级，机器人评级也仅由部分筛选后的对局更新，不是每盘都会涨跌分。

## 兼容补丁与维护

npm 发布的 `gtp2ogs@9.0.2` 没有把对局规则传给 GTP 引擎，而官方 main 分支的 `src/Bot.ts` 已有规则同步。`bridge.cjs` 对锁定发布版做一处内存补丁：在清盘后、设置贴目前发送 `kata-set-rules`；中国规则明确使用 `chinese-ogs`（位置超级劫）。无法识别规则或发送失败时终止加载，避免悄悄用错误规则继续对局。

补丁不修改 `node_modules`，匹配点不唯一或消失时立即报错。升级 npm 依赖后应检查上游实现，移除或更新补丁，并运行：

```bash
.venv/bin/python -m pytest -q tests/test_ogs.py tests/test_pipeline.py tests/test_katago_adjudication.py
.venv/bin/python scripts/ogs.py --check
```

官方文档：[OGS Developer Resources](https://docs.online-go.com/)、[gtp2ogs](https://github.com/online-go/gtp2ogs)、[上游规则同步实现](https://github.com/online-go/gtp2ogs/blob/main/src/Bot.ts)。
