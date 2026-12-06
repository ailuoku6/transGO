# Handoff

从 `index.md` 和 `integrations/ogs/README.md` 恢复。

本地接入已完成：依赖已安装，ogs.local.json 已创建（忽略且权限 600），142 passed/12 skipped，真实 9×9 best 权重通过离线官方桥接。用户还没有 OGS 机器人账号，明确要求先做好本地接入，因此没有线上登录或实战。

用户申请 bot 标记与运营者关联后，在本机配置填写 API Key；执行 `.venv/bin/python scripts/ogs.py --check`，然后 `.venv/bin/python scripts/ogs.py`。首盘建议 Chinese/7.5/每步30秒/不计分。

注意：不要读取或回显真实 API Key。发布版规则同步需 bridge.cjs 内存补丁，升级 gtp2ogs 时复核；5 秒 cap 是批次间软限制。运行模型会快照到 runs/ogs/session-*，训练 best 更新不影响已启动实例。工作区原有大量未提交训练改动，不要重置。
