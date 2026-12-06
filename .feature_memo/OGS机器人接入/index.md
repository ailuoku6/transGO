# OGS机器人接入

- Status: done（本地接入完成；线上账号尚未申请）
- Last updated: 2026-12-06
- Current focus: 用户申请独立 bot 账号后，填写本机 API Key 并进行首盘线上验证。
- Workspace: `transformerGo`

## Document Map

- `../recording-preferences.md`: 记录偏好，目前无额外要求。
- `brief.md`: 用户目标与验收边界。
- `tech.md`: 桥接架构和兼容补丁。
- `protocol.md`: 配置、规则、计时和密钥约定。
- `files.md`: 修改文件。
- `decisions.md`: 方案依据。
- `changes.md`: 验证记录。
- `handoff.md`: 后续接入入口。

## Latest Summary

- 本机安装锁定的 gtp2ogs 9.0.2；创建被 Git 忽略的本地配置（不记录密钥）。
- 142 passed、12 skipped；当前真实 9×9 best 权重通过完整离线桥接和直接 GTP 自检。
- 用户明确表示还没有账号，先完成本地接入；未创建账号、联系版主或连接线上。

## Next Actions

- 参照 `integrations/ogs/README.md` 申请 bot 标记和运营者关联。
- 用户在本机填写 API Key 后运行启动器，先验证 Chinese / 7.5 贴目 / 每步 30 秒的正常空盘对局。
