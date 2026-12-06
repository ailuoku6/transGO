# Protocols and Contracts

- 用户配置模板：`integrations/ogs/ogs.example.json`；本机配置：`ogs.local.json`，权限 600，Git 忽略。
- apikey 可由 OGS_API_KEY 覆盖；不写入命令行/公开 manifest/日志，清理后再传子进程环境。
- 运行时 bridge.json 位于 runs/ogs/session-*（目录权限 700），正常退出删除；强制杀死可能残留，文档已说明。
- 默认：9×9、200 模拟、5 秒软 cap、score_utility 0.05、无让子、贴目 5.5–7.5、live 一局并发、只接受不计分挑战；simple/byoyomi 下限 30 秒。
- GTP 新增 kata-set-rules、kgs-rules、time_settings、kgs-time_settings、time_left；boardsize/komi/clear_board 保留动态规则。
- 平台 Chinese 映射 chinese-ogs（PSK），另支持 Japanese/Korean/AGA/Ing/NZ 的 native 规则同步；训练以中国规则为主。
- 默认不接受让子，不支持任意预置局面；首盘应为普通空盘。
- --check 完全离线，dummy key；--dry-run 仅配置校验和公开参数；默认启动模式有本地预检后才连接。
- OGS 2026 年 4 月机制：人机不影响人类评级，机器人仅部分筛选对局更新评级；allow_ranked 只控制桥接筛选。
