#!/usr/bin/env python3
"""Configure, check and run the official OGS bridge. Paths are relative to the repo."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "integrations" / "ogs"
DEFAULT_CONFIG = INTEGRATION / "ogs.local.json"


def private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def read_settings(path):
    settings = json.loads(path.read_text())
    expected = set(json.loads((INTEGRATION / "ogs.example.json").read_text()))
    if not isinstance(settings, dict) or set(settings) != expected:
        raise ValueError("配置字段应与 integrations/ogs/ogs.example.json 一致")
    if settings["server"] not in ("https://online-go.com", "https://beta.online-go.com"):
        raise ValueError("server 仅支持 OGS 正式站或 beta 站")
    if settings["inference_backend"] not in ("torch", "coreml"):
        raise ValueError("inference_backend 必须是 torch 或 coreml")
    if settings["coreml_execution"] not in ("ane", "dual"):
        raise ValueError("coreml_execution 必须是 ane 或 dual")
    if type(settings["simulations"]) is not int or not 1 <= settings["simulations"] <= 100000:
        raise ValueError("simulations 必须是 1 到 100000 的整数")
    cap = settings["max_move_time"]
    if type(cap) not in (float, int) or not math.isfinite(cap) or not 0 < cap <= 10:
        raise ValueError("max_move_time 必须大于 0 且不超过 10 秒")
    if type(settings["allow_ranked"]) is not bool:
        raise ValueError("allow_ranked 必须是布尔值")
    for key in ("checkpoint", "config"):
        if not isinstance(settings[key], str) or not settings[key]:
            raise ValueError(f"{key} 必须是文件路径")
        settings[key] = str((ROOT / settings[key]).resolve())
        if not Path(settings[key]).is_file():
            raise ValueError(f"找不到 {key}: {settings[key]}")
    settings["apikey"] = os.environ.get("OGS_API_KEY", settings["apikey"])
    if not isinstance(settings["apikey"], str):
        raise ValueError("apikey 必须是字符串")
    return settings


def engine_command(settings, checkpoint=None):
    return [sys.executable, "-u", "-m", "transformer_go.cli", "gtp",
            "--config", settings["config"], "--checkpoint", str(checkpoint or settings["checkpoint"]),
            "--board-size", "9", "--simulations", str(settings["simulations"]),
            "--max-move-time", str(settings["max_move_time"]), "--score-utility", "0.05", "--warmup",
            "--inference-backend", settings["inference_backend"],
            "--coreml-execution", settings["coreml_execution"]]


def bridge_config(settings, command, engine="transformerGo 9x9"):
    return {
        "apikey": settings["apikey"], "server": settings["server"], "engine": engine,
        "bot": {"command": command, "manager": "persistent", "enable_clock": True,
                "send_chats": False, "send_pv_data": False, "release_delay": 100,
                "persistent_idle_timeout": 86400000},
        "allowed_board_sizes": [9], "allowed_komi_range": [5.5, 7.5],
        "allow_unranked": True, "allow_ranked": settings["allow_ranked"],
        "allow_ranked_handicap": False, "allow_unranked_handicap": False,
        "allowed_time_control_systems": ["simple", "byoyomi"],
        "allowed_blitz_settings": None, "allowed_rapid_settings": None,
        "allowed_correspondence_settings": None,
        "allowed_live_settings": {
            "simple": {"per_move_time_range": [30, 300]},
            "byoyomi": {"main_time_range": [0, 3600], "period_time_range": [30, 300],
                        "periods_range": [1, 10]}, "concurrent_games": 1},
        "max_games_per_player": 1, "min_move_time": 0,
        "verbosity": 0, "log_game_chat": False,
        "greeting": {"en": "transformerGo: a self-trained 9x9 Go bot. Have a good game!",
                     "zh-cn": "我是 transformerGo，使用自主训练的 9 路权重。祝对局愉快！"},
        "farewell": {"en": "Thank you for the game!", "zh-cn": "谢谢对弈！"},
    }


def check_engine(command):
    # Use real weights and inference, but never connect to OGS or require an API key.
    transcript = "\n".join([
        "1 protocol_version", "2 boardsize 9", "3 clear_board", "4 kata-set-rules chinese-ogs",
        "5 komi 7.5", "6 kgs-time_settings byoyomi 0 30 5", "7 time_left black 30 5",
        "8 genmove black", "9 clear_board", "10 play black pass", "11 play white pass",
        "12 final_score", "13 final_status_list dead", "14 quit", "",
    ])
    started = time.monotonic()
    result = subprocess.run(command, input=transcript, text=True, capture_output=True,
                            cwd=ROOT, env=clean_env(), timeout=300)
    if result.returncode:
        # Child has no access to the key, so its diagnostics can be displayed safely.
        raise ValueError(f"GTP 启动失败：\n{result.stderr[-4000:]}")
    replies = result.stdout.rstrip("\r\n").split("\n\n")
    if len(replies) != 14 or any(not reply.startswith(f"={i} ") for i, reply in enumerate(replies, 1)):
        raise ValueError(f"GTP 自检失败：\n{result.stdout[-4000:]}")
    if replies[0].strip() != "=1 2" or replies[11].strip() != "=12 W+7.5":
        raise ValueError("GTP 协议版本或终局计分不符合预期")
    move = replies[7].split(maxsplit=1)[1]
    print(f"GTP 自检通过：真实权重落子 {move}，计时/规则/终局正常；含预热共 {time.monotonic()-started:.1f}s")


def clean_env():
    # The API key is only read by the launcher, never inherited by the GTP child.
    env = dict(os.environ)
    env.pop("OGS_API_KEY", None)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="local JSON settings")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init", action="store_true", help="create private local settings; do not overwrite")
    mode.add_argument("--check", action="store_true", help="validate bridge and run real GTP offline")
    mode.add_argument("--dry-run", action="store_true", help="show public settings, without connecting")
    args = parser.parse_args()
    if args.init:
        private_json(args.config, json.loads((INTEGRATION / "ogs.example.json").read_text()))
        print(f"已创建 {args.config}（权限 600）；填写机器人 API Key 后可连接。")
        return
    settings = read_settings(args.config)
    command = engine_command(settings)
    node = shutil.which("node")
    if not node or not (INTEGRATION / "node_modules" / "gtp2ogs").is_dir():
        raise ValueError("请先安装 Node.js，再运行 npm ci --ignore-scripts --prefix integrations/ogs")
    bridge = [node, str(INTEGRATION / "bridge.cjs")]
    if args.dry_run or args.check:
        # Feed only a dummy credential to offline checks, including error output.
        public = bridge_config({**settings, "apikey": "OFFLINE_CHECK"}, command)
        with tempfile.TemporaryDirectory(prefix="transformer-go-ogs-") as temporary:
            path = Path(temporary) / "config.json"
            private_json(path, public)
            subprocess.run([*bridge, "--check-config", "--config", str(path)], check=True,
                           cwd=ROOT, env=clean_env(), timeout=30)
            if args.check:
                subprocess.run([node, str(INTEGRATION / "check.cjs"), "--config", str(path)],
                               check=True, cwd=ROOT, env=clean_env(), timeout=300)
        print(json.dumps({"server": settings["server"], "boardsize": 9,
                          "allow_ranked": settings["allow_ranked"], "engine_command": command},
                         ensure_ascii=False, indent=2))
        if args.check:
            check_engine(command)
        return
    if not settings["apikey"].strip() or settings["apikey"] == "FILL_ME_IN":
        raise ValueError("请先在 ogs.local.json 的 apikey 字段填写机器人 API Key（或设置 OGS_API_KEY）")
    # Freeze the selected model so a training loop cannot change it between games.
    session = Path(tempfile.mkdtemp(prefix="session-", dir=make_run_dir()))
    snapshot = session / "model.pt"
    shutil.copyfile(settings["checkpoint"], snapshot)
    with snapshot.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    command = engine_command(settings, snapshot)
    descriptor = f"transformerGo 9x9 sha256={sha} visits={settings['simulations']} cap={settings['max_move_time']}s"
    runtime = session / "bridge.json"
    try:
        private_json(runtime, bridge_config(settings, command, descriptor))
        private_json(session / "model-info.json", {"engine": descriptor, "source": settings["checkpoint"],
                                                  "backend": settings["inference_backend"]})
        subprocess.run([*bridge, "--check-config", "--config", str(runtime)], check=True,
                       cwd=ROOT, env=clean_env(), timeout=30)
        # Fail locally before advertising an engine that cannot load or make moves.
        check_engine(command)
        print(f"连接 {settings['server']}；9×9，单局并发；权重 sha256={sha[:16]}；记录：{session}", flush=True)
        subprocess.run([*bridge, "--config", str(runtime)], check=True, cwd=ROOT, env=clean_env())
    finally:
        # Keep the model and public manifest for reproducibility; discard the credential.
        runtime.unlink(missing_ok=True)


def make_run_dir():
    path = ROOT / "runs" / "ogs"
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOGS 接入已停止。")
        sys.exit(130)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"OGS: {exc}", file=sys.stderr)
        sys.exit(1)
