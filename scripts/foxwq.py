#!/usr/bin/env python3
"""Run a local FoxWQ AI protocol controller for the project's GTP engine."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "integrations" / "foxwq"
DEFAULT_CONFIG = INTEGRATION / "foxwq.local.json"
GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"


def private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def read_settings(path):
    settings = json.loads(path.read_text())
    expected = set(json.loads((INTEGRATION / "foxwq.example.json").read_text()))
    if not isinstance(settings, dict) or set(settings) != expected:
        raise ValueError("配置字段必须与 integrations/foxwq/foxwq.example.json 一致")
    if settings["inference_backend"] not in ("torch", "coreml"):
        raise ValueError("inference_backend 必须是 torch 或 coreml")
    if settings["coreml_execution"] not in ("ane", "dual"):
        raise ValueError("coreml_execution 必须是 ane 或 dual")
    if type(settings["simulations"]) is not int or not 1 <= settings["simulations"] <= 100000:
        raise ValueError("simulations 必须是 1 到 100000 的整数")
    cap = settings["max_move_time"]
    if type(cap) not in (int, float) or not math.isfinite(cap) or not 0 < cap <= 10:
        raise ValueError("max_move_time 必须大于 0 且不超过 10 秒")
    if settings["host"] not in ("127.0.0.1", "localhost"):
        raise ValueError("host 只允许本机回环地址，避免把对局控制端口暴露到网络")
    if type(settings["port"]) is not int or not 1024 <= settings["port"] <= 65535:
        raise ValueError("port 必须在 1024 到 65535 之间")
    for key in ("checkpoint", "config"):
        if not isinstance(settings[key], str) or not settings[key]:
            raise ValueError(f"{key} 必须是文件路径")
        settings[key] = str((ROOT / settings[key]).resolve())
        if not Path(settings[key]).is_file():
            raise ValueError(f"找不到 {key}: {settings[key]}")
    return settings


def engine_command(settings, checkpoint=None):
    return [sys.executable, "-u", "-m", "transformer_go.cli", "gtp",
            "--config", settings["config"], "--checkpoint", str(checkpoint or settings["checkpoint"]),
            "--board-size", "9", "--simulations", str(settings["simulations"]),
            "--max-move-time", str(settings["max_move_time"]), "--score-utility", "0.05", "--warmup",
            "--inference-backend", settings["inference_backend"],
            "--coreml-execution", settings["coreml_execution"]]


def checksum(payload):
    value = 0
    for byte in payload:
        value ^= byte
    return value


def encode_packet(payload):
    payload = payload.encode("ascii") if isinstance(payload, str) else payload
    if not payload.startswith(b"$"):
        payload = b"$" + payload
    if b"*" in payload or b"\r" in payload or b"\n" in payload:
        raise ValueError("Fox packet payload contains a reserved character")
    return payload + f"*{checksum(payload[1:]):02X}\r\n".encode("ascii")


def decode_packet(line):
    line = line.rstrip(b"\r\n")
    if not line.startswith(b"$") or b"*" not in line:
        raise ValueError("invalid Fox packet framing")
    payload, received = line[1:].rsplit(b"*", 1)
    if len(received) != 2:
        raise ValueError("invalid Fox packet checksum field")
    try:
        received_sum = int(received, 16)
        text = payload.decode("ascii")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("invalid Fox packet encoding") from exc
    if checksum(payload) != received_sum:
        raise ValueError("Fox packet checksum mismatch")
    fields = text.split(",")
    fields[0] = "$" + fields[0]
    return fields


def fox_coord(x, y, size):
    x, y = int(x), int(y)
    if not (0 <= x < size and 0 <= y < size and x < len(GTP_COLUMNS)):
        raise ValueError("Fox coordinate is outside the board")
    return f"{GTP_COLUMNS[x]}{size-y}"


def parse_move(item, size):
    parts = item.split("^")
    if len(parts) != 4:
        raise ValueError("invalid Fox move item")
    index, x, y = (int(v) for v in parts[:3])
    color = parts[3].upper()
    if index < 0 or color not in ("B", "W", "N"):
        raise ValueError("invalid Fox move index or color")
    if color == "N":
        return {"index": index, "color": "N", "coord": "pass"}
    return {"index": index, "color": color, "coord": fox_coord(x, y, size)}


def parse_history(items, size):
    moves = []
    for item in items:
        if item:
            move = parse_move(item, size)
            if move["index"] == 0 and move["color"] == "B":
                raise ValueError("本接入默认不接受让子对局")
            if move["index"] != len(moves) + 1:
                raise ValueError("Fox move sequence is not contiguous")
            moves.append(move)
    return moves


def parse_score(score):
    score = score.strip()
    if score == "0":
        return "0"
    if score.lower() in ("void", "resign", "unknown"):
        return "error"
    if len(score) > 2 and score[0].upper() in ("B", "W") and score[1] == "+":
        return score[0].upper() + "+" + score[2:]
    raise ValueError("unsupported GTP score")


class GTPProcess:
    def __init__(self, command, cwd=ROOT):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=cwd)
        self.sequence = 0
        try:
            self.call("protocol_version")
            self.call("boardsize 9")
        except Exception:
            self.close()
            raise

    def call(self, command):
        if self.proc.poll() is not None:
            raise RuntimeError("GTP engine exited")
        self.sequence += 1
        identifier = self.sequence
        self.proc.stdin.write(f"{identifier} {command}\n")
        self.proc.stdin.flush()
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("GTP engine closed stdout")
            if not line.strip():
                break
            lines.append(line.rstrip("\r\n"))
        if not lines or lines[0].split(maxsplit=1)[0] not in (f"={identifier}", f"?{identifier}"):
            raise RuntimeError("GTP engine returned an invalid response")
        if lines[0].startswith(f"?{identifier}"):
            raise RuntimeError(lines[0][len(f"?{identifier}"):].strip() or "GTP command failed")
        return lines[0][len(f"={identifier}"):].strip()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.call("quit")
            except Exception:
                self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


class FoxSession:
    def __init__(self, engine, on_log=print):
        self.engine = engine
        self.on_log = on_log
        self.size = 9
        self.komi = 7.5
        self.main_time = 0
        self.overtime = 30
        self.periods = 5
        self.moves = []
        self.ai_color = None
        self.last_ai_turn_key = None
        self.last_time_left = None

    def _sync_engine(self):
        self.engine.call("clear_board")
        self.engine.call(f"boardsize {self.size}")
        self.engine.call(f"komi {self.komi:g}")
        self.engine.call("kata-set-rules chinese")
        self.engine.call(f"kgs-time_settings byoyomi {self.main_time:g} {self.overtime:g} {self.periods}")
        for index, move in enumerate(self.moves):
            if move["color"] == "N":
                color = "black" if index % 2 == 0 else "white"
                self.engine.call(f"play {color} pass")
            else:
                color = "black" if move["color"] == "B" else "white"
                self.engine.call(f"play {color} {move['coord']}")
        if self.last_time_left is not None:
            color = "black" if len(self.moves) % 2 == 0 else "white"
            seconds, periods = self.last_time_left
            self.engine.call(f"time_left {color} {seconds} {periods}")

    def _append(self, move):
        if move["index"] <= len(self.moves):
            return
        if move["index"] != len(self.moves) + 1:
            raise ValueError("Fox move sequence has a gap")
        self.moves.append(move)

    def _respond_move(self, send):
        key = (self.ai_color, len(self.moves), tuple((m["color"], m["coord"]) for m in self.moves))
        if key == self.last_ai_turn_key:
            return
        self.last_ai_turn_key = key
        self._sync_engine()
        color_word = "black" if self.ai_color == "B" else "white"
        coord = self.engine.call(f"genmove {color_word}").lower()
        if coord == "pass":
            send(f"$AFSKIP,{self.ai_color}")
            self.moves.append({"index": len(self.moves) + 1, "color": self.ai_color, "coord": "pass"})
            self.on_log(f"AI passes as {self.ai_color}")
            return
        if coord == "resign":
            send(f"$AFGIVEUP,{self.ai_color}")
            return
        if len(coord) < 2 or coord[0].upper() not in GTP_COLUMNS:
            raise ValueError(f"GTP engine returned invalid move: {coord}")
        x = GTP_COLUMNS.index(coord[0].upper())
        y = self.size - int(coord[1:])
        if not (0 <= x < self.size and 0 <= y < self.size):
            raise ValueError(f"GTP engine returned out-of-board move: {coord}")
        move_index = len(self.moves) + 1
        send(f"$AFPLAY,{self.ai_color},{move_index}^{x}^{y}^{self.ai_color}")
        self.moves.append({"index": move_index, "color": self.ai_color, "coord": coord.upper()})
        self.on_log(f"AI plays {coord.upper()} as {self.ai_color}")

    def handle(self, fields, send):
        command, values = fields[0].upper(), fields[1:]
        if command == "$FARULE":
            if len(values) < 5:
                raise ValueError("truncated FARULE")
            size, main, overtime, periods = map(int, values[:4])
            komi = float(values[4]) / 100
            if size != 9:
                self.on_log(f"Rejected {size}x{size} game (only 9x9 enabled)")
                return
            if values[5:]:
                self.on_log("Rejected handicap game (handicap disabled)")
                return
            self.size, self.main_time, self.overtime, self.periods, self.komi = size, main, overtime, periods, komi
            self.moves = []
            self.ai_color = None
            self.last_ai_turn_key = None
            self.last_time_left = None
            return
        if command == "$FASTATUS":
            if not values:
                raise ValueError("truncated FASTATUS")
            if values[0] == "0":
                self.moves = []
                self.ai_color = None
                self.last_ai_turn_key = None
                self.last_time_left = None
                return
            if len(values) < 2:
                raise ValueError("truncated FASTATUS")
            self.ai_color = values[1].upper()
            self.moves = parse_history(values[2:], self.size)
            self.last_ai_turn_key = None
            return
        if command == "$FAMOVE":
            if len(values) < 3:
                raise ValueError("truncated FAMOVE")
            ai_turn, self.ai_color = values[0] == "1", values[1].upper()
            move = parse_move(values[2], self.size)
            if move["color"] != "N":
                self._append(move)
            if ai_turn:
                self._respond_move(send)
            return
        if command == "$FASKIP":
            if len(values) < 2:
                raise ValueError("truncated FASKIP")
            ai_turn, self.ai_color = values[0] == "1", values[1].upper()
            if ai_turn:
                color = "W" if self.ai_color == "B" else "B"
                self._append({"index": len(self.moves) + 1, "color": color, "coord": "pass"})
                self._respond_move(send)
            return
        if command == "$FATIMELEFT":
            if len(values) < 3:
                raise ValueError("truncated FATIMELEFT")
            seconds, _, periods = int(values[0]), int(values[1]), int(values[2])
            self.last_time_left = (seconds, periods)
            return
        if command == "$FARESULT":
            self.on_log(f"Game result: {','.join(values)}")
            self.last_ai_turn_key = None
            return
        if command == "$FASCORE":
            if not values:
                raise ValueError("truncated FASCORE")
            try:
                self._sync_engine()
                score = parse_score(self.engine.call("final_score"))
            except RuntimeError:
                score = "error"
            send(f"$AFSCORE,{values[0]},{score}")
            return
        self.on_log(f"Ignoring unsupported Fox command: {command}")


def handle_client(conn, address, command):
    print(f"野狐客户端已连接：{address}", flush=True)
    engine = GTPProcess(command)
    session = FoxSession(engine)
    try:
        stream = conn.makefile("rb")
        for line in stream:
            fields = decode_packet(line)
            session.handle(fields, lambda message: conn.sendall(encode_packet(message)))
    finally:
        engine.close()
        conn.close()
        print(f"野狐客户端已断开：{address}", flush=True)


def check_engine(command):
    engine = GTPProcess(command)
    try:
        session = FoxSession(engine, on_log=lambda _: None)
        sent = []
        session.handle(["$FARULE", "9", "0", "30", "5", "650"], sent.append)
        session.handle(["$FASTATUS", "1", "B"], sent.append)
        session.handle(["$FAMOVE", "1", "B", "0^0^0^N"], sent.append)
        if len(sent) != 1 or not sent[0].startswith("$AFPLAY,B,1^"):
            raise ValueError(f"Fox/GTP offline check failed: {sent}")
        fields = decode_packet(encode_packet("$FAMOVE,1,W,1^2^3^B"))
        if fields != ["$FAMOVE", "1", "W", "1^2^3^B"]:
            raise ValueError("Fox packet roundtrip failed")
        print(f"野狐控制器离线检查通过：引擎落子 {session.moves[-1]['coord']}，协议包校验正常")
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--init", action="store_true", help="创建本机私有配置，不覆盖已有文件")
    modes.add_argument("--check", action="store_true", help="启动真实引擎做离线协议检查")
    modes.add_argument("--dry-run", action="store_true", help="显示监听和引擎参数，不加载模型")
    args = parser.parse_args()
    if args.init:
        private_json(args.config, json.loads((INTEGRATION / "foxwq.example.json").read_text()))
        print(f"已创建 {args.config}（权限 600）。")
        return
    settings = read_settings(args.config)
    command = engine_command(settings)
    if args.dry_run:
        print(json.dumps({"listen": f"{settings['host']}:{settings['port']}", "boardsize": 9,
                          "engine_command": command}, ensure_ascii=False, indent=2))
        return
    if args.check:
        check_engine(command)
        return
    run_root = ROOT / "runs"
    run_root.mkdir(parents=True, exist_ok=True)
    session_dir = Path(tempfile.mkdtemp(prefix="foxwq-", dir=run_root))
    snapshot = session_dir / "model.pt"
    shutil.copyfile(settings["checkpoint"], snapshot)
    with snapshot.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    command = engine_command(settings, snapshot)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((settings["host"], settings["port"]))
    server.listen(1)
    print(f"监听 {settings['host']}:{settings['port']}；9×9；权重 sha256={sha[:16]}", flush=True)
    try:
        while True:
            conn, address = server.accept()
            try:
                handle_client(conn, address, command)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"野狐连接错误：{exc}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("\n野狐接入已停止。")
    finally:
        server.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"FoxWQ: {exc}", file=sys.stderr)
        sys.exit(1)
