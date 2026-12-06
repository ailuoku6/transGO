import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("foxwq", ROOT / "scripts/foxwq.py")
foxwq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(foxwq)


class FakeEngine:
    def __init__(self, move="D4"):
        self.commands = []
        self.move = move

    def call(self, command):
        self.commands.append(command)
        if command.startswith("genmove "):
            return self.move
        if command == "final_score":
            return "W+0.5"
        return ""


def test_protocol_packet_checksum_roundtrip_and_validation():
    packet = foxwq.encode_packet("$FAMOVE,1,W,1^2^3^B")
    assert packet.endswith(b"\r\n")
    assert foxwq.decode_packet(packet) == ["$FAMOVE", "1", "W", "1^2^3^B"]
    with pytest.raises(ValueError, match="checksum"):
        foxwq.decode_packet(packet.replace(b"3^B", b"3^W"))


def test_fox_coordinates_convert_from_top_left_origin():
    assert foxwq.fox_coord(0, 0, 9) == "A9"
    assert foxwq.fox_coord(8, 8, 9) == "J1"
    with pytest.raises(ValueError, match="outside"):
        foxwq.fox_coord(9, 0, 9)


def test_game_history_and_ai_move_are_synced_and_returned():
    engine = FakeEngine("J1")
    session = foxwq.FoxSession(engine, on_log=lambda _: None)
    sent = []
    session.handle(["$FARULE", "9", "60", "30", "5", "650"], sent.append)
    session.handle(["$FASTATUS", "1", "W", "1^4^4^B"], sent.append)
    session.handle(["$FAMOVE", "1", "W", "1^4^4^B"], sent.append)

    assert sent == ["$AFPLAY,W,2^8^8^W"]
    assert "clear_board" in engine.commands
    assert "play black E5" in engine.commands
    assert "genmove white" in engine.commands
    assert session.moves[-1] == {"index": 2, "color": "W", "coord": "J1"}


def test_opponent_pass_is_replayed_before_ai_responds():
    engine = FakeEngine("A9")
    session = foxwq.FoxSession(engine, on_log=lambda _: None)
    sent = []
    session.handle(["$FARULE", "9", "60", "30", "5", "650"], sent.append)
    session.handle(["$FASKIP", "1", "W"], sent.append)

    assert "play black pass" in engine.commands
    assert sent == ["$AFPLAY,W,2^0^0^W"]


def test_handicap_and_other_board_sizes_are_rejected():
    engine = FakeEngine()
    messages = []
    session = foxwq.FoxSession(engine, on_log=messages.append)
    session.handle(["$FARULE", "13", "60", "30", "5", "650"], lambda _: None)
    assert any("only 9x9" in message for message in messages)
    session.handle(["$FARULE", "9", "60", "30", "5", "650", "0^2^2^B"], lambda _: None)
    assert any("handicap" in message for message in messages)
