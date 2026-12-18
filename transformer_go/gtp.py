import re
import sys
import math
import time
from dataclasses import replace
from ._native import Board
from .search import SearchSession, search, choose_action
import numpy as np

LETTERS = "ABCDEFGHJKLMNOPQRST"


def parse_color(color):
    color = color.lower()
    if color in ("b", "black"): return 1
    if color in ("w", "white"): return -1
    raise ValueError("expected black or white")


def to_action(coord, size):
    coord = coord.upper()
    if coord == "PASS": return size*size
    if not re.fullmatch(r"[A-HJ-T][1-9][0-9]?", coord):
        raise ValueError("invalid GTP coordinate")
    col, row = LETTERS.index(coord[0]), size-int(coord[1:])
    if not (0 <= row < size and col < size): raise ValueError("coordinate outside board")
    return row*size+col


def to_coord(action, size):
    if action == size*size: return "pass"
    row, col = divmod(action, size)
    return f"{LETTERS[col]}{size-row}"


class GTP:
    commands = ("protocol_version", "name", "version", "known_command", "list_commands", "boardsize",
                "clear_board", "komi", "play", "genmove", "showboard", "final_score",
                "final_status_list", "undo", "quit", "kata-set-rules", "kgs-rules",
                "time_settings", "kgs-time_settings", "time_left")

    def __init__(self, config, evaluator, *, board_size=None, max_move_time=None, score_utility=0.0):
        if max_move_time is not None and (not math.isfinite(max_move_time) or max_move_time <= 0):
            raise ValueError("max_move_time must be finite and positive")
        if not math.isfinite(score_utility) or score_utility < 0:
            raise ValueError("score_utility must be finite and nonnegative")
        self.config, self.evaluator = config, evaluator
        self.board_size = board_size
        self.max_move_time = max_move_time
        self.score_utility = score_utility
        self.board = Board(config.board_size, config.komi, config.rules)
        self.undo = []
        self.rng = np.random.default_rng(config.seed)
        self.clock = None
        self.time_left = {}

    def move_budget(self, color):
        budget = self.max_move_time
        if self.clock is not None:
            system, main, overtime, count = self.clock
            seconds, stones = self.time_left.get(color, (main or overtime, 0 if main else count))
            if system == "byoyomi" and stones:
                allowance = seconds
            elif stones:
                allowance = seconds / stones
            else:
                allowance = seconds / max(10, self.board.size**2 - self.board.move_number // 2)
            # Leave time for GTP, the bridge, network latency and scheduling.
            allowance = max(0.0, min(allowance * 0.8, seconds - 1.0))
            budget = allowance if budget is None else min(budget, allowance)
        return budget

    def generate_move(self, color):
        if self.board.terminal():
            raise ValueError("game has ended")
        from .search import winning_pass
        if self.config.search.winning_pass and winning_pass(self.board):
            return self.board.size ** 2
        budget = self.move_budget(color)
        if budget is None:
            result = search(self.board, self.evaluator, self.config.search, self.config.seed,
                            score_utility=self.score_utility)
        else:
            # A native search call cannot be interrupted during a forward pass.
            # Grow one tree in batches and stop before starting another expensive batch.
            deadline = time.monotonic() + budget
            session = SearchSession()
            result = None
            target, slowest = 1, 0.0
            while time.monotonic() + slowest * 1.5 < deadline:
                started = time.monotonic()
                result = search(self.board, self.evaluator,
                                replace(self.config.search, simulations=target, fast_probability=0., tail_passes=0,
                                        opening_halving=False), self.config.seed,
                                score_utility=self.score_utility, session=session)
                slowest = max(slowest, time.monotonic() - started)
                if result.get("proven_pass") or target >= self.config.search.simulations:
                    break
                target = min(self.config.search.simulations, target + self.config.search.batch_size)
            if result is None:
                # No safe search time remains; return a legal move without doing inference.
                return int(np.flatnonzero(self.board.legal_mask())[0])
        return choose_action(result.get("decision_policy", result["policy"]), 0, self.rng)

    def execute(self, command, args):
        command = command.lower()
        if command not in self.commands: raise ValueError("unknown command")
        arity = {"known_command": 1, "boardsize": 1, "komi": 1, "play": 2, "genmove": 1,
                 "final_status_list": 1, "time_settings": 3, "time_left": 3, "kgs-rules": 1}
        if command in ("kata-set-rules", "kgs-time_settings"):
            if not args: raise ValueError("wrong number of arguments")
        elif len(args) != arity.get(command, 0): raise ValueError("wrong number of arguments")
        if command == "protocol_version": return "2"
        if command == "name": return "transformerGo"
        if command == "version": return "0.1.0"
        if command == "known_command": return "true" if args[0] in self.commands else "false"
        if command == "list_commands": return "\n".join(self.commands)
        if command == "boardsize":
            n = int(args[0])
            if self.board_size is not None and n != self.board_size:
                raise ValueError(f"this engine only accepts boardsize {self.board_size}")
            self.board = Board(n, self.board.komi, self.board.rules)
            self.undo.clear(); self.clock = None; self.time_left.clear(); return ""
        if command == "clear_board":
            self.board = Board(self.board.size, self.board.komi, self.board.rules)
            self.undo.clear(); self.clock = None; self.time_left.clear(); return ""
        if command in ("kata-set-rules", "kgs-rules"):
            if self.board.move_number: raise ValueError("set rules before playing; clear_board first")
            rules = " ".join(args)
            if command == "kgs-rules":
                rules = {"chinese": "chinese-ogs", "japanese": "japanese", "aga": "aga",
                         "new_zealand": "new-zealand"}.get(rules.lower())
                if rules is None: raise ValueError("unsupported rules")
            self.board = Board(self.board.size, self.board.komi, rules)
            return ""
        if command == "komi":
            if self.board.move_number: raise ValueError("set komi before playing; clear_board first")
            komi = float(args[0])
            if not math.isfinite(komi): raise ValueError("komi must be finite")
            self.board = Board(self.board.size, komi, self.board.rules); return ""
        if command in ("time_settings", "kgs-time_settings"):
            system, values = ("canadian", args) if command == "time_settings" else (args[0], args[1:])
            if system == "none" and not values:
                self.clock = None; self.time_left.clear(); return ""
            if system == "absolute" and len(values) == 1:
                values = [*values, "0", "0"]
            if system not in ("absolute", "byoyomi", "canadian") or len(values) != 3:
                raise ValueError("unsupported time settings")
            main, overtime, count = float(values[0]), float(values[1]), int(values[2])
            if (not all(math.isfinite(t) and t >= 0 for t in (main, overtime)) or count < 0 or
                    (system == "byoyomi" and (overtime <= 0 or count < 1))):
                raise ValueError("invalid time settings")
            self.clock = None if overtime > 0 and count == 0 else (system, main, overtime, count)
            self.time_left.clear(); return ""
        if command == "time_left":
            color, seconds, stones = parse_color(args[0]), float(args[1]), int(args[2])
            if not math.isfinite(seconds) or seconds < 0 or stones < 0:
                raise ValueError("invalid time left")
            self.time_left[color] = (seconds, stones)
            return ""
        if command in ("play", "genmove"):
            if parse_color(args[0]) != self.board.to_play: raise ValueError("out of turn")
            if command == "play": action = to_action(args[1], self.board.size)
            else:
                action = self.generate_move(parse_color(args[0]))
            new_board = self.board.play(action)
            self.undo.append(self.board); self.board = new_board
            return to_coord(action, self.board.size) if command == "genmove" else ""
        if command == "undo":
            if not self.undo: raise ValueError("cannot undo")
            self.board = self.undo.pop(); return ""
        if command == "showboard":
            symbols = {0: ".", 1: "X", -1: "O"}
            lines = [f"{self.board.size-r:2} " + " ".join(symbols[c] for c in self.board.cells[r*self.board.size:(r+1)*self.board.size]) for r in range(self.board.size)]
            return "\n" + "\n".join(lines) + "\n   " + " ".join(LETTERS[:self.board.size])
        if command == "final_score":
            if not self.board.terminal(): raise ValueError("game has not ended with two passes")
            if self.board.no_result(): return "Void"
            score = self.board.score()
            return "0" if score == 0 else f"{'B' if score>0 else 'W'}+{abs(score):g}"
        if command == "final_status_list":
            if args[0].lower() not in ("alive", "dead", "seki"):
                raise ValueError("argument must be alive, dead, or seki")
            dead = self.board.dead_stones()
            seki = self.board.seki()
            points = []
            for action, color in enumerate(self.board.cells):
                if args[0].lower() == "dead" and color != 0 and dead[action]:
                    points.append(to_coord(action, self.board.size))
                elif args[0].lower() == "alive" and color != 0 and not dead[action]:
                    points.append(to_coord(action, self.board.size))
                elif args[0].lower() == "seki" and color != 0 and seki[action]:
                    points.append(to_coord(action, self.board.size))
            return " ".join(points)
        return ""

    def run(self, source=sys.stdin, target=sys.stdout):
        for line in source:
            words = line.split("#", 1)[0].split()
            if not words: continue
            identifier = words.pop(0) if words[0].isdigit() else ""
            try:
                if not words: raise ValueError("missing command")
                command = words.pop(0).lower()
                answer = self.execute(command, words)
                target.write(f"={identifier} {answer}\n\n"); target.flush()
                if command == "quit": return
            except (ValueError, RuntimeError, IndexError) as exc:
                target.write(f"?{identifier} {exc}\n\n"); target.flush()
