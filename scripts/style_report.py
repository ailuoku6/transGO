"""Read self-play style trends and counted evaluation results without loading networks."""
import argparse
import json
from pathlib import Path


def report(root, last=10, branches=False):
    paths = sorted(root.glob("style-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    if not paths:
        print(f"尚无棋风记录，等待首轮自博弈完成。目录为 {root}")
        return
    print("轮次   来源        局数  可提手数   先验%   访问%   选择%   实提%  百手提子  连打%  首停后手数")
    def number(value, factor=1):
        return "-" if value is None else f"{value * factor:.2f}"

    openings = []
    def show(name, row):
        if not row or not row["games"]:
            return
        if row.get("opening_games"):
            openings.append((index, name, row))
        fields = ("capture_prior", "capture_visit_share", "capture_choice_rate", "capture_rate")
        rates = " ".join(f"{number(row[k], 100):>7}" for k in fields)
        print(f"{index:04d}   {name:<10} {row['games']:>4} {row['opportunities']:>8} {rates} "
              f"{number(row['captures_per_100']):>8} {number(row['repeat_atari_rate'], 100):>6} "
              f"{number(row['moves_after_first_pass']):>9}")

    for path in paths[-last:]:
        data = json.loads(path.read_text())
        index = data["iteration"]
        summary = data["summary"]
        show("main", summary["main"])
        if summary.get("prefix_kinds"):
            print("  随机或固定前缀局数", summary["prefix_kinds"])
            show("prefixes", summary["prefixes"])
        if branches:
            show("branches", summary.get("branches"))
        match = root / f"iteration-{index:04d}.json"
        evaluation = (json.loads(match.read_text()).get("evaluation") or {}) if match.exists() else {}
        style = evaluation.get("style", {})
        for side in ("candidate", "baseline"):
            show(side, style.get(side))
        for group, results in (("自博弈", summary), ("评估", style)):
            if results.get("missing_games"):
                print(f"  {group}有 {results['missing_games']} 盘缺少监控数据，已排除。")

    if openings:
        print("\n19 路自由开局，评估按执黑模型分组，首进角手数只计进过角的棋局")
        print("轮次   来源       局数   角%    边%   中腹%  星位%  首进角  20手无角%  一二线%   角先验%  角访问数  角策略%  深度   策略熵")
        for index, name, row in openings:
            fields = (("corner_rate",100), ("side_rate",100), ("center_rate",100), ("star_rate",100),
                      ("first_corner_move",1), ("empty_corners_20",100), ("outer_two_lines_rate",100),
                      ("corner_prior",100), ("corner_visits",1), ("corner_policy",100),
                      ("search_depth",1), ("policy_entropy",1))
            values = " ".join(number(row["opening_" + key], scale).rjust(7) for key, scale in fields)
            print(f"{index:04d}   {name:<10} {row['opening_games']:>4} {values}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/transfer-19x19-optimized"))
    parser.add_argument("--last", type=int, default=10)
    parser.add_argument("--branches", action="store_true")
    args = parser.parse_args()
    if args.last < 1:
        parser.error("--last must be positive")
    report(args.root, args.last, args.branches)
