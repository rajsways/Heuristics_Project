"""
Build the report summary table from result_*.json files.

Gap metric (per assignment brief): (UB - obj) / obj.
Only runs with time_limit >= 299 s are included (i.e., the official runs).

Usage: python summarize.py [results_dir]
Writes results_summary.csv and prints a per-replication + summary table.
"""

import csv
import glob
import json
import os
import sys
from collections import defaultdict

UPPER_BOUNDS = {"m2n20Q10s000c2": 33, "m2n20Q20s000c2": 37,
                "m2n30Q10s000c2": 60, "m2n30Q20s000c2": 61}


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__))
    by_inst = defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(d, "result_*.json"))):
        with open(fp) as f:
            res = json.load(f)
        if res.get("time_limit", 0) < 299:
            continue
        by_inst[res["instance"].replace(".tsp", "")].append(res)

    rows = []
    print(f"{'instance':<18}{'seed':>5}{'obj':>6}{'UB':>5}{'gap %':>8}"
          f"{'route time':>12}{'t best (s)':>11}")
    for name in sorted(by_inst):
        ub = UPPER_BOUNDS[name]
        gaps = []
        for res in sorted(by_inst[name], key=lambda r: r["seed"]):
            gap = (ub - res["objective"]) / res["objective"] * 100
            gaps.append(gap)
            t_best = res["history"][-1][0] if res["history"] else 0.0
            print(f"{name:<18}{res['seed']:>5}{res['objective']:>6}{ub:>5}"
                  f"{gap:>8.2f}{res['route_time']:>12.3f}{t_best:>11.1f}")
            rows.append([name, res["seed"], res["objective"], ub,
                         round(gap, 2), round(res["route_time"], 3),
                         round(t_best, 1)])
        if gaps:
            print(f"{name:<18}{'':>5}{'':>6}{'':>5}"
                  f"  min {min(gaps):.2f} / mean {sum(gaps)/len(gaps):.2f}"
                  f" / max {max(gaps):.2f}\n")

    out = os.path.join(d, "results_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "seed", "objective", "upper_bound",
                    "gap_percent", "route_time_h", "time_of_best_s"])
        w.writerows(rows)
    print(f"written {os.path.basename(out)}")


if __name__ == "__main__":
    main()
