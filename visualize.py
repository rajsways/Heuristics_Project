"""
Visualization for STSPPD scatter search results.

Reads the result_<instance>_s<seed>.json files written by stsppd_ss.py /
run_experiments.py and produces, for each instance: (i) a route plot of the
best solution and (ii) a convergence graph of all replications.
Only official runs (time_limit >= 299 s) are included.

Usage: python visualize.py [results_dir]
"""

import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stsppd_ss import Instance, find_instance

UPPER_BOUNDS = {"m2n20Q10s000c2": 33, "m2n20Q20s000c2": 37,
                "m2n30Q10s000c2": 60, "m2n30Q20s000c2": 61}


def plot_route(inst, res, out_png):
    xs = [c[0] for c in inst.coords]
    ys = [c[1] for c in inst.coords]
    route = [v - 1 for v in res["route"]]           # back to 0-based
    fig, ax = plt.subplots(figsize=(8.5, 7))

    path = [0] + route + [0]
    for a, b in zip(path, path[1:]):
        ax.annotate("", xy=inst.coords[b], xytext=inst.coords[a],
                    arrowprops=dict(arrowstyle="-|>", color="steelblue",
                                    lw=1.4, alpha=0.85))

    visited = set(route)
    for i in range(1, inst.n):
        q1, q2 = inst.q[i]
        if q1 >= 0 and q2 >= 0:
            color = "forestgreen"       # pure supplier
        elif q1 <= 0 and q2 <= 0:
            color = "crimson"           # pure demander
        else:
            color = "darkorange"        # mixed supply & demand
        filled = i in visited
        ax.scatter(xs[i], ys[i], s=110, c=color if filled else "white",
                   edgecolors=color, linewidths=1.6, zorder=3)
        ax.annotate(f"{i+1}", (xs[i], ys[i]), fontsize=7, ha="center",
                    va="center", zorder=4,
                    color="white" if filled else color)
        ax.annotate(f"({q1},{q2})", (xs[i], ys[i] + 0.045), fontsize=6.5,
                    ha="center", color="dimgray", zorder=4)

    ax.scatter(xs[0], ys[0], s=260, marker="*", c="black", zorder=5)
    ax.annotate("depot", (xs[0], ys[0] + 0.05), ha="center", fontsize=8)

    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="forestgreen",
                   mec="forestgreen", label="supplier"),
        plt.Line2D([], [], marker="o", ls="", mfc="crimson",
                   mec="crimson", label="demander"),
        plt.Line2D([], [], marker="o", ls="", mfc="darkorange",
                   mec="darkorange", label="supplier + demander"),
        plt.Line2D([], [], marker="o", ls="", mfc="white",
                   mec="gray", label="not visited"),
        plt.Line2D([], [], marker="*", ls="", mfc="black", mec="black",
                   ms=12, label="depot"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9,
              bbox_to_anchor=(1.01, 1.0))
    name = res["instance"].replace(".tsp", "")
    ub = UPPER_BOUNDS.get(name)
    gap = (f", gap {(ub - res['objective']) / res['objective'] * 100:.1f}%"
           if ub else "")
    ax.set_title(f"{name} - best route\nobjective {res['objective']} "
                 f"(UB {ub}{gap}), duration {res['route_time']:.2f} h / 8 h, "
                 f"{len(route)}/{inst.n - 1} customers", fontsize=10)
    ax.set_xlabel("x (scaled)")
    ax.set_ylabel("y (scaled)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_convergence(res_list, name, out_png, time_limit):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for res in sorted(res_list, key=lambda r: r["seed"]):
        h = res["history"]
        ts = [p[0] for p in h] + [time_limit]
        vs = [p[1] for p in h] + [h[-1][1]]
        ax.step(ts, vs, where="post",
                label=f"seed {res['seed']} (best {res['objective']})")
    ub = UPPER_BOUNDS.get(name)
    if ub:
        ax.axhline(ub, color="gray", ls="--", lw=1)
        ax.annotate(f"upper bound = {ub}", (time_limit * 0.99, ub),
                    ha="right", va="bottom", fontsize=8, color="gray")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("best objective (total satisfied demand)")
    ax.set_title(f"{name} - convergence of best solution", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(d, "result_*.json")))
    if not files:
        print("no result_*.json files found - run stsppd_ss.py first")
        return
    by_inst = defaultdict(list)
    for fp in files:
        with open(fp) as f:
            res = json.load(f)
        if res.get("time_limit", 0) < 299:      # skip short test runs
            continue
        by_inst[res["instance"].replace(".tsp", "")].append(res)

    for name, res_list in by_inst.items():
        inst = Instance(find_instance(name + ".tsp"))
        best = max(res_list, key=lambda r: r["objective"])
        plot_route(inst, best, os.path.join(d, f"route_{name}.png"))
        plot_convergence(res_list, name,
                         os.path.join(d, f"convergence_{name}.png"),
                         best.get("time_limit", 300))
        n_rep = len(res_list)
        print(name + f": {n_rep} replication(s), best {best['objective']}")


if __name__ == "__main__":
    main()
