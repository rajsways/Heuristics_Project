"""
Full experiment batch for the report - run this on YOUR OWN machine.

Runs the scatter search 5 times (seeds 1-5) on each of the 4 instances,
300 s per run, sequentially (~100 minutes total). Writes one
result_<instance>_s<seed>.json per run, then prints the gap summary table.

Usage: python run_experiments.py [time_limit_sec]
Afterwards: python summarize.py   (gap table)
            python visualize.py   (route + convergence plots)
"""

import json
import os
import sys

from stsppd_ss import Instance, find_instance, scatter_search, check_feasible

INSTANCES = ["m2n20Q10s000c2", "m2n20Q20s000c2",
             "m2n30Q10s000c2", "m2n30Q20s000c2"]
SEEDS = [1, 2, 3, 4, 5]
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    time_limit = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
    for name in INSTANCES:
        inst = Instance(find_instance(name + ".tsp"))
        for seed in SEEDS:
            print(f"\n##### {name} seed {seed} ({time_limit:.0f}s) #####")
            best, history = scatter_search(inst, time_limit, seed)
            check_feasible(inst, best["route"], best["obj"])
            out = {"instance": name + ".tsp", "seed": seed,
                   "time_limit": time_limit, "objective": best["obj"],
                   "route": [v + 1 for v in best["route"]],
                   "route_time": best["time"], "history": history}
            fp = os.path.join(HERE, f"result_{name}_s{seed}.json")
            with open(fp, "w") as f:
                json.dump(out, f, indent=1)
            print(f"saved {os.path.basename(fp)} (obj {best['obj']})")
    os.system(f'"{sys.executable}" "{os.path.join(HERE, "summarize.py")}"')


if __name__ == "__main__":
    main()
