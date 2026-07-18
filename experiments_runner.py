"""
Checkpointable runner for STSPPD scatter search experiments.

Runs one (instance, seed) scatter search in resumable wall-clock slices,
saving state to a pickle checkpoint between slices. The search logic mirrors
stsppd_ss.scatter_search exactly; only the time bookkeeping differs so a
300 s run can be split across several short executions.

Usage: python experiments_runner.py <instance> <seed> <slice_seconds> [total_seconds]
Writes result_<instance>_s<seed>.json when the run completes.
"""

import json
import os
import pickle
import random
import sys
import time

from stsppd_ss import (Instance, find_instance, grasp_construct, local_search,
                       build_ref_set, subset_generation, combine, exact_load,
                       check_feasible, P_SIZE, B1, ALPHA)

HERE = os.path.dirname(os.path.abspath(__file__))


class ResumableSS:
    def __init__(self, inst_name, seed, time_limit):
        self.inst_name = inst_name
        self.seed = seed
        self.time_limit = time_limit
        self.rng = random.Random(seed)
        self.elapsed = 0.0
        self.phase = "pop"
        self.pop = []
        self.ref = []
        self.pairs = []
        self.cands = []
        self.best = {"route": [], "obj": 0, "time": 0.0}
        self.history = []
        self.done = False
        # not pickled:
        self.inst = None
        self._wall0 = None
        self._base = None

    def __getstate__(self):
        d = self.__dict__.copy()
        d["inst"] = d["_wall0"] = d["_base"] = None
        return d

    def now(self):
        return self._base + (time.time() - self._wall0)

    def report(self, sol):
        obj = max(exact_load(self.inst, sol["route"]), sol["obj"])
        if obj > self.best["obj"]:
            self.best = {"route": list(sol["route"]), "obj": obj,
                         "time": sol["time"]}
            el = self.now()
            self.history.append((el, obj))
            print(f"[{el:7.2f}s] obj={obj} route_time={sol['time']:.3f}")

    def step(self, deadline):
        inst, rng = self.inst, self.rng
        if self.phase == "pop":
            r = grasp_construct(inst, rng, ALPHA)
            r, o, rt = local_search(inst, r, deadline)
            s = {"route": r, "obj": o, "time": rt, "new": True}
            self.pop.append(s)
            self.report(s)
            if len(self.pop) >= P_SIZE:
                if self.ref:                        # stagnation restart
                    keep = sorted(self.ref, key=lambda x: -x["obj"])[:B1]
                    for k in keep:
                        k["new"] = True
                    self.ref = build_ref_set(inst, keep + self.pop)
                else:
                    self.ref = build_ref_set(inst, self.pop)
                self.pop = []
                self.pairs = subset_generation(self.ref)
                for k in self.ref:
                    k["new"] = False
                self.cands = []
                self.phase = "combine"
        elif self.phase == "combine":
            if self.pairs:
                sa, sb = self.pairs.pop(0)
                r = combine(inst, sa, sb, rng)
                r, o, rt = local_search(inst, r, deadline)
                s = {"route": r, "obj": o, "time": rt, "new": True}
                self.cands.append(s)
                self.report(s)
            if not self.pairs:
                old_keys = {tuple(s["route"]) for s in self.ref}
                self.ref = build_ref_set(inst, self.ref + self.cands)
                for s in self.ref:
                    if tuple(s["route"]) in old_keys:
                        s["new"] = False
                self.cands = []
                if any(s["new"] for s in self.ref):
                    self.pairs = subset_generation(self.ref)
                    for s in self.ref:
                        s["new"] = False
                else:
                    self.phase = "pop"              # rebuild population


def run_slice(inst_name, seed, slice_sec, total_sec):
    tag = inst_name.replace(".tsp", "")
    ckpt = os.path.join(HERE, f"ckpt_{tag}_s{seed}.pkl")
    if os.path.isfile(ckpt):
        with open(ckpt, "rb") as f:
            run = pickle.load(f)
    else:
        run = ResumableSS(inst_name, seed, total_sec)
    if run.done:
        print(f"{tag} s{seed}: already done (obj {run.best['obj']})")
        return

    run.inst = Instance(find_instance(inst_name))
    run._wall0 = time.time()
    run._base = run.elapsed
    slice_end = run._wall0 + min(slice_sec, run.time_limit - run.elapsed)

    while time.time() < slice_end and run.now() < run.time_limit:
        run.step(slice_end)
    run.elapsed = run.now()
    if run.elapsed >= run.time_limit - 0.5:
        run.done = True

    if run.done:
        check_feasible(run.inst, run.best["route"], run.best["obj"])
        out = {"instance": inst_name if inst_name.endswith(".tsp")
               else inst_name + ".tsp",
               "seed": seed, "time_limit": run.time_limit,
               "objective": run.best["obj"],
               "route": [v + 1 for v in run.best["route"]],
               "route_time": run.best["time"], "history": run.history}
        with open(os.path.join(HERE, f"result_{tag}_s{seed}.json"), "w") as f:
            json.dump(out, f, indent=1)
        print(f"{tag} s{seed}: DONE obj={run.best['obj']} "
              f"({run.elapsed:.0f}s used)")
    else:
        print(f"{tag} s{seed}: at {run.elapsed:.0f}/{run.time_limit:.0f}s, "
              f"best so far {run.best['obj']}")
    with open(ckpt, "wb") as f:
        pickle.dump(run, f)


if __name__ == "__main__":
    name = sys.argv[1]
    seed = int(sys.argv[2])
    slice_sec = float(sys.argv[3])
    total_sec = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
    run_slice(name, seed, slice_sec, total_sec)
