"""
Scatter Search for the Selective TSP with Pickups and Deliveries (STSPPD)
MIS41480 - Problem Solving with Heuristics, Group Project

Algorithm (per group design, adapted from Maquera et al. 2010):
  1. Diversification: GRASP construction (ratio-based greedy function + RCL)
  2. Improvement: local search (insertion -> relocation -> swap -> 2-opt -> removal,
     first-improvement, sweep restarts after any accepted move)
  3. Reference set: b1 best + b2 most diverse (distance = #customers - #common)
  4. Subset generation: all pairs with at least one new solution (Laguna & Marti type 1)
  5. Combination: common customers form partial route, rest inserted greedily

Solution encoding: ordered list of visited customers (depot excluded).
Loading (pickup/drop-off quantities) is decided by a greedy loading pass
(two commodity priority orders, best kept); the incumbent best is polished
with an exact dynamic program over load states.

Usage:
  python stsppd_ss.py                      -> prompts for instance name
  python stsppd_ss.py <instance> [time_limit_sec] [seed]
"""

import json
import math
import os
import random
import sys
import time

# ---------------------------- parameters ----------------------------------
TIME_LIMIT = 300.0     # seconds (assignment: 5 minutes)
P_SIZE     = 30        # GRASP population size
B1         = 5         # best solutions in reference set
B2         = 5         # diverse solutions in reference set
ALPHA      = 0.4       # GRASP greediness (0 = pure greedy, 1 = pure random)
L_HOURS    = 8.0       # route duration limit
EPS        = 1e-9


# ---------------------------- instance ------------------------------------
class Instance:
    def __init__(self, path):
        self.name = os.path.basename(path)
        coords, demands = [], []
        n = Q = m = None
        section = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                up = line.upper()
                if up.startswith("DIMENSION"):
                    n = int(line.split(":")[1])
                elif up.startswith("CAPACITY"):
                    Q = int(line.split(":")[1])
                elif up.startswith("DEMAND_DIMENSION"):
                    m = int(line.split(":")[1])
                elif up.startswith("NODE_COORD_SECTION"):
                    section = "coord"
                elif up.startswith("DEMAND_SECTION"):
                    section = "demand"
                elif up.startswith("EOF"):
                    break
                elif section == "coord":
                    p = line.split()
                    coords.append((float(p[1]) / 500.0, float(p[2]) / 500.0))
                elif section == "demand":
                    p = line.split()
                    demands.append(tuple(int(v) for v in p[1:]))
        self.n = n                      # nodes incl. depot (node 0)
        self.Q = Q
        self.m = m                      # number of commodities
        self.coords = coords
        self.q = demands                # q[i][c] >0 supply, <0 demand
        self.L = L_HOURS
        self.t = [[math.dist(coords[i], coords[j]) for j in range(n)]
                  for i in range(n)]
        self.customers = list(range(1, n))
        self.total_supply = [sum(max(0, self.q[i][c]) for i in self.customers)
                             for c in range(m)]
        self.total_demand = [sum(max(0, -self.q[i][c]) for i in self.customers)
                             for c in range(m)]


# ---------------------------- evaluation ----------------------------------
def route_time(inst, route):
    if not route:
        return 0.0
    t = inst.t
    tot = t[0][route[0]] + t[route[-1]][0]
    for a, b in zip(route, route[1:]):
        tot += t[a][b]
    return tot


def greedy_load(inst, route, order):
    """One loading pass; pickups capped by residual capacity and by unmet
    downstream demand, commodities considered in `order` when capacity binds."""
    m, Q, q = inst.m, inst.Q, inst.q
    k = len(route)
    # suffix downstream demand per commodity
    suf = [[0] * (k + 1) for _ in range(m)]
    for pos in range(k - 1, -1, -1):
        i = route[pos]
        for c in range(m):
            suf[c][pos] = suf[c][pos + 1] + max(0, -q[i][c])
    onboard = [0] * m
    delivered = 0
    for pos, i in enumerate(route):
        for c in range(m):                      # drop-off first
            if q[i][c] < 0 and onboard[c] > 0:
                d = min(onboard[c], -q[i][c])
                onboard[c] -= d
                delivered += d
        resid = Q - sum(onboard)
        for c in order:                         # then pick-up
            if q[i][c] > 0 and resid > 0:
                p = min(q[i][c], suf[c][pos + 1] - onboard[c], resid)
                if p > 0:
                    onboard[c] += p
                    resid -= p
    return delivered


def evaluate(inst, route):
    """Objective = best of the two commodity-priority loading passes."""
    if not route:
        return 0
    best = 0
    for order in ((0, 1), (1, 0)) if inst.m == 2 else [tuple(range(inst.m))]:
        best = max(best, greedy_load(inst, route, order))
    return best


def exact_load(inst, route):
    """Exact loading via DP over on-board load states (used to polish bests).
    Vehicle must return empty, so the answer is the value of the empty state."""
    m, Q, q = inst.m, inst.Q, inst.q
    if m != 2:
        return evaluate(inst, route)
    k = len(route)
    suf = [[0] * (k + 1) for _ in range(m)]
    for pos in range(k - 1, -1, -1):
        i = route[pos]
        for c in range(m):
            suf[c][pos] = suf[c][pos + 1] + max(0, -q[i][c])
    states = {(0, 0): 0}
    for pos, i in enumerate(route):
        new = {}
        s1, s2 = max(0, q[i][0]), max(0, q[i][1])
        d1c, d2c = max(0, -q[i][0]), max(0, -q[i][1])
        for (l1, l2), val in states.items():
            d1 = min(l1, d1c)                   # deliver-max is optimal
            d2 = min(l2, d2c)
            l1b, l2b = l1 - d1, l2 - d2
            v = val + d1 + d2
            resid = Q - l1b - l2b
            p1max = min(s1, resid, suf[0][pos + 1] - l1b)
            for p1 in range(0, max(0, p1max) + 1):
                p2max = min(s2, resid - p1, suf[1][pos + 1] - l2b)
                for p2 in range(0, max(0, p2max) + 1):
                    key = (l1b + p1, l2b + p2)
                    if new.get(key, -1) < v:
                        new[key] = v
        states = new
    return states.get((0, 0), 0)


# ---------------------------- GRASP construction --------------------------
def grasp_construct(inst, rng, alpha):
    """Append customers guided by ratio = tradeable quantity / added time."""
    route = []
    visited = set()
    last, cur_time = 0, 0.0
    t, q, Q, L = inst.t, inst.q, inst.Q, inst.L
    benefit = {j: min(sum(abs(v) for v in q[j]), Q) for j in inst.customers}
    while True:
        cand = []
        for j in inst.customers:
            if j in visited:
                continue
            add = t[last][j] + t[j][0] - t[last][0]     # net time increase
            if cur_time + t[last][j] + t[j][0] > L:
                continue
            cand.append((j, benefit[j] / (add + EPS)))
        if not cand:
            break
        rmax = max(r for _, r in cand)
        rmin = min(r for _, r in cand)
        thr = rmax - alpha * (rmax - rmin)
        rcl = [j for j, r in cand if r >= thr - EPS]
        j = rng.choice(rcl)
        route.append(j)
        visited.add(j)
        cur_time += t[last][j]
        last = j
    return route


# ---------------------------- local search --------------------------------
def better(obj_a, time_a, obj_b, time_b):
    """Lexicographic: higher objective, then shorter route time."""
    return obj_a > obj_b or (obj_a == obj_b and time_a < time_b - EPS)


def local_search(inst, route, deadline,
                 use_insertion=True, use_reloc=True, use_swap=True,
                 use_2opt=True, use_removal=True):
    route = list(route)
    obj = evaluate(inst, route)
    rt = route_time(inst, route)
    L = inst.L
    improved = True
    while improved and time.time() < deadline:
        improved = False

        if use_insertion:                       # add an unvisited customer
            inroute = set(route)
            for j in inst.customers:
                if j in inroute:
                    continue
                for pos in range(len(route) + 1):
                    cand = route[:pos] + [j] + route[pos:]
                    ct = route_time(inst, cand)
                    if ct > L:
                        continue
                    co = evaluate(inst, cand)
                    if better(co, ct, obj, rt):
                        route, obj, rt = cand, co, ct
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

        if use_reloc:                           # move one customer
            for i in range(len(route)):
                for pos in range(len(route)):
                    if pos == i:
                        continue
                    cand = route[:i] + route[i + 1:]
                    cand = cand[:pos] + [route[i]] + cand[pos:]
                    ct = route_time(inst, cand)
                    if ct > L:
                        continue
                    co = evaluate(inst, cand)
                    if better(co, ct, obj, rt):
                        route, obj, rt = cand, co, ct
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

        if use_swap:                            # exchange two customers
            for i in range(len(route) - 1):
                for j in range(i + 1, len(route)):
                    cand = list(route)
                    cand[i], cand[j] = cand[j], cand[i]
                    ct = route_time(inst, cand)
                    if ct > L:
                        continue
                    co = evaluate(inst, cand)
                    if better(co, ct, obj, rt):
                        route, obj, rt = cand, co, ct
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

        if use_2opt:                            # reverse a segment
            for i in range(len(route) - 1):
                for j in range(i + 1, len(route)):
                    cand = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                    ct = route_time(inst, cand)
                    if ct > L:
                        continue
                    co = evaluate(inst, cand)
                    if better(co, ct, obj, rt):
                        route, obj, rt = cand, co, ct
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

        if use_removal:                         # drop a useless customer
            for i in range(len(route)):
                cand = route[:i] + route[i + 1:]
                co = evaluate(inst, cand)
                ct = route_time(inst, cand)
                if better(co, ct, obj, rt):
                    route, obj, rt = cand, co, ct
                    improved = True
                    break
    return route, obj, rt


# ---------------------------- reference set -------------------------------
def distance(inst, ra, rb):
    """Diversity: total customers minus number of common customers."""
    return len(inst.customers) - len(set(ra) & set(rb))


def build_ref_set(inst, pool):
    """pool: list of dicts {route, obj, time, new}. Returns ref set list."""
    seen, uniq = set(), []
    for s in pool:
        key = tuple(s["route"])
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    uniq.sort(key=lambda s: (-s["obj"], s["time"]))
    ref = uniq[:B1]
    rest = uniq[B1:]
    while rest and len(ref) < B1 + B2:          # max-min diversity
        best_s, best_d = None, -1
        for s in rest:
            d = min(distance(inst, s["route"], r["route"]) for r in ref)
            if d > best_d:
                best_d, best_s = d, s
        ref.append(best_s)
        rest.remove(best_s)
    return ref


def subset_generation(ref):
    """All pairs containing at least one new solution (type 1)."""
    pairs = []
    for i in range(len(ref)):
        for j in range(i + 1, len(ref)):
            if ref[i]["new"] or ref[j]["new"]:
                pairs.append((ref[i], ref[j]))
    return pairs


def combine(inst, sa, sb, rng):
    """Common customers keep the order of the better parent, remaining
    customers of the union are inserted greedily (best ratio position)."""
    a, b = (sa, sb) if sa["obj"] >= sb["obj"] else (sb, sa)
    common = set(a["route"]) & set(b["route"])
    route = [c for c in a["route"] if c in common]
    remaining = [c for c in a["route"] + b["route"]
                 if c not in common]
    remaining = list(dict.fromkeys(remaining))  # dedupe, keep order
    rng.shuffle(remaining)
    t, L = inst.t, inst.L
    for j in remaining:
        best_pos, best_add = None, None
        for pos in range(len(route) + 1):
            prev = route[pos - 1] if pos > 0 else 0
            nxt = route[pos] if pos < len(route) else 0
            add = t[prev][j] + t[j][nxt] - t[prev][nxt]
            cand = route[:pos] + [j] + route[pos:]
            if route_time(inst, cand) > L:
                continue
            if best_add is None or add < best_add:
                best_add, best_pos = add, pos
        if best_pos is not None:
            route.insert(best_pos, j)
    return route


# ---------------------------- main algorithm ------------------------------
def scatter_search(inst, time_limit=TIME_LIMIT, seed=0, log=print,
                   components=None):
    rng = random.Random(seed)
    start = time.time()
    deadline = start + time_limit
    comp = components or {}
    history = []
    best = {"route": [], "obj": 0, "time": 0.0}

    def report(sol):
        nonlocal best
        polished = exact_load(inst, sol["route"])
        obj = max(polished, sol["obj"])
        if obj > best["obj"]:
            best = {"route": list(sol["route"]), "obj": obj,
                    "time": sol["time"]}
            el = time.time() - start
            history.append((el, obj))
            seq = " -> ".join(str(v + 1) for v in [0] + best["route"] + [0])
            log(f"[{el:7.2f}s] objective = {obj:4d} | "
                f"route time = {sol['time']:.3f} h | sequence: {seq}")

    def make_population(size):
        pop = []
        for _ in range(size):
            if time.time() >= deadline:
                break
            r = grasp_construct(inst, rng, ALPHA)
            r, o, rt = local_search(inst, r, deadline, **comp)
            s = {"route": r, "obj": o, "time": rt, "new": True}
            pop.append(s)
            report(s)
        return pop

    population = make_population(P_SIZE)
    if not population:
        return best, history
    ref = build_ref_set(inst, population)

    while time.time() < deadline:
        pairs = subset_generation(ref)
        for s in ref:
            s["new"] = False
        candidates = []
        for sa, sb in pairs:
            if time.time() >= deadline:
                break
            r = combine(inst, sa, sb, rng)
            r, o, rt = local_search(inst, r, deadline, **comp)
            s = {"route": r, "obj": o, "time": rt, "new": True}
            candidates.append(s)
            report(s)
        old_keys = {tuple(s["route"]) for s in ref}
        ref = build_ref_set(inst, ref + candidates)
        for s in ref:
            if tuple(s["route"]) in old_keys:
                s["new"] = False
        if not any(s["new"] for s in ref):      # stagnation -> restart
            population = make_population(P_SIZE)
            if population:
                keep = sorted(ref, key=lambda s: -s["obj"])[:B1]
                for s in keep:
                    s["new"] = True
                ref = build_ref_set(inst, keep + population)
    return best, history


# ---------------------------- feasibility check ---------------------------
def check_feasible(inst, route, obj):
    assert len(route) == len(set(route)), "customer visited twice"
    assert all(1 <= v < inst.n for v in route), "invalid customer id"
    assert route_time(inst, route) <= inst.L + 1e-6, "route time exceeds L"
    assert obj <= sum(min(inst.total_supply[c], inst.total_demand[c])
                      for c in range(inst.m)), "objective above trade bound"
    return True


# ---------------------------- entry point ---------------------------------
def find_instance(name):
    if os.path.isfile(name):
        return name
    for d in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        for cand in (os.path.join(d, name), os.path.join(d, name + ".tsp"),
                     os.path.join(d, "instances", name),
                     os.path.join(d, "instances", name + ".tsp")):
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(name)


def main():
    if len(sys.argv) > 1:
        name = sys.argv[1]
    else:
        name = input("Enter the name of the instance to be solved: ").strip()
    time_limit = float(sys.argv[2]) if len(sys.argv) > 2 else TIME_LIMIT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    path = find_instance(name)
    inst = Instance(path)
    print(f"Instance {inst.name}: {inst.n - 1} customers, Q={inst.Q}, "
          f"m={inst.m}, L={inst.L} h")
    print(f"Running scatter search for {time_limit:.0f} s (seed {seed})...")

    best, history = scatter_search(inst, time_limit, seed)
    check_feasible(inst, best["route"], best["obj"])

    seq = " -> ".join(str(v + 1) for v in [0] + best["route"] + [0])
    print("\n=== FINAL BEST SOLUTION ===")
    print(f"objective (total satisfied demand) = {best['obj']}")
    print(f"route time = {best['time']:.3f} h (limit {inst.L})")
    print(f"customers visited = {len(best['route'])} of {inst.n - 1}")
    print(f"sequence: {seq}")

    out = {"instance": inst.name, "seed": seed, "time_limit": time_limit,
           "objective": best["obj"], "route": [v + 1 for v in best["route"]],
           "route_time": best["time"], "history": history}
    hist_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f"result_{inst.name.replace('.tsp','')}_s{seed}.json")
    with open(hist_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"run log saved to {os.path.basename(hist_path)}")


if __name__ == "__main__":
    main()
