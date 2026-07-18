# =========================================================================
# LEARNING SCRIPT - Steps 1 & 2 of the STSPPD project
# Run it:  python learn_step1_2.py
# It parses the smallest instance, computes travel times, and traces the
# van rules on a real route so you can follow every number.
# =========================================================================
import math

# ------------------------- STEP 1: read the file -------------------------
# The file has header lines ("KEY: value"), then two data sections.
# We walk through it line by line and remember which section we are in.

coords = []      # coords[i] = (x, y) of node i, ALREADY divided by 500
q = []           # q[i] = (q1, q2); + means "has on shelf", - means "wants"
n = Q = None
section = None

with open("instances/m2n20Q10s000c2.tsp") as f:
    for line in f:
        line = line.strip()
        if line.startswith("DIMENSION"):
            n = int(line.split(":")[1])          # number of nodes (incl. depot)
        elif line.startswith("CAPACITY"):
            Q = int(line.split(":")[1])          # van size
        elif line.startswith("NODE_COORD_SECTION"):
            section = "coord"
        elif line.startswith("EOF") or not line:
            section = None
        elif line.startswith("DEMAND_SECTION"):
            section = "demand"
        elif section == "coord":
            p = line.split()                     # e.g. "3  -62.00 -261.00"
            coords.append((float(p[1]) / 500, float(p[2]) / 500))
        elif section == "demand":
            p = line.split()                     # e.g. "3  4 5"
            q.append((int(p[1]), int(p[2])))

L = 8.0                                          # route time limit (hours)

print(f"nodes = {n} (1 depot + {n-1} customers), Q = {Q}, L = {L}")
print(f"depot is node 1 in the file -> index 0 here: coords {coords[0]}, q {q[0]}")
print(f"node 3 in the file -> index 2: coords {coords[2]}, q {q[2]}"
      f"   (has 4 of P1 and 5 of P2 on the shelf)")
print(f"node 7 in the file -> index 6: q {q[6]}   (wants 3 of P1 and 4 of P2)")

# ---------------------- STEP 1b: travel time matrix ----------------------
# Travel time between two nodes = straight-line distance of the SCALED
# coordinates. Precompute all pairs once.

t = [[math.dist(coords[i], coords[j]) for j in range(n)] for i in range(n)]

# Hand check: node 20 (index 19) sits at (118, 112) -> scaled (0.236, 0.224).
# Distance from depot = sqrt(0.236^2 + 0.224^2) = 0.3254 hours.
print(f"\nhand check: t[depot][node20] = {t[0][19]:.4f}  (expect 0.3254)")

def route_time(route):
    """Route = list of customer indices, depot (0) excluded."""
    if not route:
        return 0.0
    total = t[0][route[0]] + t[route[-1]][0]      # depot out + return home
    for a, b in zip(route, route[1:]):            # consecutive legs
        total += t[a][b]
    return total

print(f"route_time([19]) = {route_time([19]):.4f}  (expect 2 x 0.3254 = 0.6508)")

# ------------------------- STEP 2: the van rules --------------------------
# Given a FIXED route, decide the quantities. Three rules at every stop:
#   1. drop off everything you can
#   2. pick up only what someone LATER on the route still wants
#   3. never exceed capacity Q (both products share the van)

def greedy_load_traced(route):
    k = len(route)

    # "suffix demand": how much of each product is still wanted AFTER pos.
    # Built by walking the route backwards once.
    suf = [[0] * (k + 1) for _ in range(2)]
    for pos in range(k - 1, -1, -1):
        i = route[pos]
        for c in range(2):
            suf[c][pos] = suf[c][pos + 1] + max(0, -q[i][c])

    onboard = [0, 0]
    score = 0
    print(f"\n{'stop':>6} {'shelf/wants':>12} {'drop':>10} {'pick':>10}"
          f" {'van after':>10}  why")
    for pos, i in enumerate(route):
        drops, picks, why = [0, 0], [0, 0], []
        for c in range(2):                        # RULE 1: drop first
            if q[i][c] < 0 and onboard[c] > 0:
                drops[c] = min(onboard[c], -q[i][c])
                onboard[c] -= drops[c]
                score += drops[c]
        room = Q - sum(onboard)
        for c in range(2):                        # RULES 2+3: pick up capped
            if q[i][c] > 0 and room > 0:
                wanted_ahead = suf[c][pos + 1] - onboard[c]
                picks[c] = max(0, min(q[i][c], wanted_ahead, room))
                if picks[c] < q[i][c]:            # explain the cap
                    lim = ("demand ahead" if wanted_ahead < min(q[i][c], room)
                           else "van capacity")
                    why.append(f"P{c+1} capped by {lim}")
                onboard[c] += picks[c]
                room -= picks[c]
        print(f"{i+1:>6} {str(q[i]):>12} {str(drops):>10} {str(picks):>10}"
              f" {sum(onboard):>7}/{Q}  {'; '.join(why)}")
    print(f"ends with load {onboard}  ->  SCORE = {score}")
    return score

# A real route through file-numbered customers 3 -> 6 -> 7 -> 10
# (indices 2, 5, 6, 9). Watch the van fill up and empty out:
route = [2, 5, 6, 9]
print(f"\nroute: depot -> 3 -> 6 -> 7 -> 10 -> depot"
      f"   (duration {route_time(route):.3f} h, limit {L})")
greedy_load_traced(route)

# Same customers, REVERSED. Watch the score collapse - order is everything:
print("\nsame customers reversed: depot -> 10 -> 7 -> 6 -> 3 -> depot")
greedy_load_traced(list(reversed(route)))
