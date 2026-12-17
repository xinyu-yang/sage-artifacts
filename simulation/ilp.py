"""ILP rescheduling core (3-design.tex, "Rescheduling as an Integer Program").

Jointly re-places the overlap-connected component J within its closed node pool
P to minimize the aggregate uplink-set overlap min sum_{l,d} o_d, where o_d
counts the multi-domain jobs sharing domain d beyond the first.

Levels follow the uplink-set model: 1 = rack, 2 = pod, 3 = superpod. A level
with a single domain cannot be crossed and is skipped.
"""

import time
from itertools import combinations

import pulp


class IlpSkeleton:
    """Static topology view, built once: active levels and each domain's node set."""

    def __init__(self, topo):
        self.topo = topo
        # [(level, [domains])] for levels with >1 domain (a single domain cannot be crossed)
        self.levels = []
        for level, domains in enumerate((topo.racks, topo.pods, topo.superpods), start=1):
            if len(domains) > 1:
                self.levels.append((level, list(domains)))
        # domain -> set of its nodes; domain -> level
        self.domainNodes = {}
        self.domainLevel = {}
        for level, domains in self.levels:
            for d in domains:
                self.domainNodes[d] = set(d.nodes)
                self.domainLevel[d] = level
        self.gpusPerNode = topo.maxGpusPerNode

    def node_demand(self, job):
        """Whole-node demand of a job on this topology (the trace's numNodes column is
        not reliable for it)."""
        return max(1, -(-job.numGpus // self.gpusPerNode))


def candidate_nodes(skel, J, nodePool=None):
    """Usable whole nodes from an explicit repair pool P.

    ``nodePool=None`` retains the global candidate set needed by the unrelated
    MonkeyTree baseline. A local repair always supplies P, whose nodes are
    exclusively reserved by J; the ownership filter defensively rejects malformed
    or legacy shared placements.
    """
    jIds = {j.jobId for j in J}
    N = []
    source = skel.topo.nodes if nodePool is None else nodePool
    for node in sorted(source, key=lambda n: n.name):
        owners = node.jobs
        if not owners or owners <= jIds:
            N.append(node)
    return N


def _greedy_clean_plan(skel, J, N):
    """Sufficient check for a clean plan, no solver. Model facts: a single-rack job never
    uses uplinks (can pack anywhere with room); a crossing job is clean iff every rack it
    touches hosts no other crosser (quiet racks, disjoint among crossers). Greedy: pack
    single-rack-able jobs best-fit, then give each remaining job exclusive racks,
    largest first.
    Returns a plan or None; None does NOT mean infeasible."""
    nSet = set(N)
    racks = skel.levels[0][1]
    free = {rk: sorted(skel.domainNodes[rk] & nSet, key=lambda n: n.name) for rk in racks}
    plan = {}
    crossers = []
    demand = {j: skel.node_demand(j) for j in J}
    # jobId is the final tie-break so equal-demand jobs keep a reproducible order
    for j in sorted(J, key=lambda j: (-demand[j], j.jobId)):
        fits = [rk for rk in racks if len(free[rk]) >= demand[j]]
        if fits:
            best = min(fits, key=lambda rk: len(free[rk]))
            plan[j] = [free[best].pop() for _ in range(demand[j])]
        else:
            crossers.append(j)
    unclaimed = sorted((rk for rk in racks if free[rk]),
                       key=lambda rk: len(free[rk]), reverse=True)
    for j in crossers:                      # exclusive racks, disjoint among crossers
        got, need = [], demand[j]
        while need > 0 and unclaimed:
            rk = unclaimed.pop(0)
            take = min(need, len(free[rk]))
            got += [free[rk].pop() for _ in range(take)]
            need -= take
        if need > 0:
            return None
        plan[j] = got
    # the greedy ignores higher-level interaction: a crosser spanning multiple pods
    # (superpods) must be the only such crosser on each of them -- verify, else bail
    if crossers and len(skel.levels) > 1:
        for level, domains in skel.levels[1:]:
            claimed = {}
            for j in crossers:
                jds = {d for d in domains if any(n in skel.domainNodes[d] for n in plan[j])}
                if len(jds) <= 1:
                    continue                    # does not cross this level
                for d in jds:
                    if claimed.get(d, j) is not j:
                        return None
                    claimed[d] = j
    return plan


def _clean_impossible(skel, J, N):
    """Necessary check: a job with no single-rack fit can only cross cleanly over racks
    crossers cannot share a rack, so all must-cross jobs compete for the same
    capacity. Sound, not complete."""
    nSet = set(N)
    racks = skel.levels[0][1]
    cap = {rk: len(skel.domainNodes[rk] & nSet) for rk in racks}
    maxCap = max(cap.values(), default=0)
    mustCross = sorted((skel.node_demand(j) for j in J if skel.node_demand(j) > maxCap),
                       reverse=True)
    if sum(mustCross) > sum(cap.values()):
        return True
    # each crosser needs >= 2 racks; a rack serves one crosser only
    availableRacks = sum(1 for rk in racks if cap[rk] > 0)
    if len(mustCross) * 2 > availableRacks and mustCross:
        return True
    return False


def solve_reschedule(skel, J, nodePool, timeLimit=10, cleanOnly=False):
    """Solve the rescheduling ILP for jobs J using only the closed pool P.

    Aggregated formulation: whole nodes within a rack are interchangeable for the
    uplink-set objective, so the paper's per-node x_{i,n} collapses into per-rack
    integer counts y_{i,rack} (identical optimum, far smaller model); the node
    assignment is reconstructed greedily from y afterward.

    cleanOnly: ask only whether a plan with zero overlap exists -- a feasibility
    test, much faster than proving a positive optimum. status "Optimal" then
    means "clean plan found"; "Infeasible" means no clean plan in scope.

    Returns a dict:
      status      -- pulp status string ("Optimal", "Infeasible", ...)
      objective   -- sum_d o_d at the optimum
      plan        -- {job: [nodes]} for jobs in J (empty unless Optimal)
      solveTime   -- wall seconds spent in model build + solve
    """
    t0 = time.perf_counter()
    N = candidate_nodes(skel, J, nodePool)
    r = {j: skel.node_demand(j) for j in J}
    racks0 = skel.levels[0][1]
    nSet0 = set(N)
    scale = {
        "numJobs": len(J),
        "numNodes": len(N),
        "sumDemand": sum(r.values()),
        "maxDemand": max(r.values()),
        "racksWithCap": sum(1 for rk in racks0 if skel.domainNodes[rk] & nSet0),
        # Retained in the log schema for compatibility; closure makes all P racks quiet
        # with respect to jobs outside J and eliminates the background term.
        "quietRacks": sum(1 for rk in racks0 if skel.domainNodes[rk] & nSet0),
        "background": 0,
    }

    if cleanOnly:
        # Cheap sufficient/necessary checks before invoking the solver.
        plan = _greedy_clean_plan(skel, J, N)
        if plan is not None:
            return {"status": "Optimal", "objective": 0, "background": 0,
                    "plan": plan, "solveTime": time.perf_counter() - t0, "method": "greedy",
                    "scale": scale}
        if _clean_impossible(skel, J, N):
            return {"status": "Infeasible", "objective": None, "background": 0,
                    "plan": {}, "solveTime": time.perf_counter() - t0, "method": "necessary",
                    "scale": scale}
    # free whole-node capacity per rack (racks = leaf domain level)
    nSet = set(N)
    rackLevel = skel.levels[0][1]
    cap = {rk: len(skel.domainNodes[rk] & nSet) for rk in rackLevel}
    racks = [rk for rk in rackLevel if cap[rk] > 0]
    # nodes of each higher-level domain expressed as its member racks
    memberRacks = {}
    for level, domains in skel.levels[1:]:
        for d in domains:
            memberRacks[d] = [rk for rk in racks if skel.domainNodes[rk] <= skel.domainNodes[d]]

    prob = pulp.LpProblem("reschedule", pulp.LpMinimize)
    jid = {j: k for k, j in enumerate(J)}

    # y_{i,rack}: how many nodes of job i land in this rack (the only real decision)
    y = {(i, rk): pulp.LpVariable(f"y_{jid[i]}_{rk.name}", lowBound=0, upBound=min(r[i], cap[rk]),
                                  cat="Integer")
         for i in J for rk in racks}
    # occupancy per domain (rack: its own y; higher levels: sum over member racks)
    occ = {(i, rk): y[i, rk] for i in J for rk in racks}
    for d, mrs in memberRacks.items():
        for i in J:
            occ[i, d] = pulp.lpSum(y[i, rk] for rk in mrs)
    placeable = [(level, [d for d in domains if (level == skel.levels[0][0] and d in cap and cap[d] > 0)
                          or (d in memberRacks and memberRacks[d])])
                 for level, domains in skel.levels]
    z = {(i, d): pulp.LpVariable(f"z_{jid[i]}_{d.name}", cat="Binary")
         for i in J for _, ds in placeable for d in ds}
    m = {(i, level): pulp.LpVariable(f"m_{jid[i]}_l{level}", cat="Binary")
         for i in J for level, _ in skel.levels}
    w = {(i, d): pulp.LpVariable(f"w_{jid[i]}_{d.name}", cat="Binary") for (i, d) in z}
    o = {d: pulp.LpVariable(f"o_{d.name}", lowBound=0)
         for _, domains in skel.levels for d in domains}

    if cleanOnly:
        prob += 0                                                     # feasibility only
        prob += pulp.lpSum(o.values()) <= 0                           # no overlap allowed
    else:
        prob += pulp.lpSum(o.values())                                # eq:ilp-obj
    for i in J:
        prob += pulp.lpSum(y[i, rk] for rk in racks) == r[i]          # eq:ilp-demand
    for rk in racks:
        prob += pulp.lpSum(y[i, rk] for i in J) <= cap[rk]            # eq:ilp-cap
    for (i, d) in z:
        prob += occ[i, d] <= r[i] * z[i, d]                           # eq:ilp-occ (aggregated)
    for level, ds in placeable:
        for i in J:
            for d, d2 in combinations(ds, 2):
                prob += m[i, level] >= z[i, d] + z[i, d2] - 1         # eq:ilp-multi
    for (i, d) in w:
        prob += w[i, d] >= z[i, d] + m[i, skel.domainLevel[d]] - 1    # eq:ilp-and
    for d, oVar in o.items():
        crossers = pulp.lpSum(w[i, d2] for (i, d2) in w if d2 is d)
        prob += oVar >= crossers - 1                                  # eq:ilp-excess

    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=timeLimit))
    status = pulp.LpStatus[prob.status]
    plan = {}
    if status == "Optimal":
        # reconstruct nodes from rack counts (nodes within a rack are interchangeable)
        freeByRack = {rk: sorted(skel.domainNodes[rk] & nSet, key=lambda n: n.name) for rk in racks}
        for i in J:
            plan[i] = []
            for rk in racks:
                k = int(round(pulp.value(y[i, rk]) or 0))
                for _ in range(k):
                    plan[i].append(freeByRack[rk].pop())
            assert len(plan[i]) == r[i]
    if status == "Optimal":
        objective = 0 if cleanOnly else pulp.value(prob.objective)
    else:
        objective = None
    return {
        "status": status,
        "objective": objective,
        "background": 0,
        "plan": plan,
        "solveTime": time.perf_counter() - t0,
        "method": "cbc",
        "scale": scale,
    }


############################################################
# MonkeyTree defragmentation (baseline; monkeytree.pdf Appendix A)
############################################################

def solve_defrag(skel, fragJobs, lam, timeLimit=5, lamPod=None):
    """MonkeyTree's min-migration ILP (Appendix A eqs. 1-9), with optional pod-tier bound.

    fragJobs: the currently-fragmented (multi-rack / multi-pod) jobs -- the only movable set.
    lam: rack fragmentation threshold (= uplinks per ToR).
    lamPod: optional pod-tier threshold (= uplinks per pod). When the topo has >1 pod and
    lamPod is set, the same touch/contain frag inequality is enforced at the pod level
    (simple MonkeyTree3: dual-level defrag without the paper's two-pass Perfect routing).

    Variables per (job s, rack t): w = movable node count (the placement), d >= |w - w0|
    (the move objective), x = s touches t, y = s fully contained in t. Fragmentation
    of rack t is sum_s rho_s*x - sum_s rho_s*y <= lam, with rho_s = the job's ring
    count (frozen num_flows). Pod-level x/y are derived from the rack touch vars.

    A node shared between a fragmented job and a pinned (non-fragmented) co-tenant is
    treated as PINNED IN PLACE for that job: the job stays movable, keeps that node
    where it is (x forced to 1 on its rack), and only its exclusively-held part is
    re-placed; the shared node is never a destination for anyone. (The paper's model
    has whole-host jobs, so this case does not exist there.)

    "Couldn't get a plan" (structural guard, infeasible, timeout) all mean the same
    thing the real controller does: no migration. Returns the same dict shape as
    solve_reschedule; objective = number of worker(node) moves.
    """
    t0 = time.perf_counter()
    racks = skel.levels[0][1]
    # Pods only when the skeleton exposes a multi-domain pod tier (level 2).
    pods = next((ds for lvl, ds in skel.levels if lvl == 2), [])
    controlPods = bool(pods) and lamPod is not None
    N = candidate_nodes(skel, fragJobs)          # free nodes + fragJobs' exclusively-held nodes
    nSet = set(N)
    avail = {t: len(skel.domainNodes[t] & nSet) for t in racks}
    memberRacks = {p: [t for t in racks if skel.domainNodes[t] <= skel.domainNodes[p]]
                   for p in pods} if controlPods else {}
    availPod = {p: sum(avail[t] for t in memberRacks[p]) for p in pods} if controlPods else {}

    movable = list(fragJobs)
    # per job: nodes shared with a pinned co-tenant, pinned in place by rack
    pin = {s: {} for s in movable}
    for s in movable:
        for n in s.nodes.keys():
            if n not in nSet:
                pin[s][n.parent] = pin[s].get(n.parent, 0) + 1
    rho = {s: getattr(s.workload, "num_flows", 1) for s in movable}
    R = {s: skel.node_demand(s) - sum(pin[s].values()) for s in movable}   # movable demand
    scale = {
        "numJobs": len(movable),
        "numNodes": len(N),
        "sumDemand": sum(R.values()),
        "maxDemand": max(R.values(), default=0),
        "racksWithCap": sum(1 for t in racks if avail[t] > 0),
        "quietRacks": sum(1 for t in racks if t.flowCrossingCount == 0 and avail[t] > 0),
        "background": sum(len(p) for p in pin.values() if len(p) > 1),  # jobs pinned across racks
    }

    def _result(status, objective, plan, method):
        return {"status": status, "objective": objective, "background": scale["background"],
                "plan": plan, "solveTime": time.perf_counter() - t0, "method": method,
                "scale": scale}

    if not movable:
        return _result("Infeasible", None, {}, "structural")

    # structural guard: a job with rho > lam complies only via containment, which its
    # pinned nodes may restrict to a single specific rack (or rule out entirely)
    maxAvail = max(avail.values(), default=0)
    def _containable_rack(s):
        pinnedRacks = list(pin[s].keys())
        if len(pinnedRacks) >= 2:
            return False                        # spans via pins, can never be contained
        if len(pinnedRacks) == 1:
            return avail[pinnedRacks[0]] >= R[s]
        return maxAvail >= R[s]

    def _containable_pod(s):
        pinnedPods = {t.parent for t in pin[s]}
        if len(pinnedPods) >= 2:
            return False
        if len(pinnedPods) == 1:
            return availPod[next(iter(pinnedPods))] >= R[s]
        return max(availPod.values(), default=0) >= R[s]

    if any(rho[s] > lam and not _containable_rack(s) for s in movable):
        return _result("Infeasible", None, {}, "structural")
    if controlPods and any(rho[s] > lamPod and not _containable_pod(s) for s in movable):
        return _result("Infeasible", None, {}, "structural")

    w0 = {(s, t): sum(1 for n in s.nodes.keys() if n in skel.domainNodes[t] and n in nSet)
          for s in movable for t in racks}
    prob = pulp.LpProblem("defrag", pulp.LpMinimize)
    sid = {s: k for k, s in enumerate(movable)}
    w = {(s, t): pulp.LpVariable(f"w_{sid[s]}_{t.name}", lowBound=0,
                                 upBound=min(R[s], avail[t]), cat="Integer")
         for s in movable for t in racks}
    d = {(s, t): pulp.LpVariable(f"d_{sid[s]}_{t.name}", lowBound=0)
         for s in movable for t in racks}
    x = {(s, t): pulp.LpVariable(f"x_{sid[s]}_{t.name}", cat="Binary")
         for s in movable for t in racks}
    y = {(s, t): pulp.LpVariable(f"y_{sid[s]}_{t.name}", cat="Binary")
         for s in movable for t in racks}

    prob += pulp.lpSum(d.values())                                      # eq. 1
    for s in movable:
        prob += pulp.lpSum(w[s, t] for t in racks) == R[s]              # eq. 2
        for t in pin[s]:
            prob += x[s, t] == 1                # pinned shared node keeps the job on this rack
    for t in racks:
        prob += pulp.lpSum(w[s, t] for s in movable) <= avail[t]        # eq. 3
    for s in movable:
        for t in racks:
            prob += w[s, t] <= min(R[s], avail[t]) * x[s, t]            # eq. 4
            prob += d[s, t] >= w[s, t] - w0[s, t]                       # eq. 6
            prob += d[s, t] >= w0[s, t] - w[s, t]                       # eq. 7
            prob += y[s, t] <= x[s, t]                                  # eq. 8
            prob += pulp.lpSum(x[s, t2] for t2 in racks if t2 is not t) \
                    <= (len(racks) - 1) * (1 - y[s, t])                 # eq. 9
    for t in racks:
        prob += (pulp.lpSum(rho[s] * x[s, t] for s in movable)
                 - pulp.lpSum(rho[s] * y[s, t] for s in movable)
                 <= lam)                                                # eq. 5

    # Dual-level (simple MonkeyTree3): same frag inequality at the pod tier, with
    # touch/contain binaries linked to the rack-level x vars.
    if controlPods:
        xp = {(s, p): pulp.LpVariable(f"xp_{sid[s]}_{p.name}", cat="Binary")
              for s in movable for p in pods}
        yp = {(s, p): pulp.LpVariable(f"yp_{sid[s]}_{p.name}", cat="Binary")
              for s in movable for p in pods}
        for s in movable:
            for p in pods:
                mrs = memberRacks[p]
                outside = [t for t in racks if t not in mrs]
                for t in mrs:
                    prob += xp[s, p] >= x[s, t]
                if mrs:
                    prob += xp[s, p] <= pulp.lpSum(x[s, t] for t in mrs)
                else:
                    prob += xp[s, p] == 0
                prob += yp[s, p] <= xp[s, p]
                if outside:
                    prob += pulp.lpSum(x[s, t] for t in outside) \
                            <= len(outside) * (1 - yp[s, p])
                else:
                    # single-pod topo shouldn't reach here (controlPods requires >1 pod)
                    prob += yp[s, p] == xp[s, p]
        for p in pods:
            prob += (pulp.lpSum(rho[s] * xp[s, p] for s in movable)
                     - pulp.lpSum(rho[s] * yp[s, p] for s in movable)
                     <= lamPod)

    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=timeLimit))
    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        return _result(status, None, {}, "cbc")

    # node-level plan, two passes: (1) each job keeps its pinned shared nodes in place and
    # up to w(s,t) of its exclusively-held nodes per rack, releasing the rest into the rack
    # pool; (2) remaining movable demand draws from the pools.
    held = {n for s in movable for n in s.nodes.keys()}
    freeByRack = {t: sorted((skel.domainNodes[t] & nSet) - held, key=lambda n: n.name)
                  for t in racks}
    keep = {}
    for s in movable:
        keep[s] = {}
        for t in racks:
            k = int(round(pulp.value(w[s, t]) or 0))
            own = [n for n in s.nodes.keys() if n in skel.domainNodes[t] and n in nSet]
            keep[s][t] = own[:k]
            freeByRack[t] += own[k:]          # vacated nodes return to the pool
    plan = {}
    for s in movable:
        plan[s] = [n for n in s.nodes.keys() if n not in nSet]   # pinned nodes stay
        for t in racks:
            k = int(round(pulp.value(w[s, t]) or 0))
            plan[s] += keep[s][t]
            for _ in range(k - len(keep[s][t])):
                plan[s].append(freeByRack[t].pop())
        assert len(plan[s]) == R[s] + sum(pin[s].values())
    moves = int(round(pulp.value(prob.objective) / 2))
    return _result("Optimal", moves, plan, "cbc")
