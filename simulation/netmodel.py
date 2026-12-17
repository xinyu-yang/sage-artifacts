#!/usr/bin/env python3
"""
netmodel.py -- flow-level, INTER-job network contention model.

Turns a placement into a per-job speed. Intra-job flow scheduling is out of scope by design
(the uplink-set model is collective-agnostic; see Section 2.3 of the paper), so a
job's own sibling flows never slow it down -- performance is measured *relative to exclusive link
usage* (speed = 1 when no other job shares a job's uplinks).

Model (one recompute per placement change):
  - At EVERY level (rack, pod, superpod), a job occupying >1 domain there emits `num_flows`
    cross-domain flows of size `flow_size` on EACH domain it occupies at that level, onto that
    domain's `U = round(domain.total_gpus() / r**level)` uplinks. This is the uplink set of
    2-motivation, a union over levels: crossing pods costs pod uplinks on top of rack uplinks,
    and a job contained in one pod crosses racks only, exactly as eq:crossing states.
    `oversub` is the END-TO-END ratio, split as `r = oversub**(1/tiers)` over the uplink-bearing
    tiers of the fabric, so each tier is narrower than the one below and one nominal value means
    the same thing on fabrics of different depth (see `tier_ratio`, `uplink_tiers`).
  - Routing (spray/ecmp/perfect/crux/partition) decides which flows share an uplink.
  - On an uplink, a job's competing load = sum of OTHER jobs' flow sizes there (capped at link
    capacity). A job's competing = max over its uplinks. `crux` additionally tilts the charge by
    own-demand^2/mean-of-squares (intensity-based flow scheduling: heavy senders eat the collision).
  - `partition` shares no links at all: each rack's uplink bandwidth is split evenly among its k
    crossing jobs (demand-blind static slices), so the charge is the capacity lost to the ration,
    (k-1)/k * link_capacity, fed through the same calibrated curve (design 3's rejected
    alternative: rationing relabels the contention intra-job instead of removing it).
  - speed = workload.speed_at(competing) = curve(0)/curve(competing) in (0, 1].
"""
import zlib
from collections import defaultdict

LINK_CAPACITY = 100.0  # Gbps per uplink (testbed-matched; also caps the curve's input range)
# All are routing schemes at ANY oversubscription. `spray` = packet spraying (split each flow evenly
# over the rack's U uplinks). The full-bisection *upper bound* is any scheme at oversub=1 (enough
# uplinks that per-uplink competing load ~ 0) -- it falls out of the sweep, not a separate scheme.
SCHEMES = ("spray", "ecmp", "perfect", "crux", "monkeytree", "partition")


_DEPTH_BY_CLASS = {"Rack": 1, "Pod": 2, "Superpod": 3}


def _depth_of(domain):
    return _DEPTH_BY_CLASS[type(domain).__name__]


def _topology_of(domain):
    while getattr(domain, "parent", None) is not None:   # Topology.parent is None (topo.py)
        domain = domain.parent
    assert hasattr(domain, "racks"), f"walked past the Topology: got {type(domain).__name__}"
    return domain


def uplink_tiers(topo):
    """Levels that actually bear uplinks. A level bears uplinks only when the fabric holds more
    than one domain there, since otherwise no traffic ever leaves one: crux (32 racks, 4 pods,
    1 superpod) has 2, lucid and meta (single pod) have 1.

    This counts levels in the FABRIC, not levels a given job crosses, so the per-tier ratio is a
    property of the cluster. Adding a multi-superpod topology would make T=3 and silently change
    what every existing --oversub value means.
    """
    tiers = sum(1 for attr in ("racks", "pods", "superpods")
                if len(getattr(topo, attr, ()) or ()) > 1)
    assert tiers >= 1, f"fabric has no uplink-bearing tier: {topo}"
    return tiers


def tier_ratio(oversub, tiers):
    """Per-tier ratio r with r**tiers == oversub.

    `oversub` is the END-TO-END ratio: the bandwidth a GPU has to the far side of the fabric
    relative to its local bandwidth. Splitting it evenly over the tiers a cross-fabric path
    traverses keeps one nominal value meaning the same thing on fabrics of different depth, so
    a 2-tier fabric and a 1-tier fabric are comparable at the same setting.
    """
    return float(oversub) ** (1.0 / max(1, tiers))


def _num_uplinks(domain, r):
    """U_d = gpus(d) / r**d -- cumulative over the tiers at and below this level.

    A pod's uplinks are its racks' uplinks divided again, so each tier is strictly narrower
    than the one feeding it and crossing a pod costs more than crossing a rack.
    """
    return max(1, round(domain.total_gpus() / (r ** _depth_of(domain))))


def _ratio_for(domain, oversub):
    return tier_ratio(oversub, uplink_tiers(_topology_of(domain)))


def _crossed_domains(job):
    """[(domain, depth)] for every domain whose uplinks the job crosses.

    This is eq:crossing applied at each level: a job contributes a level's uplinks only when
    it occupies more than one domain there, so a job inside one pod crosses racks but not
    pods. depth is the number of hops from a node up to that domain (1 rack, 2 pod, ...).
    """
    out = []
    for attr, depth in (("racks", 1), ("pods", 2), ("superpods", 3)):
        domains = getattr(job, attr, None) or ()
        if len(domains) <= 1:
            continue
        out.extend((d, depth) for d in sorted(domains, key=lambda x: x.name))
    return out


def _stable_hash(*parts):
    """Deterministic CRC32 -- the hash family real switches use for ECMP: fast, uniform, and stable
    across runs (unlike Python's per-process-randomized str hash). `mod U` picks the uplink. It is a
    stand-in for ECMP's real 5-tuple hash; only a uniform, deterministic spread matters."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def materialize_flows(running_jobs):
    """{domain: [(jobId, flow_idx, size), ...]} over every domain each job crosses.

    Covers all levels, not just racks: the uplink set of 2-motivation is a union over levels,
    so a job spanning pods puts load on its pods' uplinks as well as its racks'. Domains at
    different levels are distinct objects, so one dict holds them all.

    flow_idx is 0..num_flows-1 per (job, domain) -- a lifetime-stable flow identity, so ECMP
    hashing is sticky (a flow keeps its uplink even as other jobs join/leave), like real ECMP.
    """
    by_domain = defaultdict(list)
    for job in running_jobs.values():
        w = job.workload
        for domain, depth in _crossed_domains(job):
            # actual cross-domain flow count is placement-derived: for 3d, each hosted worker
            # sits in a distinct DP ring until the domain holds a full replica, so the domain
            # carries min(workers hosted, ring count) rings. dp_only (1) and 3d_ep (ep^2)
            # stay at the frozen count. (The frozen num_flows is the job-level cap and what
            # MonkeyTree's controller charges -- see design doc 2.)
            if w.pattern == "3d":
                count = min(_gpus_in_domain(job, domain, depth), w.num_flows)
            else:
                count = w.num_flows
            for k in range(count):
                by_domain[domain].append((job.jobId, k, w.flow_size))
    return by_domain


def _gpus_in_domain(job, domain, depth):
    """GPUs of `job` inside `domain`, which sits `depth` hops above a node."""
    total = 0
    for node, gpus in job.nodes.items():
        d = node
        for _ in range(depth):
            d = d.parent
        if d is domain:
            total += len(gpus)
    return total


def _gpus_on_rack(job, rack):
    return _gpus_in_domain(job, rack, 1)


def split_replica(job):
    """True when the job's model-parallel group (tp*pp workers) crosses racks: under the
    contiguous rank layout, some rack hosts a non-multiple of tp*pp workers. Such a job has
    cross-rack PP traffic (latency-critical) in addition to its DP rings."""
    w = job.workload
    if w.pattern != "3d" or len(job.racks) <= 1:
        return False
    mp = w.tp * w.pp
    return any(_gpus_on_rack(job, rack) % mp != 0 for rack in job.racks)


def _assign_to_uplinks(flows, U, scheme, domain_name):
    """Assign flows [(jobId, flow_idx, size), ...] to U uplinks; return a list of U flow-lists."""
    uplinks = [[] for _ in range(U)]
    if scheme == "ecmp":
        # a flow's uplink depends only on its stable identity (jobId, domain, flow_idx) -> sticky
        for jid, k, size in flows:
            uplinks[_stable_hash(jid, domain_name, k) % U].append((jid, k, size))
    elif scheme in ("perfect", "monkeytree"):
        # MonkeyTree's Perfect routing (paper 5.4, edge coloring), two regimes:
        #  - flows <= U: every flow gets a dedicated uplink -> full path isolation
        #    (guaranteed reachable whenever fragmentation <= lambda = U);
        #  - flows > U (standalone Perfect routing on a fragmented cluster): colors
        #    collapse onto the U uplinks round-robin over ALL flows, job-blind,
        #    evenly multiplexing the load.
        ordered = sorted(flows, key=lambda x: (str(x[0]), x[1]))
        for i, f in enumerate(ordered):
            uplinks[i % U].append(f)
    elif scheme == "crux":
        # jobs by demand desc; each job's flows onto the currently least-loaded uplink.
        # Heap keeps assignment O(F log U) -- the naive argmin (O(F*U)) blew the wall
        # clock on meta-scale SUs (U=160). Tie-break by uplink index = same order the
        # argmin scan produced, so results are unchanged.
        import heapq
        by_job = defaultdict(list)
        for f in flows:
            by_job[f[0]].append(f)
        heap = [(0.0, u) for u in range(U)]          # already sorted: load 0, index asc
        for jid in sorted(by_job, key=lambda j: -sum(s for _, _, s in by_job[j])):
            for f in by_job[jid]:
                load, u = heapq.heappop(heap)
                uplinks[u].append(f)
                heapq.heappush(heap, (load + f[2], u))
    else:
        raise ValueError(f"unknown routing scheme: {scheme}")
    return uplinks


def compute_competing(running_jobs, oversub, scheme, link_capacity=LINK_CAPACITY):
    """{jobId: max inter-job competing bandwidth (Gbps) over the job's uplinks}."""
    competing = {jid: 0.0 for jid in running_jobs}
    r = None
    for domain, flows in materialize_flows(running_jobs).items():
        if r is None:                      # one fabric per run; derive the tier ratio once
            r = _ratio_for(domain, oversub)
        U = _num_uplinks(domain, r)
        if scheme == "spray":
            # packet spraying: every flow split evenly over all U uplinks -> each uplink carries
            # (rack total)/U, so a job's inter-job competing load is (others' total)/U (no hotspots).
            per_job = defaultdict(float)
            for jid, _, size in flows:
                per_job[jid] += size
            total = sum(per_job.values())
            for jid, own in per_job.items():
                competing[jid] = max(competing[jid], min((total - own) / U, link_capacity))
        elif scheme == "partition":
            # Naive static partition (the alternative rejected in design 3): the domain's
            # uplink bandwidth is divided evenly among the k jobs crossing it, demand-blind.
            # No two jobs share a link, but each keeps only 1/k of every link's capacity --
            # fluid-equivalent to foreign traffic occupying the other (k-1)/k, which is the
            # charge fed to the job's own calibrated curve (comm-light jobs have flat curves
            # and shrug it off; comm-heavy jobs are strangled by their slice).
            jobs_here = {jid for jid, _, _ in flows}
            if len(jobs_here) > 1:
                charge = link_capacity * (len(jobs_here) - 1) / len(jobs_here)
                for jid in jobs_here:
                    competing[jid] = max(competing[jid], charge)
        else:
            for uflows in _assign_to_uplinks(flows, U, scheme, domain.name):
                per_job = defaultdict(float)
                for jid, _, size in uflows:
                    per_job[jid] += size
                total = sum(per_job.values())
                for jid, own in per_job.items():   # inter-job only (exclude own flows)
                    comp = total - own
                    if scheme == "crux" and len(per_job) > 1:
                        # Crux's intensity-based flow scheduling (ported from the legacy
                        # --enable-crux model): on a contended uplink the charged competing
                        # load is tilted by own demand^2 / mean-of-squares, so heavy senders
                        # absorb disproportionally more of the collision and light jobs are
                        # shielded (priority ~ 1/demand, Crux's GPU-intensity ranking).
                        msq = sum(d * d for d in per_job.values()) / len(per_job)
                        comp *= own * own / msq
                    competing[jid] = max(competing[jid], min(comp, link_capacity))
    return competing


def recompute_speeds(running_jobs, oversub, scheme, link_capacity=LINK_CAPACITY):
    """Set job.speed for every running job under inter-job contention. Returns the competing map."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    competing = compute_competing(running_jobs, oversub, scheme, link_capacity)
    # dedicated state: a job is fully dedicated when, on every domain it crosses at every
    # level, the total cross-domain flow count (its own + co-tenants') fits the uplinks --
    # i.e. a per-flow dedicated routing assignment exists and none of its flows shares a
    # link. The simulator time-weights this into dedicatedFrac (design: flow-granular packing).
    flowsByDomain = materialize_flows(running_jobs)
    if scheme == "partition":
        # static slices never share a link, but "dedicated" means full-rate isolation:
        # only the sole crossing tenant of all its domains keeps the whole uplink set.
        domain_ok = {d: len({jid for jid, _, _ in fs}) <= 1 for d, fs in flowsByDomain.items()}
    else:
        domain_ok = {d: len(fs) <= _num_uplinks(d, _ratio_for(d, oversub))
                     for d, fs in flowsByDomain.items()}
    for jid, job in running_jobs.items():
        crossed = _crossed_domains(job)
        job._dedicated = not crossed or all(domain_ok.get(d, True) for d, _ in crossed)
        job.set_speed(job.workload.speed_at(competing[jid], split_replica(job)))
    return competing
