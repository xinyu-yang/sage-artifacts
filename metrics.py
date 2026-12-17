"""Convert one simulator output directory to the statistics used in the paper."""
import numpy as np
import pandas as pd

EDGES = {"crux-single": [8, 32, 64, 128, 256, 1024],
         "lucid": [8, 16, 32, 64, 128, 256],
         "meta": [8, 32, 128, 512, 2048, 4096]}
JOBS = {"crux-single": 2961, "lucid": 66824, "meta": 50000}


def read(folder, kind):
    files = list(folder.glob(f"{kind}_*.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one {kind} CSV in {folder}, found {len(files)}")
    return pd.read_csv(files[0])


def summarize(folder, row):
    topo = row["topo"]
    figs = row["figures"].split()
    jobs = read(folder, "summary")
    n = JOBS[topo]
    if len(jobs) != n * int(row["rounds"]) or not jobs.jobId.is_unique:
        raise ValueError(f"Incomplete or duplicate jobs in {folder}")
    # Replay shifts all round-two IDs above the maximum round-one ID.
    if row["rounds"] == "2":
        jobs = jobs.sort_values("jobId").tail(n)
    elapsed = jobs.endTime - jobs.startTime
    wall = jobs.runTime.where(jobs.runTime > 0, elapsed) if "runTime" in jobs else elapsed
    if not (np.isfinite(wall) & (wall > 0) & (jobs.endTime >= jobs.submitTime)).all():
        raise ValueError(f"Invalid run times in {folder}")
    jobs = jobs.assign(speed=jobs.duration / wall)
    multi = jobs[jobs.numGpus > 8]
    jct = multi.endTime - multi.submitTime
    stats = dict(jobs=n, multi=len(multi), migrations=int(jobs.migrations.sum()),
                 median_jct_h=float(jct.median()/3600), mean_jct_h=float(jct.mean()/3600),
                 weighted_pct=float(100*np.average(multi.speed, weights=multi.numGpus*multi.duration)))
    if "7" in figs or "14" in figs:
        # Only the job-size plots exclude jobs with ideal duration <= 10 seconds.
        b = multi[multi.duration > 10]
        buckets = b.groupby(pd.cut(b.numGpus, EDGES[topo]), observed=False).speed.mean()
        stats.update(bucket_pct=(100*buckets).tolist(), jct_s=sorted(jct.tolist()))
    if "13" in figs:
        stats["spanning_pct"] = float(100*jobs.loc[jobs.spansRacks, "speed"].mean())
    if "9" in figs:
        run = wall - 10 * jobs.migrations
        stats["contended"] = int((run > jobs.duration * 1.001 + 1).sum())
        stats["moved"] = int((jobs.migrations > 0).sum())
    if ("9" in figs or "14" in figs) and row["system"] == "SAGE" and float(row["ratio"]) == 1:
        solves = read(folder, "ilp_solves")
        solves = solves[solves.jobId.isin(jobs.jobId)]
        stats.update(attempts=len(solves), median_plan_s=float(solves.solveTime.median()),
                     median_nodes=float(solves.numNodes.median()), scope=sorted(solves.numJobs.tolist()))
        if "9" in figs:
            events = read(folder, "resolution")
            events = events[events.jobId.isin(jobs.jobId)]
            delays = (events.solvableClock - events.contendedClock).dropna().clip(lower=0)
            bins = pd.cut(multi.admissionFreeNodes / multi.admissionNodeDemand,
                          [1, 1.5, 2, 4, 8, 16, np.inf], include_lowest=True)
            clean = ~multi.jobId.isin(events.jobId)
            stats.update(wait_s=sorted(delays.tolist()), unresolved=len(events)-len(delays),
                         within_300_pct=float(100*(delays <= 300).mean()),
                         clean_pct=(100*clean.groupby(bins, observed=False).mean()).tolist())
    return stats
