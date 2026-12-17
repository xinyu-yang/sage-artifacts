"""Load the frozen workload traces used by the paper's simulator."""

import os
from pathlib import Path

import pandas as pd

from job import Job
from workload import Workload


DEFAULT_TRACE_DIR = Path(__file__).resolve().parent.parent / "data" / "monkeytree"
TRACE_DIR = Path(os.environ.get("SAGE_TRACE_DIR") or DEFAULT_TRACE_DIR).expanduser().resolve()
PAPER_TRACES = (
    "lucid__dp_only",
    "lucid__dp_3d",
    "lucid__dp_3d_ep",
    "crux__dp_only",
    "crux__dp_3d",
    "crux__dp_3d_ep",
    "meta-heavy3__dp_3d_ep",
)
TRACER = {name: TRACE_DIR / f"{name}.csv" for name in PAPER_TRACES}


# Columns carrying the frozen flow profile (monkeytree traces); popped before Job(**row).
FLOW_COLS = ["pattern", "dp", "tp", "pp", "ep", "num_flows"]


def _build_job(row: dict) -> Job:
    """Build a Job from a trace-row dict and attach its Workload.

    Frozen monkeytree traces carry a flow profile (FLOW_COLS) -> Workload.from_profile.
    Legacy traces carry model + network_intensity -> Workload(model, network_intensity).
    """
    flow = {k: row.pop(k) for k in FLOW_COLS if k in row}
    job = Job(**row)  # remaining keys are all valid Job kwargs
    if flow:
        job.workload = Workload.from_profile(flow, row.get("network_intensity", "medium"))
    elif row.get("model") and row.get("network_intensity"):
        job.workload = Workload(row["model"], row["network_intensity"])
    return job


class Tracer:
    def __init__(self, traceName: str, totalNum: int = 0, roundNum: int = 1, load: float = 1.0):

        # Load trace from the trace file in TRACER
        self.df = pd.read_csv(TRACER[traceName])
        if totalNum > 0:
            self.df = self.df.head(totalNum)
        # Load knob: compress inter-arrival times (submitTime /= load) to raise concurrency.
        if load != 1.0 and not self.df.empty:
            self.df = self.df.copy()
            self.df["submitTime"] = (self.df["submitTime"] / load).round().astype(int)

        if self.df is None or self.df.empty:
            self.jobs = []
            self.df = pd.DataFrame()
            self.roundNum = 0
            self.index = 0
            self._round = 0
            self.finalDfs = []
            return

        self.traceName = traceName
        self.roundNum = roundNum
        self.finalDfs = []
        self.jobs = []
        self.index = 0
        
        if self.roundNum > 1:
            self.finalDfs.append(self.df.copy())
        else:
            self.finalDfs.append(self.df)

        for _, row in self.df.iterrows():
            job = _build_job(row.to_dict())
            self.jobs.append(job)

        self._sort_jobs("submitTime")
        self._roundTime = self.jobs[-1].get_submit_time() if self.jobs else 0
        self._maxJobId = self.df["jobId"].max() if not self.df.empty else 0
        self._round = 0
        if self.roundNum > 1:
            print(f"Round time: {self._roundTime}")
            print(f"Max job id: {self._maxJobId}")

    def job_num(self) -> int:
        if self.df.empty:
            return 0
        return self.df.shape[0] * self.roundNum
    
    def empty(self) -> bool:
        return self.df.empty

    def reset(self) -> None:
        self.index = 0
        self._round = 0
        for job in self.jobs:
            job.reset()

    def _sort_jobs(self, key: str) -> None:
        self.jobs.sort(key=lambda x: x.get_submit_time())

    def _shift_job_time(self, shiftTime: int, shiftJobId: int = 0) -> None:
        self.index = 0
        self.jobs = []
        self.df["submitTime"] = self.df["submitTime"] + shiftTime
        self.df["jobId"] = self.df["jobId"] + shiftJobId
        for _, row in self.df.iterrows():
            job = _build_job(row.to_dict())
            self.jobs.append(job)

    ROUND_GAP = 1000   # spare time between replay rounds (issue() uses the same value)

    def peek_next_time(self):
        """Submit time of the next un-issued job (for event-driven clock jumps); inf if none.
        Round-aware: when the current round is exhausted but more rounds remain, returns the
        first arrival of the NEXT round without mutating -- issue() performs the actual shift
        when the clock reaches it."""
        if self.index < len(self.jobs):
            return self.jobs[self.index].get_submit_time()
        if self.roundNum > 1 and self._round < (self.roundNum - 1):
            return self.df["submitTime"].min() + self._roundTime + self.ROUND_GAP
        return float("inf")

    def issue(self, currentTime: int) -> list[Job]:
        if self.index == len(self.jobs):
            if self.roundNum > 1 and self._round < (self.roundNum - 1):
                self._round += 1
                self._shift_job_time(self._roundTime + self.ROUND_GAP, self._maxJobId + 1)
                self.finalDfs.append(self.df.copy())

        newJobs: list[Job] = []
        for idx in range(self.index, len(self.jobs)):
            job = self.jobs[idx]
            # <= (not ==): the event-driven clock is a float and jumps, so it may land
            # exactly on or just past a submit time — issue everything that is due.
            if job.get_submit_time() <= currentTime:
                newJobs.append(job)
            else:
                break
        self.index += len(newJobs)
        return newJobs

    def print_stats(self) -> None:
        """Placeholder: concatenate per-round dataframes when multiple rounds are used."""
        assert len(self.finalDfs) == self.roundNum
        concatDf = pd.concat(self.finalDfs)
        concatDf.reset_index(inplace=True, drop=True)
