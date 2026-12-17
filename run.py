"""Run a paper experiment or plot its archived measurements."""
import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = {"7": 10, "8": 40, "9": 28, "11": 24, "12": 24, "13": 12, "14": 4}


def load_plan(target):
    with (ROOT / "experiments.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len({r["id"] for r in rows}) != 113 or len(rows) != 113:
        raise ValueError("Incomplete experiment list or duplicate identifiers")
    figures = list(FIGURES) if target in ("all", "archive") else [target]
    if target == "quick":
        figures = ["7"]
        rows = [r for r in rows if r["topo"] == "crux-single" and r["system"] in ("Crux", "SAGE")]
    groups = {k: [r for r in rows if k in r["figures"].split()] for k in figures}
    for k, group in groups.items():
        if len(group) != (2 if target == "quick" else FIGURES[k]):
            raise ValueError(f"Incomplete experiment list for Figure {k}")
    return groups, {r["id"]: r for group in groups.values() for r in group}


def run_one(row, out):
    from metrics import summarize
    source = ROOT / row["input"]
    folder = out / row["id"]
    folder.mkdir()
    args = ["simulation/simulator.py", "--trace", source.stem, "--trace-round", row["rounds"],
            "--network-model", "flow", "--reschedule-ratio", row["ratio"], "--log-dir", str(folder)]
    for key in ("topo", "scheduler", "allocator", "routing", "oversub", "load", "seed"):
        args.extend(["--" + key, row[key]])
    if row["track"] == "1":
        args.append("--track-solvable-time")
    print("Running", row["id"], flush=True)
    start = time.monotonic()
    env = dict(os.environ, SIM_LOG="ERROR", SAGE_TRACE_DIR=str(source.parent), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (folder / "console.log").open("w") as log:
        result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Simulation failed. See {folder / 'console.log'}")
    stats = summarize(folder, row)
    print(f"Finished {row['id']} in {time.monotonic() - start:.1f} s. "
          f"Median JCT {stats['median_jct_h']:.4f} h", flush=True)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["quick", "archive", *FIGURES, "all"])
    p.add_argument("--workers", type=int, default=1, help="concurrent simulations")
    p.add_argument("--out", type=Path, help="new output directory")
    p.add_argument("--plan", action="store_true", help="print selected experiments and exit")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    groups, plan = load_plan(args.target)
    if args.plan:
        for key, row in plan.items():
            print(key, row["input"])
        print(len(plan), "experiments")
        return
    if args.target != "archive":
        for name in sorted({row["input"] for row in plan.values()}):
            if not (ROOT / name).is_file():
                raise FileNotFoundError(f"Missing simulation trace: {name}")
    out = (args.out or ROOT / "runs" / f"{args.target}-{datetime.now():%Y%m%d-%H%M%S-%f}").resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Output", out, flush=True)
    with (out / "plan.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(plan.values())).keys())
        writer.writeheader()
        writer.writerows(plan.values())
    if args.target == "archive":
        with gzip.open(ROOT / "reference.json.gz", "rt") as f:
            data = json.load(f)
        if data.keys() != plan.keys():
            raise ValueError("Archive and experiment list differ")
    else:
        import pulp
        if not pulp.PULP_CBC_CMD().available():
            raise RuntimeError("The CBC executable bundled with PuLP is unavailable")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(lambda row: run_one(row, out), plan.values())
            data = dict(zip(plan, results))
        with gzip.open(out / "results.json.gz", "wt") as f:
            json.dump(data, f, allow_nan=False)
    from plots import report
    report(groups, data, out, args.target)
    print("Done.", out)


if __name__ == "__main__":
    main()
