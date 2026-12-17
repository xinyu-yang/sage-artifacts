"""Rebuild SAGE testbed figures and tables from measurement logs on a CPU."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
FIG6 = {"dp-medium": "DP", "pp-low": "PP", "ep-low": "EP"}
INK, AXIS, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
TEAL, ORANGE, PURPLE = "#1b9e77", "#d95f02", "#7570b3"
plt.rcParams.update({"pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
                     "axes.axisbelow": True})


def verify():
    count = sum(p.is_file() for p in LOGS.rglob("*") if p.suffix in {".log", ".json"})
    if count != 393:
        raise ValueError(f"Expected 393 measurement files in {LOGS}, found {count}")


def write_csv(dest, rows):
    with dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def samples(path, pattern):
    data = np.array(re.findall(pattern, path.read_text()), dtype=float)
    if not data.size:
        raise ValueError(f"Missing measurement in {path}")
    return data


def stats(values):
    values = values[np.isfinite(values) & (values != 0)]
    if len(values) >= 4:
        q1, q3 = np.percentile(values, [25, 75])
        margin = 1.5 * (q3 - q1)
        values = values[(values >= q1 - margin) & (values <= q3 + margin)]
    if not values.size:
        raise ValueError("Empty measurement series")
    return values.mean(), values.std()


def iterations(folder):
    return samples(folder / "megatron_training.log", r"elapsed time per iteration \(ms\): ([\d.]+)")


def profile(folder):
    # TX is in MB/s. The traffic monitor reports the sum of both directions.
    app = samples(folder / "app.log", r"TX:([\d.]+)MB/s") * 8 / 1000
    background = samples(folder / "rdma_monitor.log", r":([\d.]+)Gbps") / 2
    if (folder / "bench.json").exists():
        bench = json.loads((folder / "bench.json").read_text())
        ms = 1000 * bench["elapsed_time"] / bench["num_requests"]
        sd = 0
    else:
        series = iterations(folder)
        ms, sd = stats(series[4:] if len(series) > 4 else series)
    return int(folder.name.removesuffix("Gbps")), ms, sd, stats(app)[0], stats(background)[0]


def logistic(x, b, delta, k, x0):
    return b + delta / (1 + np.exp(-k * (x - x0)))


def scores(y, app, traffic, params):
    # Table 3 evaluates the curves on measured traffic using the printed precision
    # of the original per-setting summaries. The fit itself uses full precision.
    y, app, traffic = [np.array([float(f"{v:.2f}") for v in a]) for a in (y, app, traffic)]

    def r2(pred):
        return 1 - ((y - pred)**2).sum(axis=-1) / ((y - y.mean())**2).sum()

    phi = np.arange(201)[:, None] / 200
    demand = app.max()

    def linear(capacity):
        rate = np.clip(capacity - traffic, 1e-6, demand)
        return r2(y.min() * (1 - phi + phi * demand / rate)).max()

    return (linear(100), max(linear(c) for c in range(40, 161, 5)), r2(logistic(traffic, *params)))


def calibration(out):
    rows, fits, table = [], [], []
    fig = plt.figure(figsize=(9, 3.4))
    parts = fig.subfigures(1, 3, wspace=0)
    axes = [part.add_axes([0.30, 1.06/3.4, 0.65, 1.68/3.4]) for part in parts]
    for i, (part, label) in enumerate(zip(parts, FIG6.values())):
        part.text(0.5, 0.035, f"({chr(97+i)}) {label}", ha="center", fontsize=14)
    for family in ("dp", "pp", "ep", "vllm-pp"):
        family_scores = []
        for intensity in ("low", "medium", "high"):
            name = f"{family}-{intensity}"
            folders = sorted((LOGS / "calibration" / name).glob("*Gbps"))
            x, y, sd, app, traffic = np.array([profile(p) for p in folders]).T
            params, _ = curve_fit(logistic, x, y, p0=[y.min(), np.ptp(y), 0.1, x.mean()], maxfev=10000)
            pred = logistic(x, *params)
            s = scores(y, app, traffic, params)
            family_scores.append(s)
            fits.append(dict(profile=name, baseline=params[0], delta=params[1], k=params[2],
                             x0=params[3], linear_100=s[0], linear_fitted=s[1], logistic=s[2]))
            for i, rate in enumerate(x):
                rows.append(dict(profile=name, setting_Gbps=int(rate), measured_Gbps=traffic[i],
                                 app_Gbps=app[i], mean_ms=y[i], std_ms=sd[i], fitted_ms=pred[i]))
            if name in FIG6:
                ax = axes[list(FIG6).index(name)]
                ax.scatter(x, y, color=TEAL, label="Measured", s=50)
                ax.errorbar(x, y, yerr=sd, fmt="none", ecolor=TEAL, capsize=2,
                            capthick=2, linewidth=1)
                ax.plot(x, pred, "-s", ms=8, lw=1, color=ORANGE, label="Fitted")
                ax.set_xticks([0, 50, 100])
                ax.set_xlabel("Bandwidth (Gbps)", fontsize=16, color=AXIS)
                ax.set_ylabel("Iteration Time (ms)", fontsize=16, color=AXIS)
                ax.ticklabel_format(style="sci", axis="y", scilimits=(0,0))
                ax.yaxis.get_offset_text().set_fontsize(16)
                ax.tick_params(colors=AXIS, labelsize=16)
                ax.grid(True, color=GRID, lw=0.8)
                ax.legend(fontsize=16, loc="lower center", bbox_to_anchor=(0.40,1.05),
                          ncol=2, frameon=False, handlelength=1, handletextpad=0.5,
                          columnspacing=0.8, labelcolor=INK)
        a, b, c = np.mean(family_scores, axis=0)
        label = "vLLM" if family == "vllm-pp" else family.upper()
        table.append(dict(workload=label, linear_100=f"{a:.2f}", linear_fitted=f"{b:.2f}", logistic=f"{c:.2f}"))
        print(f"{label:5}   {a:6.2f}   {b:6.2f}   {c:6.2f}")
    fig.savefig(out / "figure-6.pdf")
    plt.close(fig)
    write_csv(out / "calibration.csv", rows)
    write_csv(out / "fits.csv", fits)
    write_csv(out / "table-3.csv", table)


def trial(path):
    text = path.read_text()
    config = dict(re.findall(r"\]\s+(\w+)\s+\.+\s+(\d+)", text))
    layers, h, ffn, vocab, tp = [int(config[k]) for k in (
        "num_layers", "hidden_size", "ffn_hidden_size", "vocab_size", "tensor_model_parallel_size")]
    # The original analysis models BF16 weights and two FP32 Adam moments.
    params = layers * (4*h*h + 3*h*ffn) + 2*vocab*h
    load = params * (2 + 4 + 4) / (tp * 1024**3 * 12)
    cpu, setup, memory = [float(x) for x in re.findall(r"SUBTOTAL\s+:\s+([\d.]+)s", text)]
    total = float(re.search(r"GRAND TOTAL\s+:\s+([\d.]+)s", text)[1])
    timings = {k:float(v) for k,v in re.findall(r"\]\s+(\w+)\s+:\s+([\d.]+)s", text)}
    nccl = timings["torch_distributed_init"] + timings["model_parallel_init"]
    jit = timings["compile_dependencies"] + timings["jit_warmup"]
    other = sum(timings[k] for k in ("data_iterators", "random_seed_setup",
                                     "set_global_variables", "setup_logging"))
    return dict(cpu_s=cpu, setup_s=setup, nccl_s=nccl, jit_s=jit, other_s=other,
                memory_s=memory, checkpoint_estimate_s=load, total_s=total+load, blocking_s=memory+load)


def summarize_initialization(gpus, rows):
    times = np.array([r["setup_s"] for r in rows])
    keep = abs(times - times.mean()) <= 2 * times.std()
    data = {k:np.array([r[k] for r in rows])[keep] for k in rows[0]}
    avg = {k:v.mean() for k,v in data.items()}
    summary = dict(gpus=gpus, included=int(keep.sum()), **avg,
                   total_std_s=data["total_s"].std(), blocking_std_s=data["blocking_s"].std(),
                   reduction_pct=100*(1-avg["blocking_s"]/avg["total_s"]))
    return keep, summary


def initialization(out):
    trials, means = [], []
    for gpus in [8, 16, 32]:
        folder = LOGS / "initialization" / f"x{gpus}"
        rows = [trial(folder / f"trial_{i:02}.log") for i in range(1, 11)]
        keep, summary = summarize_initialization(gpus, rows)
        trials.extend(dict(gpus=gpus, trial=i, included=int(k), **r)
                      for i, (r, k) in enumerate(zip(rows, keep), 1))
        means.append(summary)
    write_csv(out / "initialization-trials.csv", trials)
    write_csv(out / "figure-10.csv", means)
    plot_initialization(out / "figure-10.pdf", means)
    m = means[-1]
    print(f"32 GPUs    {m['total_s']:.2f} s to {m['blocking_s']:.2f} s  ({m['reduction_pct']:.1f}% reduction)")


def plot_initialization(path, means):
    """Plot the stage breakdown and compare blocking at the largest supplied scale."""
    fig = plt.figure(figsize=(8,3))
    breakdown, comparison = fig.subfigures(1, 2, width_ratios=[5,3], wspace=0)
    left = breakdown.add_axes([0.21,0.20,0.77,0.55])
    right = comparison.add_axes([0.19,0.13,0.72,0.83])
    positions = range(len(means))
    start = np.zeros(len(means))
    layers = [("cpu_s","CPU Prep","#66a61e","//"), ("nccl_s","NCCL Init",TEAL,"\\\\"),
              ("jit_s","JIT Warmup",ORANGE,"oo"), ("other_s","Other","#e6ab02","xx"),
              ("blocking_s","Loading",PURPLE,"++")]
    for field, label, color, hatch in layers:
        width = np.array([r[field] for r in means])
        left.barh(positions, width, left=start, label=label, hatch=hatch,
                  facecolor="none", edgecolor=color, linewidth=1.2, height=0.55)
        start += width
    left.set(yticks=positions, yticklabels=[f"{r['gpus']} GPUs" for r in means],
             xlim=(0, max(r["total_s"] for r in means)*1.08))
    if len(means) == 1:
        left.set_ylim(-0.75, 0.75)
    left.set_xlabel("Time (s)", fontsize=15, color=AXIS)
    left.invert_yaxis()
    breakdown.legend(*left.get_legend_handles_labels(), loc="upper center",
                     bbox_to_anchor=(0.5,1.02), handlelength=1, handleheight=1,
                     handletextpad=0.5, columnspacing=1, ncol=3, frameon=False,
                     fontsize=15, labelcolor=INK)
    m = means[-1]
    total, blocking = m["total_s"], m["blocking_s"]
    times = [total, blocking]
    deviations = [m["total_std_s"], m["blocking_std_s"]]
    right.bar(["Vanilla", "Optimized"], times, width=0.4,
              yerr=deviations if m["included"] > 1 else None, capsize=5,
              color=[ORANGE,TEAL], edgecolor=AXIS, linewidth=0.6,
              error_kw=dict(ecolor=AXIS, elinewidth=1))
    for i, (time, std) in enumerate(zip(times, deviations)):
        right.text(i, time+std+0.3, f"{time:.2f}s", ha="center", va="bottom",
                   fontsize=13, fontweight="bold", color=INK)
    right.annotate(f"{m['reduction_pct']:.1f}%\nreduction", (0.85, total*0.72), ha="center",
                   va="center", fontsize=13, fontweight="bold", color=PURPLE,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PURPLE))
    right.annotate("", xy=(1, blocking+1), xytext=(0, total-0.5),
                   arrowprops=dict(arrowstyle="->", color=PURPLE, lw=2))
    ylabel = "Est. blocking (s)" if len(means) == 1 else "Migration Time (s)"
    right.set_ylabel(ylabel, fontsize=15, color=AXIS)
    right.set_ylim(0, total*1.25)
    for ax, direction in [(left,"x"), (right,"y")]:
        for spine in ax.spines.values():
            spine.set_color(AXIS)
        ax.tick_params(colors=AXIS, labelsize=15)
        ax.grid(True, axis=direction, color=GRID, lw=0.8)
    fig.savefig(path)
    plt.close(fig)


def other_measurements(out):
    v = json.loads((LOGS / "initialization/vllm.json").read_text())
    tests = {r["test"]:r for r in v["results"]}
    preload = tests["preloaded_weights"]
    full = tests["full_initialization"]["full_time"]
    blocking = preload["blocking_time"]
    serving = dict(full_s=full, blocking_s=blocking, preload_s=preload["preload_time"],
                   memory_MB=preload["mem_after_stage1_mb"], reduction_pct=100*(1-blocking/full))
    write_csv(out / "serving.csv", [serving])
    print(f"vLLM       {full:.2f} s to {blocking:.2f} s  ({serving['reduction_pct']:.1f}% reduction)")
    rows = []
    folder = LOGS / "contention"
    for model in ("gpt", "llama"):
        a,b = [stats(iterations(folder/model/case))[0]/1000 for case in ("isolated","colocated")]
        rows.append(dict(workload=model, alone_s=a, shared_s=b, slowdown=b/a))
    fast = json.loads((folder / "fast.json").read_text())
    a,b = [fast[k]["finish_time_sec"] for k in ("balanced","contention")]
    rows.append(dict(workload="FAST", alone_s=a, shared_s=b, slowdown=b/a))
    write_csv(out / "contention.csv", rows)
    for r in rows:
        print(f"{r['workload']:10} {r['slowdown']:.3f}× slowdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory")
    args = parser.parse_args()
    verify()
    output = args.out or ROOT / "runs" / f"{datetime.now():%Y%m%d-%H%M%S-%f}"
    output.mkdir(parents=True, exist_ok=False)
    print("R²       C=100   Fit C   Logistic")
    calibration(output)
    initialization(output)
    other_measurements(output)
    print("Results", output.resolve())
