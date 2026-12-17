"""Render the paper panels from the statistics of the selected runs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from metrics import EDGES

TRACES = ["crux-single", "lucid"]
NAME = {"crux-single": "Crux", "lucid": "Lucid"}
INK, AXIS, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
TEAL, ORANGE = "#1b9e77", "#d95f02"
# Label, color, marker and line style used in the paper.
STYLES = {
    "SAGE": ("SAGE", TEAL, "o", "-"),
    "MonkeyTree": ("MonkeyTree", ORANGE, "s", "--"),
    "Crux": ("Crux", "#7570b3", "D", "-."),
    "Quota": ("Quota-based", "#666666", "v", (0, (1, 1))),
    "Consolidation": ("Consolidation", "#e6ab02", "^", ":"),
}
SYSTEMS = [k for k in STYLES if k != "Quota"]
HATCHES = ["//", "\\\\", "oo", "xx"]
plt.rcParams.update({"pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
                     "axes.edgecolor": AXIS, "axes.labelcolor": AXIS, "axes.axisbelow": True})


def panels(*widths):
    """Keep the paper's physical panel sizes, including separate panel legends."""
    fig = plt.figure(figsize=(sum(widths), 3))
    return fig, fig.subfigures(1, len(widths), width_ratios=widths, wspace=0, squeeze=False)[0]


def axes(panel, bounds, xlabel, ylabel="", title="", grid="y", size=15):
    ax = panel.add_axes(bounds)
    ax.set_xlabel(xlabel, fontsize=size)
    ax.set_ylabel(ylabel, fontsize=size)
    ax.tick_params(colors=AXIS, labelsize=size)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    if title:
        ax.set_title(title, fontsize=size, color=INK, y=1, pad=0, va="center",
                     bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    return ax


def legend(panel, ax, cols, size=15, y=1.02, gap=1):
    panel.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=size, labelcolor=INK,
                 ncol=cols, loc="upper center", bbox_to_anchor=(0.5, y), columnspacing=gap)


def cdf(ax, values, **kwargs):
    ax.plot(values, np.arange(1, len(values)+1)/len(values), lw=2, **kwargs)
    ax.set_ylim(0, 1.02)


def performance(frame):
    rail = "meta" in frame.topo.values
    single = frame.topo.nunique() == 1
    if single:
        fig, (left,) = panels(7)
        right = left
    else:
        fig, (left, right) = panels(7, 7)
    for j, trace in enumerate(frame.topo.unique()):
        group = frame[frame.topo == trace].set_index("system")
        title = "" if rail else NAME[trace]
        bounds = ([0.122, 0.235, 0.372, 0.588] if single else
                  [0.122 + j*0.471, 0.218, 0.386, 0.499])
        a = axes(left, bounds, "Job size (GPUs)", "" if j else "Normalized perf. (%)",
                 title, "both" if rail else "y")
        bounds = ([0.606, 0.235, 0.372, 0.588] if single else
                  [0.112 + j*0.471, 0.235, 0.395, 0.481])
        b = axes(right, bounds, "JCT (s)", "" if j else "CDF", title, "both")
        edges = EDGES[trace][1:-1]
        for system, (label, color, marker, ls) in STYLES.items():
            if system not in group.index:
                continue
            row = group.loc[system]
            a.plot(np.arange(len(edges)+1)-0.5, row.bucket_pct, marker=marker, ms=8, lw=1,
                   color=color, label=label, mfc="none", mew=1.5, ls=ls if single else "-")
            cdf(b, row.jct_s, color=color, label=label, ls=ls)
        a.set(xticks=range(len(edges)), xticklabels=edges, xlim=(-0.75, len(edges)-0.25),
              ylim=(40, 100))
        b.set(xscale="log", yticks=np.linspace(0, 1, 6))
        if not j:
            legend(left, a, len(group) if single else 3, y=1.02 if single else 1)
            if not single:
                legend(right, b, 3, y=1)
    return fig


def sensitivity(frame, num):
    settings = {8: [("workload", ["dp_only","dp_3d","dp_3d_ep"], ["DP-only","3D","3D+EP"], "Parallelism"),
                    ("oversub", ["1","2","4"], ["1:1","2:1","4:1"], "Oversubscription")],
                11: [("load", [0.8,1,1.2], ["0.8×","1×","1.2×"], "Load")],
                12: [("scheduler", ["fifo","lucid","tiresias"], ["FCFS","Lucid","Tiresias"], "Scheduling policy")]}
    fig, parts = panels(*([7] * len(settings[num])))
    for (key, levels, labels, title), part in zip(settings[num], parts):
        for j, trace in enumerate(TRACES):
            group = frame[frame.topo == trace]
            if key == "workload":
                group = group[group.oversub == "4"]
            if key == "oversub":
                group = group[group.workload == "dp_3d_ep"]
            table = group.pivot(index=key, columns="system", values="weighted_pct")
            ax = axes(part, [0.112+j*0.471, 0.218, 0.395, 0.599], title,
                      "" if j else "Normalized perf.", NAME[trace])
            for i, system in enumerate(SYSTEMS):
                ax.bar(np.arange(3)+(i-1.5)*0.22, table.loc[levels, system]/100, width=0.2,
                       edgecolor=STYLES[system][1], hatch=HATCHES[i], facecolor="none",
                       linewidth=1.2, label=system)
            ax.set(xticks=range(3), xticklabels=labels, ylim=(0, 1.05), yticks=np.linspace(0,1,6))
            if not j:
                legend(part, ax, 4)
    return fig


def mechanisms(frame):
    fig, (scan, repair, counts) = panels(4, 7, 7)
    a = axes(scan, [0.236,0.245,0.727,0.605], "Free nodes / job demand", "Clean scan (%)",
             grid="both", size=17)
    b = axes(repair, [0.124,0.248,0.407,0.585], "Conflict-set size |J|", "CDF", grid="both", size=17)
    c = axes(repair, [0.571,0.248,0.407,0.585], "Solvability wait (s)", grid="both", size=17)
    c.tick_params(axis="y", left=False, labelleft=False)
    marks = []
    for j, (trace, color, marker) in enumerate(zip(TRACES, [TEAL,ORANGE], ["o","s"])):
        group = frame[frame.topo == trace]
        row = group[group.ratio == 1].iloc[0]
        label = f"{NAME[trace]} ({row.load:g}×)"
        a.plot(np.arange(6)-0.5, row.clean_pct, marker=marker, color=color, label=label,
               lw=2, ms=8, mfc="none", mew=1.5)
        cdf(b, row.scope, color=color, label=label)
        cdf(c, row.wait_s, color=color)
        frac = row.within_300_pct/100
        c.plot([300], [frac], marker="o", ms=6, color=color)
        marks.append((frac, color))
        d = axes(counts, [0.143+j*0.443,0.245,0.390,0.517], "Reschedule ratio",
                 "" if j else "Number of jobs", label, "both", 17)
        for key, name, col, symbol in [("moved","Rescheduled jobs",TEAL,"o"),
                                       ("contended","Contended jobs",ORANGE,"s")]:
            s = group.groupby("ratio")[key].agg(["mean","min","max"])
            d.plot(s.index, s["mean"], color=col, marker=symbol, label=name, lw=2,
                   ms=8, mfc="none", mew=1.5)
            d.fill_between(s.index, s["min"], s["max"], color=col, alpha=0.12, lw=0)
        d.set(xticks=[0,0.5,1], xlim=(-0.08,1.08))
        d.ticklabel_format(axis="y", style="sci", scilimits=(0,0), useMathText=True)
        d.yaxis.get_offset_text().set_fontsize(17)
    a.set(xticks=range(5), xticklabels=["1.5","2","4","8","16"], xlim=(-0.65,4.65),
          ylim=(0,105), yticks=range(0,101,20))
    scan.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=17, labelcolor=INK,
                loc="lower right", bbox_to_anchor=(0.98,0.20))
    b.set_xticks(range(0, int(b.get_xlim()[1])+5, 5))
    limit = max(500, max(max(v) for v in frame.wait_s.dropna()))
    c.set_xlim(0, limit)
    # Leave room for four-digit ticks on traces with long waits.
    c.xaxis.set_major_locator(MaxNLocator(nbins=3 if limit > 1600 else 5, steps=[1, 2, 2.5, 5, 10]))
    c.axvline(300, color=AXIS, lw=1.2, ls="--")
    for k, (frac, color) in enumerate(sorted(marks)):
        c.annotate(f"{frac:.0%}", (300, frac), xytext=(0.65,0.36+0.15*k), textcoords="axes fraction",
                   fontsize=15, color=color, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=color, lw=0.9))
    c.annotate("activation\nwindow", (300,0.05), xytext=(6,0), textcoords="offset points",
               fontsize=15, fontweight="bold", color=AXIS)
    legend(repair, b, 2, 17, 1.02, 1.2)
    legend(counts, d, 2, 17, 1, 1.2)
    return fig


def routing(frame):
    fig, (part,) = panels(4)
    ax = axes(part, [0.218,0.146,0.745,0.654], "", "Normalized perf.", size=17)
    colors = [TEAL,"#63bda2","#abdccc"]
    names = ["SAGE × ECMP","SAGE × Crux","SAGE × PR"]
    for j, trace in enumerate(TRACES):
        vals = frame[frame.topo == trace].set_index("system").spanning_pct / 100
        for i, system in enumerate(["SAGE","SAGE-Crux","SAGE-PR"]):
            x = j+(i-1)*0.26
            v = vals[system]
            ax.bar(x, v, width=0.24, color=colors[i], edgecolor=AXIS, linewidth=0.6)
            ax.text(x, v/2, f"{v:.2f}", ha="center", va="center", rotation=90, fontsize=17, color=INK)
        ax.hlines(vals.loc[SYSTEMS[1:]].max(), j-0.42, j+0.42, color=ORANGE, ls="--", lw=2)
    ax.set(xticks=[0,1], xticklabels=["Crux (1.5×)","Lucid (1×)"], ylim=(0,1.12))
    handles = [Patch(facecolor=colors[i], edgecolor=AXIS, label=names[i]) for i in (0,2,1)]
    handles.append(Line2D([], [], color=ORANGE, ls="--", lw=2, label="Best baseline"))
    part.legend(handles=handles, frameon=False, fontsize=17, labelcolor=INK, ncol=2,
                loc="upper center", bbox_to_anchor=(0.5,1.02), columnspacing=0.5,
                handlelength=0.7, handleheight=0.7, handletextpad=0.2, labelspacing=0.1, borderaxespad=0)
    return fig

def report(groups, data, out, target):
    for k, rows in groups.items():
        f = pd.DataFrame([{**r, **data[r["id"]]} for r in rows])
        f["workload"] = f.input.str.split("__").str[-1].str.removesuffix(".csv")
        f[["load","ratio"]] = f[["load","ratio"]].astype(float)
        if k in ("7","14"):
            fig = performance(f)
        elif k == "9":
            fig = mechanisms(f)
        elif k == "13":
            fig = routing(f)
        else:
            fig = sensitivity(f, int(k))
        name = "quick" if target=="quick" else "figure-" + k
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)
        f.drop(columns=["jct_s","wait_s","scope"], errors="ignore").to_csv(out / (name + ".csv"), index=False)
        print(f"Wrote {name}.pdf and {name}.csv")
