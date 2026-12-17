# SAGE artifact

This artifact reproduces the simulation results and analyzes the testbed measurements from *SAGE: Job Scheduling for Network Isolation in Multi-Tenant GPU Clusters*.

## Getting Started Instructions

Use x86-64 Linux with Bash and internet access during setup. [Install uv](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer) if needed. No GPU or administrator access is required.

Run all commands from the artifact root.

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Detailed Instructions

### Simulation

Start with a one-minute check of Figure 7.

```bash
python run.py quick --workers 2
```

This replays the Crux trace with SAGE and the Crux scheduler. In `runs/quick-*/quick.csv`, expect 1,406 multi-node jobs and a median completion time of 0.167 hours for each system. The largest job-size bucket should reach 100% of exclusive performance with SAGE and 68.2% with Crux.

Each run writes PDFs and CSVs to a new directory under `runs/`.

| Command | Purpose |
| --- | --- |
| `python run.py 7` | Run one figure. Replace `7` with any number below. |
| `python run.py all --plan` | List all 113 experiments without running them. |
| `python run.py all` | Run each experiment once and draw all seven figures. |
| `python run.py archive` | Redraw the paper’s figures from `reference.json.gz` for comparison. No simulations run. |

The full suite took about 39 hours of combined runtime. Allow at least 5 GB for logs. The default is one worker. Add `--workers 2` for two concurrent simulations. CBC solver time limits can cause small differences between runs.

**Reference system.** We ran eight simulations concurrently on Ubuntu 22.04.5 LTS with two Intel Xeon Gold 5218R CPUs (40 physical cores total), 251 GiB of usable RAM, Python 3.10.19 and CBC 2.10.3. Reviewers can use fewer workers.

| Figure | What to check |
| --- | --- |
| 7 | On Lucid, median job completion time (JCT) falls from 152.5 h with Crux to 0.27 h with SAGE. |
| 8 | All systems reach at least 97.5% with DP alone. SAGE's advantage grows with more varied traffic and higher oversubscription. |
| 9 | Rescheduling avoids 4.0 contended jobs per job moved on Crux and 6.6 on Lucid. |
| 11 | SAGE stays close to exclusive performance as arrivals increase. |
| 12 | SAGE reaches 99.6–100% weighted performance across job ordering policies. |
| 13 | Changing SAGE's routing shifts multi-rack performance by at most 2.5 percentage points. |
| 14 | Mean JCT on the synthetic 16,000-GPU cluster is 1.00 h with SAGE and 2.32 h with Crux. |

[experiments.csv](experiments.csv) lists the inputs and settings for each run. The workloads come from [Crux](https://github.com/alibaba/alibaba-lingjun-dataset-2023), [Lucid](https://github.com/S-Lab-System-Group/Lucid) and a synthetic trace based on Meta's published distributions. See [source licenses](data/licenses/) and [metric definitions](metrics.py).

Crux uses a warm-up replay followed by a measured replay. Lucid and Meta run once. Figures 7 and 14 exclude ideal runtimes of 10 seconds or less from the job-size plots. Figures 8, 11 and 12 weight performance by exclusive GPU-hours. In Figure 9, divide the decrease in `contended` between ratios 0 and 1 by `moved` at ratio 1.

### Testbed

#### Rerun Megatron-LM initialization on eight GPUs (Figure 10)

Since we retired several servers, we can offer eight GPUs for evaluation. At this scale, reviewers can repeat the initialization measurements in Figure 10 and estimate the blocking time saved by overlapping setup with execution. The original trials showed a 90.3% reduction on eight GPUs and 91.8% on 32 GPUs. We provide the 16- and 32-GPU logs for analysis.

To reserve a time slot, send a fresh SSH public key without an identifying comment through HotCRP. We will provide temporary access and login instructions there.

From the artifact root on the testbed, run one trial (about three minutes) or add `--trials 10` for the original trial count.

```bash
python testbed/run_megatron_initialization.py
```

The script plots the initialization stages and estimated blocking time using only the new measurements. It saves `figure-10-8gpu.pdf`, the summary `figure-10-8gpu.csv`, and per-trial `timings.csv` in a new directory under `testbed/runs/`.

#### Analysis of recorded measurements

Rebuild Figures 6 and 10, Table 3 and the supporting measurements from the [recorded logs](testbed/logs/).

```bash
python testbed/analyze.py
```

The analysis reads 393 measurement files and writes results under `testbed/runs/` in a few seconds.

| Output | What to check |
| --- | --- |
| `figure-6.pdf`, `table-3.csv` | Logistic R² averages 0.95 for DP, 0.93 for PP, 0.87 for EP and 0.96 for vLLM. |
| `figure-10.pdf`, `figure-10.csv` | Estimated initialization blocking on 32 GPUs falls from 7.75 to 0.63 seconds (91.8%). |
| `serving.csv` | With preloaded weights, vLLM blocking falls from 10.95 to 8.21 seconds on one GPU. |
| `contention.csv` | Training iterations take 15–16% longer under contention. FAST takes 1.92× as long. |

The calibration uses 119 bandwidth settings across 12 profiles. [analyze.py](testbed/analyze.py) fits curves at configured bandwidths and scores them at measured bandwidths. The simulator uses [adjusted parameters](simulation/workloads/).

Figure 10 uses 10 trials each at 8, 16 and 32 GPUs. The analysis excludes setup times more than two standard deviations from each group mean, retaining 9, 9 and 10 trials. Both blocking estimates include a modeled 0.48-second checkpoint load and exclude state transfer between nodes.
