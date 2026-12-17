"""Run Megatron-LM initialization and plot the Figure 10 comparison for this GPU count."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
IMAGE = "nvcr.io/nvidia/pytorch:25.03-py3"


def command(args):
    env = dict(USER="sage", HOME="/tmp", PYTHONUNBUFFERED=1, NCCL_P2P_DISABLE=1,
               NPROC_PER_NODE=8, NNODES=args.nodes, NODE_RANK=args.rank,
               MASTER_ADDR=args.master, MASTER_PORT=args.port,
               TP_SIZE=8, CP_SIZE=1, PP_SIZE=1, MICRO_BATCH_SIZE=1,
               GLOBAL_BATCH_SIZE=2*args.nodes, NUM_LAYERS=16, HIDDEN_SIZE=4096,
               FFN_HIDDEN_SIZE=14336, SEQ_LENGTH=2048, TRAIN_SAMPLES=64, DURATION=5)
    # The hosted account starts inside the image. Use the same launcher and
    # parameters there without requiring access to a Docker daemon.
    launch = ("make -C megatron/core/datasets && "
              "exec bash -e train_llama3_staged_init.sh")
    if os.environ.get("SAGE_TESTBED_CONTAINER") == "1":
        return ["env", *(f"{k}={v}" for k,v in env.items()), "bash", "-ec",
                'cd "$1" && ' + launch, "sage", str(HERE / "megatron-lm")]
    cmd = ["docker", "run", "--rm", "--gpus", '"device=0,1,2,3,4,5,6,7"',
           "--user", f"{os.getuid()}:{os.getgid()}", "--shm-size=8g",
           "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
           "-v", f"{HERE / 'megatron-lm'}:/source:ro"]
    if args.nodes > 1:
        cmd.append("--network=host")
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    # The archived trials already had the dataset helper built. Compile that
    # extension before launch, leaving NCCL setup and JIT warmup in the timer.
    return cmd + [IMAGE, "bash", "-ec",
                  "cp -R /source /tmp/megatron && cd /tmp/megatron && " + launch]


def extract(raw, dest, gpus):
    """Adapt plain torchrun output to the archived rank-zero timing log format."""
    text = raw.read_text(errors="replace")
    fields = ["num_layers", "hidden_size", "ffn_hidden_size", "vocab_size", "tensor_model_parallel_size"]
    settings = [f"GPUS_PER_NODE: 8", f"WORLD_SIZE: {gpus}"]
    for name in fields:
        match = re.search(rf"\b{name}\s+\.+\s+(\d+)", text)
        if not match:
            raise ValueError(f"Missing {name} in {raw}")
        settings.append(match[0])
    block = re.search(r"STAGED INITIALIZATION TIMING REPORT.*?GRAND TOTAL\s+:\s+[\d.]+s", text, re.S)
    if not block:
        raise ValueError(f"Missing rank-zero timing report in {raw}")
    lines = settings + block[0].splitlines()
    dest.write_text("".join(f"[REALTIME] {line}\n" for line in lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Each node needs eight available GPUs, Docker and NVIDIA Container Toolkit. "
        "Run once per node with a common --master and distinct --rank values. "
        "For the full trial count, pass --trials 10. Rank zero writes timings and a PDF."))
    p.add_argument("--nodes", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--rank", type=int, default=0, help="node rank, starting at zero")
    p.add_argument("--master", default="127.0.0.1", help="address of rank zero")
    p.add_argument("--port", type=int, default=29500)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--out", type=Path, help="new local output directory")
    p.add_argument("--dry-run", action="store_true", help="print the launch command only")
    args = p.parse_args()
    if os.environ.get("SAGE_TESTBED_CONTAINER") == "1" and args.nodes != 1:
        p.error("The hosted testbed provides one 8-GPU node")
    if not 0 <= args.rank < args.nodes or args.trials < 1 or not 1 <= args.port <= 65535:
        p.error("Invalid rank, trial count or port")
    if args.nodes > 1 and args.master in ("localhost", "127.0.0.1", "::1"):
        p.error("Set --master to the reachable address of rank zero")
    cmd = command(args)
    if args.dry_run:
        print(shlex.join(cmd))
        return

    from analyze import plot_initialization, summarize_initialization, trial, write_csv
    gpus = args.nodes * 8
    name = f"init-{gpus}gpu-rank{args.rank}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out = args.out or HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=False)
    print("Results", out.resolve(), flush=True)
    (out / "command.txt").write_text(shlex.join(cmd) + "\n")
    rows = []
    for i in range(1, args.trials + 1):
        raw = out / f"torchrun_{i:02}.log"
        print(f"Trial {i}/{args.trials}", raw, flush=True)
        with raw.open("x") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"Trial {i} failed. See {raw}")
        if args.rank == 0:
            dest = out / f"trial_{i:02}.log"
            extract(raw, dest, gpus)
            rows.append(trial(dest))
    if not rows:
        return

    keep, summary = summarize_initialization(gpus, rows)
    timings = [dict(gpus=gpus, trial=i, **row, included=int(ok))
               for i, (row, ok) in enumerate(zip(rows, keep), 1)]
    write_csv(out / "timings.csv", timings)
    figure = out / f"figure-10-{gpus}gpu.pdf"
    write_csv(figure.with_suffix(".csv"), [summary])
    plot_initialization(figure, [summary])
    print(f"{gpus} GPUs, {summary['included']} of {len(rows)} trials included")
    print(f"Estimated initialization blocking: {summary['total_s']:.3f} s to "
          f"{summary['blocking_s']:.3f} s ({summary['reduction_pct']:.1f}% reduction)")
    print("Figure", figure)


if __name__ == "__main__":
    main()
