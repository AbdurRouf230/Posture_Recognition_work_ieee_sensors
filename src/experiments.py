"""Runs every experiment of the paper, one training job at a time (GPU), then the scoring (CPU).

  python experiments.py status            what is finished
  python experiments.py train             every training block of plan.py, one job after another
  python experiments.py block <name> ...  one or more blocks, e.g.  block07_yolo
  python experiments.py post              latency, INT8, scores + tables, figures (after training)
  python experiments.py all               train, then post

run_all_experiments.ipynb calls the same functions, block by block. All code is in this folder:
  main.py (ThermalNet), baselines.py (all baselines: ImageNet backbones, YOLO), data.py, metrics.py, train.py, plan.py (the runs), score.py,
  perf.py, figures.py.
Finished seeds are skipped, so an interrupted block continues where it stopped (the seed that was running restarts;
learning-rate trials that finished are kept). Logs: logs/v2/<block>__<tag>.log. Results: runs/<tag>/, results/.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import psutil
from tqdm.auto import tqdm

import plan as P

os.system("")                                      # ANSI cursor moves in the Windows console (progress bars)

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RUNS = WD / "runs"
RES = WD / "results"
LOGS = WD / "logs" / "v2"
LOGS.mkdir(parents=True, exist_ok=True)
PY = sys.executable
EPOCHS = 50
from main import THERMALNET_EPOCHS      # noqa: E402  (ThermalNet runs: 30 epochs)
STATUS = LOGS / "scheduler_status.json"

NOISE = re.compile(r"warning|triton|from_numpy|oneDNN|^W\d{4}|^I\d{4}", re.I)
EPOCH_LINE = re.compile(r"\] epoch \d+/(\d+) train")
EARLY_STOP = re.compile(r"early stop at epoch (\d+)")
KEY_LINE = re.compile(r"TEST acc|\] lr [0-9.e-]+:|chosen learning rate|Traceback|Error|already done|FP32 acc|round \d")


# ----------------------------------------------------------------------------- jobs
@dataclass
class Job:
    block: str
    tag: str
    model: str
    flags: list
    seeds: list

    @property
    def out(self):
        return RUNS / self.tag

    @property
    def log(self):
        return f"{self.block}__{self.tag}"

    def missing_seeds(self):
        return [s for s in self.seeds if not (self.out / f"seed{s}.json").exists()]

    def is_done(self):
        return not self.missing_seeds()

    def epochs(self):
        """Expected epochs (progress bar): open learning-rate trials + missing seeds (the first seed is a trial)."""
        miss = self.missing_seeds()
        from baselines import LR_GRID
        grid = LR_GRID[self.model]
        if len(grid) > 1 and self.seeds[0] in miss:
            f = self.out / "lr_search.json"
            done = len(json.loads(f.read_text())) if f.exists() else 0
            return (len(grid) - done + len(miss) - 1) * EPOCHS
        return len(miss) * (THERMALNET_EPOCHS if self.model == "thermalnet" else EPOCHS)

    def args(self):
        return ["train.py", "--model", self.model, "--tag", self.tag, *self.flags, "--seeds", *map(str, self.seeds)]


def block_jobs(block):
    return [Job(b, t, m, f, s) for b, t, m, f, s in P.runs() if b == block]


def all_jobs():
    return [Job(*r) for r in P.runs()]


# ----------------------------------------------------------------------------- running scripts
def training_processes():
    """Other training processes (this pipeline or the earlier one) that would share the GPU."""
    names = {"train.py", "train_exp.py", "run_final_pipeline.py", "resume_backbone.py", "run_scratch.py"}
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = p.info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if any(Path(c).name in names for c in cl[1:3]):
            out.append(cl)
    return out


def kill_tree(pid):
    """Stop a process and all its children (on Windows the venv python.exe launcher starts the real interpreter)."""
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return 0
    procs = root.children(recursive=True) + [root]
    for q in procs:
        try:
            q.terminate()
        except psutil.NoSuchProcess:
            pass
    gone, alive = psutil.wait_procs(procs, timeout=10)
    for q in alive:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass
    return len(procs)


def stop_training():
    """Stop every training process left running (e.g. after an interrupted notebook cell). Finished seeds are kept;
    the seed that was running is trained again from the start by the next run of its block."""
    killed = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = p.info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if any(Path(c).name == "train.py" for c in cl[1:3]):
            killed.append(" ".join(cl[1:])[:120])
            kill_tree(p.info["pid"])
    if killed:
        print(f"stopped {len(killed)} training process(es):")
        for k in dict.fromkeys(killed):
            print("   ", k)
    else:
        print("no training process is running")


def run(args, log, bars=(), env=None, show_all=False, label=None):
    """Run one script; epoch lines advance the bars, result lines are printed, everything goes to the log."""
    full = [PY, "-u", *map(str, args)]
    e = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", **(env or {}))
    tag = f"[{label}] " if label else ""
    adv, run_epochs = 0, EPOCHS
    with open(LOGS / f"{log}.log", "a", encoding="utf-8") as lf:
        lf.write(f"\n== {time.ctime()}  {' '.join(full)}\n")
        p = subprocess.Popen(full, cwd=str(WD / "src"), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        try:
            adv, run_epochs = _follow(p, lf, bars, show_all, tag, adv, run_epochs)
        except BaseException:                    # cell interrupted (or any error): never leave the job running alone
            kill_tree(p.pid)
            lf.write(f"== {time.ctime()}  stopped (interrupted); finished seeds are kept\n")
            tqdm.write(f"{tag}stopped: the training process was ended with the cell. Finished seeds are kept; "
                       "run the block again to continue.")
            raise
        p.wait()
    if p.returncode:
        raise RuntimeError(f"{tag}{Path(str(args[0])).name} exited with {p.returncode}; see {LOGS / (log + '.log')}")
    return adv


def _follow(p, lf, bars, show_all, tag, adv, run_epochs):
    """Read the job's output line by line: log everything, advance the bars, print the result lines."""
    for line in p.stdout:
        lf.write(line)
        lf.flush()
        line = line.rstrip()
        if not line or NOISE.search(line):
            continue
        m_ep = EPOCH_LINE.search(line)
        if m_ep:
            run_epochs = int(m_ep.group(1))
            adv += 1
            for b in bars:
                b.update(1)
            if bars:
                bars[-1].set_postfix_str(line.split("] ", 1)[-1][:60], refresh=False)
            continue
        m = EARLY_STOP.search(line)
        if m:
            k = max(0, run_epochs - int(m.group(1)))
            adv += k
            for b in bars:
                b.update(k)
        if show_all or KEY_LINE.search(line):
            tqdm.write(tag + line)
    return adv, run_epochs


def _tag_of(cmdline):
    """--tag value of a train.py command line (None if absent)."""
    return cmdline[cmdline.index("--tag") + 1] if "--tag" in cmdline[:-1] else None


def wait_for_leftovers(poll=30, stall_minutes=30):
    """Wait until training jobs left running by an interrupted cell have finished; report their finished seeds."""
    tags = sorted({t for cl in training_processes() if (t := _tag_of(cl))})
    print(f"A training job of this block is still running from an earlier (interrupted) run: {', '.join(tags)}.\n"
          "Waiting for it to finish (its seeds are kept), then this block continues with the remaining jobs.\n"
          "To stop it instead: interrupt this cell, run  E.stop_training(), and run the block again.")
    seen = {t: len(list((RUNS / t).glob("seed*.json"))) for t in tags}
    last_change, t0 = time.time(), time.time()
    while training_processes():
        time.sleep(poll)
        now = {t: len(list((RUNS / t).glob("seed*.json"))) for t in tags}
        if now != seen:
            seen, last_change = now, time.time()
            tqdm.write(f"  {time.strftime('%H:%M')}  finished seeds: "
                       + ", ".join(f"{t} {n}" for t, n in now.items()))
        elif time.time() - last_change > stall_minutes * 60:
            tqdm.write(f"  no new seed for {stall_minutes} min: the job may be stuck. Interrupt this cell, run "
                       "E.stop_training(), and run the block again.")
            last_change = time.time()
    print(f"the earlier job has ended ({(time.time() - t0) / 60:.0f} min waited); continuing")


def schedule(jobs):
    """Train the unfinished jobs one after another. Returns the labels that failed."""
    pending = [j for j in jobs if not j.is_done()]
    if not pending:
        print("all these training runs are already done")
        return []
    other = training_processes()
    if other and {_tag_of(cl) for cl in other} <= {j.tag for j in jobs}:
        # a job of this same block is still running (left by an interrupted cell): wait for it, keep its seeds
        wait_for_leftovers()
        pending = [j for j in jobs if not j.is_done()]
        if not pending:
            print("all these training runs are already done")
            return []
        other = training_processes()
    if other:
        print(f"{len(other)} other training process(es) are using the GPU, e.g.:")
        for cl in other[:3]:
            print("   ", " ".join(cl[1:])[:140])
        print("Only one training job may use the GPU at a time. If this is a job left running by an interrupted cell,\n"
              "run  E.stop_training()  (finished seeds are kept), then run this block again.")
        return [j.tag for j in pending]
    total = sum(j.epochs() for j in pending)
    print(f"{len(pending)} training job(s), one at a time, about {total} epochs. Logs: {LOGS}")
    overall = tqdm(total=total, desc="ALL TRAINING", unit="ep", position=0, dynamic_ncols=True)
    failed, finished = [], []
    for i, j in enumerate(pending):
        STATUS.write_text(json.dumps({"time": time.ctime(), "running": j.tag, "finished": finished, "failed": failed,
                                      "pending": [q.tag for q in pending[i + 1:]]}, indent=1), encoding="utf-8")
        expected = j.epochs()
        bar = tqdm(total=expected, desc=f"{j.tag[:30]:30s}", unit="ep", position=1, leave=False, dynamic_ncols=True)
        try:
            adv = run(j.args(), j.log, bars=(overall, bar), label=j.tag)
            overall.update(max(0, expected - adv))
            tqdm.write(f"DONE   {j.tag}  ({time.strftime('%H:%M')})")
            finished.append(j.tag)
        except Exception as err:  # noqa: BLE001
            tqdm.write(f"FAILED {j.tag}: {err}")
            failed.append(j.tag)
        finally:
            bar.close()
    overall.close()
    STATUS.write_text(json.dumps({"time": time.ctime(), "running": None, "finished": finished, "failed": failed,
                                  "pending": []}, indent=1), encoding="utf-8")
    print(f"\ntraining finished: {len(finished)} done, {len(failed)} failed {failed if failed else ''}")
    return failed


# ----------------------------------------------------------------------------- scoring
POST = [  # (log, label, args)
    ("block15_latency", "CPU latency of the Table I models", ["perf.py", "latency"]),
    ("block16_int8", "INT8 quantization of ThermalNet", ["perf.py", "int8"]),
    ("block17_scores", "scores, Welch tests, tables", ["score.py"]),
    ("block18_figures", "figures", ["figures.py"]),
]


def steps(step_list, desc="post-processing"):
    with tqdm(total=len(step_list), desc=desc, unit="step", dynamic_ncols=True) as bar:
        for log, label, args in step_list:
            bar.set_postfix_str(label)
            tqdm.write(f"--- {log}: {label}")
            run(args, log, show_all=True)
            bar.update(1)


def post(which=None):
    steps([s for s in POST if which is None or s[0] in which])


# ----------------------------------------------------------------------------- status
def summary(tags):
    """Mean test accuracy / RMSE over the finished seeds of each tag."""
    for tag in tags:
        fs = sorted((RUNS / tag).glob("seed*.json"))
        if not fs:
            print(f"  {tag:30s} not run yet")
            continue
        d = [json.loads(f.read_text()) for f in fs]
        n = len(d)
        line = (f"  {tag:30s} {n} seed(s)  acc {sum(100 * x['test']['accuracy'] for x in d) / n:6.2f}  "
                f"RMSE {sum(x['test']['rmse'] for x in d) / n:.3f}  IoU {100 * sum(x['test']['mean_iou'] for x in d) / n:.1f}")
        inf = [100 * x["inference"]["accuracy"] for x in d if x.get("inference")]
        if inf:
            line += f"  | inference acc {sum(inf) / len(inf):.2f}"
        print(line)


def status():
    data = WD / "data"
    need = ["frames_labels.csv.gz", "inference_labels.csv.gz", "inference_frames.npz"]
    ok = all((data / n).exists() for n in need) and any(data.glob("frames_part*.npz"))
    print("dataset:", "ready" if ok else "MISSING (see data/README.md)")
    for b in P.TRAIN_BLOCKS:
        js = block_jobs(b)
        seeds = sum(len(j.seeds) for j in js)
        done = sum(len(j.seeds) - len(j.missing_seeds()) for j in js)
        print(f"{b:24s} {sum(j.is_done() for j in js):3d}/{len(js)} runs done ({done}/{seeds} seeds)")
    for log, label, _ in POST:
        f = {"block15_latency": RES / "latency.json", "block16_int8": RES / "quant.json",
             "block17_scores": RES / "summary.json", "block18_figures": RES / "figures" / "fig_efficiency.pdf"}[log]
        print(f"{log:24s} {'done' if f.exists() else 'missing'}  ({label})")
    if STATUS.exists():
        s = json.loads(STATUS.read_text())
        print(f"last scheduler update {s['time']}: running {s['running']}, failed {s['failed']}")
    print(f"training processes running now: {len(training_processes())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "train", "block", "post", "all"])
    ap.add_argument("blocks", nargs="*")
    a = ap.parse_args()
    if a.command == "status":
        status()
    elif a.command == "train":
        schedule(all_jobs())
    elif a.command == "block":
        schedule([j for b in a.blocks for j in block_jobs(b)])
    elif a.command == "post":
        post()
    elif a.command == "all":
        failed = schedule(all_jobs())
        if failed:
            print("post-processing not started because training runs failed:", failed)
            sys.exit(1)
        post()


if __name__ == "__main__":
    main()
