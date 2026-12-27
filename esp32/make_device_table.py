"""On-device results table, only from files bench_esp32.py wrote (nothing typed by hand).

    python make_device_table.py              # real board runs: results/<set>/seed<N>/summary.json
    python make_device_table.py --simulated  # demo from results/simulated/ (PC stand-in, NOT board numbers)

Writes results/device_table.md and results/tab_device.tex (table rows ending with \\bottomrule), or
results/simulated/device_table_DEMO.md. A frame set appears only when all three seeds ran on all its frames.
Mean +- SD over seeds 7, 8, 9.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (7, 8, 9)
SETS = [("test", "Test set (time split)"), ("inference", "Inference set (room B, checked)")]


def ms(v, d, f=1.0):
    v = np.asarray(v, float) * f
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}", f"{v.mean():.{d}f}$\\pm${v.std(ddof=1):.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulated", action="store_true")
    a = ap.parse_args()
    root = HERE / "results" / ("simulated" if a.simulated else "")
    md = ["| Frame set | Frames | Model (kB) | Arena RAM (kB) | Preproc. (ms) | Inference (ms) | On-board total (ms) | "
          "Throughput (frames/s) | Accuracy (%) | Count acc. (%) | Posture F1 (%) | Det. F1 (%) | RMSE (px) | "
          "IoU (%) | PC INT8 acc. (%) | Agreement (%) |", "|" + "---|" * 16]
    tex = []
    for key, label in SETS:
        files = [root / key / f"seed{s}" / "summary.json" for s in SEEDS]
        if not all(f.exists() for f in files):
            print(f"{label}: missing {[str(f.parent.name) for f in files if not f.exists()]}, row skipped")
            continue
        S = [json.loads(f.read_text()) for f in files]
        if not all(s["frames"] == s["frames_in_set"] and s["simulated"] == a.simulated for s in S):
            print(f"{label}: not all runs are complete {'simulated' if a.simulated else 'board'} runs, row skipped")
            continue
        g = lambda f: [f(s) for s in S]
        kb = np.mean([s["model_bytes"] for s in S]) / 1000
        ram = np.mean(g(lambda s: s["arena_used_bytes"])) / 1000
        pre = ms(g(lambda s: s["preprocess_us"]["median"]), 2, 1e-3)
        inf = ms(g(lambda s: s["invoke_us"]["median"]), 1, 1e-3)
        tot = ms(g(lambda s: s["on_board_us"]["median"]), 1, 1e-3)
        fps = ms(g(lambda s: 1e6 / s["on_board_us"]["median"]), 1)
        dm = lambda k, d, f=100: ms(g(lambda s: s["device_metrics"][k]), d, f)
        acc, cnt, pf1, df1, iou = dm("accuracy", 2), dm("count_accuracy", 2), dm("posture_macro_f1", 1), \
            dm("det_f1", 1), dm("mean_iou", 1)
        rmse = dm("rmse", 2, 1)
        pc = ms(g(lambda s: s["pc_int8_metrics"]["accuracy"]), 2, 100)
        agr = np.mean(g(lambda s: s["agreement_with_pc_int8"]["halves_same_decision"])) * 100
        cells = [pre, inf, tot, fps, acc, cnt, pf1, df1, rmse, iou, pc]
        md.append(f"| {label} | {S[0]['frames']:,} | {kb:.0f} | {ram:.0f} | " + " | ".join(c[0] for c in cells)
                  + f" | {agr:.2f} |")
        tex.append(f"{label} & {S[0]['frames']:,} & {kb:.0f} & {ram:.0f} & " + " & ".join(c[1] for c in cells)
                   + f" & {agr:.2f} \\\\")
    tex.append("\\bottomrule")
    if a.simulated:
        md.insert(0, "**DEMO ONLY: simulated on the PC (TFLite INT8). Latency and RAM are NOT board numbers.**\n")
        (root / "device_table_DEMO.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    else:
        (root / "device_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (root / "tab_device.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
