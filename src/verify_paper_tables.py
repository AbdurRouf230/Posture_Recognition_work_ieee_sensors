"""Check that the paper's Tables I-IV follow from the stored results of this repository.

Tables I-III: compares every number of results/tables/tab_{main,ablation,holdout}.tex (written by paper_tables.py from
results/summary.json and results/paper_numbers.json) with the paper's copies in results/paper_tables/rouf.t1-t3.tex.
Only the numbers are compared; the paper's copies mark p < 0.05 with a footnote letter instead of *.
Table IV: rebuilds every number from runs/thermalnet, results/quant.json, results/latency_table1.json and esp32/results
and compares it with results/paper_tables/rouf.t4.tex.

usage (from src/):  python score.py && python paper_numbers.py && python paper_tables.py && python verify_paper_tables.py
       or, with the stored results only:  python paper_tables.py && python verify_paper_tables.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ESP = ROOT / "esp32" / "results"
# words in the row labels that contain digits (model names, 3x3, loc. 1) are removed before the numbers are read
LABELS = r"\\multirow\{2\}\{\*\}|\\mathrm\{[ab]\}|3\$\\times\$3|loc\.~[12]|YOLO(v8|11|26)n|V[23]|B0|-1\.0|VGG1[69]|ResNet18|32-bit|8-bit|ESP32-S3"


def numbers(text):
    return re.findall(r"\d[\d,]*\.?\d*", re.sub(LABELS, "", text))


def table4():
    """Rows of Table IV from the stored results (seeds 7-9)."""
    seeds = (7, 8, 9)
    tn = [json.loads((ROOT / "runs" / "thermalnet" / f"seed{s}.json").read_text())["test"] for s in seeds]
    dev = [json.loads((ESP / "test" / f"seed{s}" / "summary.json").read_text()) for s in seeds]
    pcl = [json.loads((ESP / f"pc_latency_seed{s}.json").read_text()) for s in seeds]
    quant = json.loads((RES / "quant.json").read_text())
    lat = json.loads((RES / "latency_table1.json").read_text())
    power = next(ESP.glob("power_readings_*.json"))
    energy = json.loads(power.read_text())["energy_per_frame_mj"]

    def pm(vals, scale, nd):
        v = np.array(vals, dtype=float) * scale
        return f"{v.mean():.{nd}f}$\\pm${v.std(ddof=1):.{nd}f}"

    def scores(ms):
        return (pm([m["accuracy"] for m in ms], 100, 2), pm([m["det_f1"] for m in ms], 100, 1),
                pm([m["rmse"] for m in ms], 1, 2))

    fp32_kb = f"{round(quant['7']['fp32_bytes'] / 1e3, -1):,.0f}"          # 1,025,879 B, given to three digits
    int8_kb = f"{np.mean([d['model_bytes'] for d in dev]) / 1e3:.0f}"
    board_ms = f"{np.mean([d['on_board_us']['median'] for d in dev]) / 1e3:.1f}"
    int8_pc_ms = f"{np.mean([p['models']['int8_tflite']['median_of_round_medians_ms'] for p in pcl]):.2f}"
    dev_scores = scores([d["device_metrics"] for d in dev])
    pc8_scores = scores([d["pc_int8_metrics"] for d in dev])
    same = all(d["agreement_with_pc_int8"]["halves_same_decision"] == 1.0 for d in dev)
    print(f"board and PC INT8 make the same decision in every image half: {same}")
    rows = [
        ["32-bit, PC", fp32_kb, f"{lat['thermalnet']:.1f}", "--", *scores(tn)],
        ["8-bit, PC", int8_kb, int8_pc_ms, "--", *pc8_scores],
        ["8-bit, ESP32-S3", int8_kb, board_ms, f"{energy[0]:.0f}--{energy[1]:.0f}", *dev_scores],
    ]
    return "\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n"


def main():
    ok = True
    for n, name in ((1, "tab_main"), (2, "tab_ablation"), (3, "tab_holdout")):
        new = RES / "tables" / f"{name}.tex"
        if not new.exists():
            sys.exit(f"{new} is missing: run paper_tables.py first")
        a = numbers((RES / "paper_tables" / f"rouf.t{n}.tex").read_text())
        b = numbers(new.read_text())
        same = a == b
        ok &= same
        print(f"Table {'I' * n}: {len(a)} numbers, {'identical' if same else 'DIFFERENT'}")
        if not same:
            print("   ", [x for x in zip(a, b) if x[0] != x[1]][:10])
    a = numbers((RES / "paper_tables" / "rouf.t4.tex").read_text())
    b = numbers(table4())
    same = a == b
    ok &= same
    print(f"Table IV: {len(a)} numbers, {'identical' if same else 'DIFFERENT'}")
    if not same:
        print("   paper:", a, "\n   rebuilt:", b)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
