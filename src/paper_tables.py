"""LaTeX table bodies for the paper, from results/summary.json and results/paper_numbers.json (run score.py and
paper_numbers.py first). Writes results/tables/tab_*.tex; each file ends with \\bottomrule. The paper's copies,
with footnote marks a/b in place of *, are results/paper_tables/rouf.t1-t3.tex.

  tab_main.tex      Table I: 12 models + 3 scratch backbones; bold = best mean of the 12 Table I models
  tab_ablation.tex  Table II: hard and slot-agnostic accuracy and RMSE; * = p < 0.05 against the reference
  tab_holdout.tex   Table III: held-out recordings, plain and final recipe
"""
import json
from pathlib import Path

import plan as P

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RES = WD / "results"
PAPER = RES                                               # tables are written to results/tables/
TAB = PAPER / "tables"
NAMES = {"thermalnet": "ThermalNet (ours)", "vgg16": "VGG16", "vgg19": "VGG19", "mobilenet_v2": "MobileNetV2",
         "mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0", "rexnet_100": "ReXNet-1.0",
         "resnet18": "ResNet18", "shufflenet_v2_x1_0": "ShuffleNetV2", "yolov8n": "YOLOv8n", "yolo11n": "YOLO11n",
         "yolo26n": "YOLO26n"}


def pm(d, nd):
    return f"{d['mean']:.{nd}f}$\\pm${d['sd']:.{nd}f}"


def main_table(S):
    cols = [("accuracy", 2, True), ("posture_macro_f1", 1, True), ("det_f1", 1, True), ("rmse", 2, False),
            ("agn_rmse", 2, False), ("mean_iou", 1, True)]
    t1 = S["table1"]
    # Latency column: the single-thread CPU timings used in the paper (results/latency_table1.json). results/latency.json
    # was measured again after the paper's Table I and Fig. 4 were made and differs by up to 0.4 ms.
    lat = json.loads((RES / "latency_table1.json").read_text())
    for m in P.TABLE1:
        t1[m]["latency_ms"] = lat[m]
    best = {}
    for k, nd, hi in cols:
        vals = {m: round(t1[m]["test"][k]["mean"], nd) for m in P.TABLE1}
        best[k] = max(vals.values()) if hi else min(vals.values())
    cost_best = {"p": min(t1[m]["parameters"] for m in P.TABLE1), "g": min(t1[m]["gflops"] for m in P.TABLE1),
                 "l": min(t1[m]["latency_ms"] for m in P.TABLE1)}

    def row(name, r, lat, bold=True):
        p, g = r["parameters"] / 1e6, r["gflops"]
        cells = [name, f"\\textbf{{{p:.2f}}}" if bold and r["parameters"] == cost_best["p"] else f"{p:.2f}",
                 f"\\textbf{{{g:.3f}}}" if bold and g == cost_best["g"] else f"{g:.3f}",
                 f"\\textbf{{{lat:.1f}}}" if bold and lat == cost_best["l"] else f"{lat:.1f}"]
        for k, nd, _ in cols:
            s = pm(r["test"][k], nd)
            if bold and round(r["test"][k]["mean"], nd) == best[k]:
                s = "\\textbf{" + s.replace("$\\pm$", "}$\\pm$", 1)
            cells.append(s)
        return " & ".join(cells) + " \\\\"

    L = [row(NAMES["thermalnet"], t1["thermalnet"], t1["thermalnet"]["latency_ms"]), "\\midrule"]
    L += [row(NAMES[m], t1[m], t1[m]["latency_ms"]) for m in P.VGG + P.COMPACT]
    L += ["\\midrule"] + [row(NAMES[m], t1[m], t1[m]["latency_ms"]) for m in P.YOLO]
    L += ["\\midrule"] + [row(NAMES[m] + " (scratch)", S["scratch"][m], t1[m]["latency_ms"], bold=False)
                          for m in P.SCRATCH]
    return "\n".join(L + ["\\bottomrule"]) + "\n"


def ablation_table(N):
    order = ["thermalnet"] + [t for t, _, _ in P.ABLATIONS] + ["slot_free", "room_balanced"]
    labels = {"thermalnet": "ThermalNet (ref.)", "ablation_no_smooth": "No slot smoothing",
              "ablation_no_median": "No median subtr.", "ablation_no_aug": "No shift, no noise",
              "ablation_no_mirror": "No mirror", "ablation_no_gain": "No contrast gain",
              "ablation_no_mirror_gain": "No mirror, no gain", "ablation_no_dw": "Standard 3$\\times$3 conv.",
              "ablation_no_fusion": "No multi-scale fusion", "ablation_no_se": "No squeeze-exc.",
              "ablation_no_coords": "No coordinate maps", "slot_free": "Order-inv. loss$^\\ddagger$",
              "room_balanced": "Room-balanced"}
    L = []
    for tag in order:
        r = N["ablation"][tag]
        cells = [labels[tag]]
        for k, nd in (("accuracy", 2), ("agn_accuracy", 2), ("rmse", 2), ("agn_rmse", 2)):
            s = pm(r[k], nd)
            if r[k].get("p") is not None and r[k]["p"] < 0.05:
                s += "$^{*}$"
            cells.append(s)
        L.append(" & ".join(cells) + " \\\\")
        if tag in ("thermalnet", "ablation_no_mirror_gain", "ablation_no_coords"):
            L.append("\\midrule")
    return "\n".join(L + ["\\bottomrule"]) + "\n"


def holdout_table(S):
    groups = [("dual_loc1", "Two people, loc.~1"), ("dual_loc2", "Two people, loc.~2"),
              ("single_new", "One person, N/S"), ("single_old", "One person, E/W/C")]
    L = []
    for i, (g, lab) in enumerate(groups):
        for j, (v, vl) in enumerate((("plain", "Plain"), ("final", "Final"))):
            te = S["holdout"][g][v]["test"]
            first = f"\\multirow{{2}}{{*}}{{{lab}}}" if j == 0 else ""
            L.append(" & ".join([first, vl, pm(te["accuracy"], 1), pm(te["posture_macro_f1"], 1),
                                 pm(te["det_f1"], 1), pm(te["rmse"], 2)]) + " \\\\")
        if i < len(groups) - 1:
            L.append("\\midrule")
    return "\n".join(L + ["\\bottomrule"]) + "\n"


def main():
    S = json.loads((RES / "summary.json").read_text())
    N = json.loads((RES / "paper_numbers.json").read_text())
    TAB.mkdir(parents=True, exist_ok=True)
    for name, body in (("tab_main", main_table(S)), ("tab_ablation", ablation_table(N)),
                       ("tab_holdout", holdout_table(S))):
        (TAB / f"{name}.tex").write_text(body, encoding="utf-8")
        print("wrote", TAB / f"{name}.tex")


if __name__ == "__main__":
    main()
