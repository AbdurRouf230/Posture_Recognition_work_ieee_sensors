"""Paper figures from results/summary.json (run score.py and perf.py latency first). Vector PDF + 400 dpi PNG in
results/figures/.

  fig_efficiency   accuracy and box RMSE against CPU latency (log axis), one marker per Table I model, SD bars
  fig_midline      share of the squared box error that comes from the midline frames, per Table I model
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plan as P  # noqa: E402
from baselines import DISPLAY  # noqa: E402

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RES = WD / "results"
OUT = RES / "figures"
# Paul Tol "bright" (colour-blind safe), fixed order by model family
COLOR = {"thermalnet": "#CC3311", "backbone": "#0077BB", "yolo": "#009988", "vgg": "#8C8C8C"}
MARKER = {"thermalnet": "*", "backbone": "o", "yolo": "s", "vgg": "D"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def family(m):
    return "thermalnet" if m == "thermalnet" else "yolo" if m in P.YOLO else "vgg" if m in P.VGG else "backbone"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def efficiency(S):
    rows = [(m, r) for m, r in S["table1"].items() if not r.get("missing") and r.get("latency_ms")]
    if not rows:
        print("fig_efficiency: no models with latency yet (run perf.py latency)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4))
    for ax, key, label in ((axes[0], "accuracy", "Per-half accuracy (%)"), (axes[1], "rmse", "Box RMSE (pixels)")):
        for m, r in rows:
            v = r["test"][key]
            f = family(m)
            ax.errorbar(r["latency_ms"], v["mean"], yerr=v["sd"], fmt=MARKER[f], color=COLOR[f],
                        ms=9 if f == "thermalnet" else 5, mec="white", mew=0.5, elinewidth=0.6, capsize=1.5)
            ax.annotate(DISPLAY[m].replace(" (ours)", ""), (r["latency_ms"], v["mean"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=6.5)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100, 200)
                       if min(r["latency_ms"] for _, r in rows) / 1.5 <= t <= max(r["latency_ms"] for _, r in rows) * 1.5])
        ax.set_xlabel("CPU latency, one thread (ms)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25, linewidth=0.4)
    handles = [plt.Line2D([], [], marker=MARKER[f], color=COLOR[f], ls="", ms=6, label=lab) for f, lab in
               (("thermalnet", "ThermalNet"), ("backbone", "ImageNet backbones"), ("vgg", "VGG"), ("yolo", "YOLO"))]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig_efficiency")


def midline(S):
    rows = [(m, r) for m, r in S["table1"].items() if not r.get("missing") and "midline_sq_share" in r["test"]]
    if not rows:
        print("fig_midline: no finished runs")
        return
    rows.sort(key=lambda x: x[1]["test"]["midline_sq_share"]["mean"])
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    y = range(len(rows))
    ax.barh(list(y), [r["test"]["midline_sq_share"]["mean"] for _, r in rows],
            xerr=[r["test"]["midline_sq_share"]["sd"] for _, r in rows], height=0.6,
            color=[COLOR[family(m)] for m, _ in rows], error_kw={"elinewidth": 0.6, "capsize": 1.5})
    ax.set_yticks(list(y), [DISPLAY[m].replace(" (ours)", "") for m, _ in rows])
    ax.set_xlabel("Share of squared box error from midline frames (%)")
    ax.grid(axis="x", alpha=0.25, linewidth=0.4)
    fig.tight_layout()
    save(fig, "fig_midline")


def main():
    f = RES / "summary.json"
    if not f.exists():
        print("results/summary.json missing: run score.py first")
        return
    S = json.loads(f.read_text())
    efficiency(S)
    midline(S)


if __name__ == "__main__":
    main()
