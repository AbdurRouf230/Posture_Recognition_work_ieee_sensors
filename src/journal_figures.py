"""Figures 2 to 5 and the graphical abstract of the paper, in the IEEE Sensors Journal format. Data: results/summary.json,
results/paper_numbers.json, results/latency_table1.json, runs/thermalnet and esp32/results (no training needed).

  rouf2                   example frames with annotated boxes (two columns, 7.16 in)
  rouf3                   slot ambiguity at the image midline (one column, 3.5 in)
  rouf4                   accuracy and box RMSE against CPU latency (one column)
  rouf5                   box error at the slot boundary (one column)
  fig_graphical_abstract  graphical abstract (3 in)
Figure 1 is figures_src/rouf1.tex (xelatex, needs Times New Roman).

Rules applied: file names rouf<n>.pdf; Times New Roman, 8 pt, embedded; (a), (b) centred below each panel; axis labels in
words with units in parentheses; every colour doubled by a marker, a line style, or a hatch; images at 600 dpi.
latency_table1.json holds the latencies of Table I at full precision, read back from the vector Fig. 4 of the Result Paper
(results/latency.json was measured again later and differs by up to 0.3 ms).

usage: python journal_figures.py [output folder]      (default: results/figures)
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
WD = HERE.parent                                          # repository root
sys.path.insert(0, str(WD))
import data as D  # noqa: E402
import plan as P  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else WD / "results" / "figures"
RED, BLUE, GREEN = "#CC3311", "#0077BB", "#009E73"      # checked: colour-blind safe, at least 3:1 on white
GREY, DARK, LIGHT, CYAN = "#8C8C8C", "#222222", "#D9D9D9", "#33BBEE"
FS = 8
SHORT = {"thermalnet": "ThermalNet", "vgg16": "VGG16", "vgg19": "VGG19", "mobilenet_v2": "MNv2",
         "mobilenet_v3_small": "MNv3-S", "efficientnet_b0": "EffNet-B0", "rexnet_100": "ReXNet",
         "resnet18": "ResNet18", "shufflenet_v2_x1_0": "ShuffleNet", "yolov8n": "YOLOv8n", "yolo11n": "YOLO11n",
         "yolo26n": "YOLO26n"}
COLOR = {"thermalnet": RED, "backbone": BLUE, "yolo": GREEN}
MARKER = {"thermalnet": "*", "backbone": "o", "yolo": "s"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.edgecolor": DARK,
    "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "text.color": DARK, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.dpi": 600, "image.interpolation": "nearest", "hatch.linewidth": 0.5})


def family(m):
    return "thermalnet" if m == "thermalnet" else "yolo" if m in P.YOLO else "backbone"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def below(fig, ax, text, y):
    """Panel label centred below the panel (y in figure fraction)."""
    p = ax.get_position()
    fig.text((p.x0 + p.x1) / 2, y, text, ha="center", va="baseline", fontsize=FS)


def centres(b):
    left = b[:, 2] > b[:, 0]
    box = np.where(left[:, None], b[:, :4], b[:, 4:])
    return (box[:, 0] + box[:, 2]) / 2, left


# ------------------------------------------------------------------------------------------------ Fig. 2
PANELS = [("No person", "Empty_Room_No_Person", "Empty room", None),
          ("Single_Person_New", "Single_Person_Standing_South", "Single, standing", None),
          ("Single_Person_New", "Single_Person_Sitting_North", "Single, sitting", None),
          ("Single_Person_New", "Single_Person_Lying_South", "Single, lying", None),
          ("Dual_Person", "Multi_Person_Location_1_Person_A_Standing_Person_B_Sitting", "Dual, standing | sitting", None),
          ("Dual_Person", "Multi_Person_Location_2_Person_A_Sitting_Person_B_Lying", "Dual, sitting | lying", None),
          ("Dual_Person", "Multi_Person_Location_1_Person_A_Lying_Person_B_Lying", "Dual, lying | lying", None),
          ("Single_Person_Old", "Single_Person_Standing_Center", "Single, on the midline", "midline")]


def example_rows(table):
    rows = []
    for group, scene, _, mode in PANELS:
        part = table[(table.group == group) & (table.scene == scene) & (table.room == "A")]
        part = part.sort_values("frame_number", key=lambda s: s.astype(int))
        if mode == "midline":
            c, _ = centres(part[D.BOX_COLUMNS].to_numpy(float))
            part = part.iloc[np.where(np.abs(c - 16) <= 0.5)[0]]
        rows.append(part.iloc[len(part) // 2])
    return rows


def rouf2(table):
    rows = example_rows(table)
    fig = plt.figure(figsize=(7.16, 2.80))
    w, gap, h = 0.2038, 0.0255, 0.2038 * 7.16 * 0.75 / 2.80
    for k, (row, (_, _, title, mode)) in enumerate(zip(rows, PANELS)):
        frame = row[D.PIXEL_COLUMNS].to_numpy(float).reshape(24, 32)
        ax = fig.add_axes([0.0235 + (k % 4) * (w + gap), 0.5917 - (k // 4) * 0.4749, w, h])
        im = ax.imshow(frame - np.median(frame), cmap="inferno", vmin=-2, vmax=5, extent=(0, 32, 24, 0), rasterized=True)
        b = row[D.BOX_COLUMNS].to_numpy(float)
        for off, ls in ((0, "-"), (4, "--")):
            x0, y0, x1, y1 = b[off:off + 4]
            if x1 > x0:
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=CYAN, lw=1.1, ls=ls))
        if mode == "midline":
            ax.axvline(16, color="white", lw=0.8, ls=":")
        ax.set_xticks([0, 16, 32], [] if k < 4 else None)
        ax.set_yticks([0, 12, 24], [] if k % 4 else None)
        if k >= 4:                                  # keep 32 of one panel and 0 of the next apart
            ax.get_xticklabels()[0].set_ha("left"); ax.get_xticklabels()[-1].set_ha("right")
        ax.tick_params(length=1.8, pad=1)
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        ax.set_xlabel(f"({chr(97 + k)}) {title}", labelpad=2)
    cax = fig.add_axes([0.931, 0.1168, 0.012, 0.8658])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Temperature above frame median (°C)")
    cb.ax.tick_params(length=2)
    cb.outline.set_linewidth(0.4)
    save(fig, "rouf2")
    return [r["sample_id"] for r in rows]


# ------------------------------------------------------------------------------------------------ Fig. 3
def rouf3(table):
    tr, va, te = D.split_ids(table)
    single = table[table.class_name == "Single Person"]
    fig = plt.figure(figsize=(3.5, 1.72))
    ax = fig.add_axes([0.110, 0.2758, 0.375, 0.7026])
    bins, stats = np.arange(0, 32.5, 1.0), {}
    for ids, name, color, ls, lw in ((tr, "Train", BLUE, "-", 0.8), (va, "Validation", GREEN, (0, (3, 1.2)), 1.0),
                                     (te, "Test", RED, "-", 1.7)):
        c, _ = centres(single[single.sample_id.isin(ids)][D.BOX_COLUMNS].to_numpy(float))
        h, _ = np.histogram(c, bins=bins)
        ax.step(bins[:-1], h / h.sum() * 100, where="post", color=color, ls=ls, lw=lw, label=name,
                zorder=2 if name == "Test" else 3)
        stats[name] = {"single": len(c), "midline": int((np.abs(c - 16) <= 1.5).sum())}
    ax.axvspan(14.5, 17.5, color=LIGHT, zorder=0, lw=0)
    ax.axvline(16, color=DARK, lw=0.6, ls=":")
    ax.set_xlim(0, 32); ax.set_xticks([0, 8, 16, 24, 32]); ax.set_ylim(0, 25)
    ax.set_xlabel("Box centre $x$ (pixels)"); ax.set_ylabel("Single-person frames (%)")
    ax.legend(loc="upper right", handlelength=1.5, borderaxespad=0.0, handletextpad=0.3, labelspacing=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    below(fig, ax, "(a)", 0.0238)

    ax = fig.add_axes([0.615, 0.2758, 0.375, 0.7026])
    part = single[(single.scene == "Single_Person_Standing_Center") & (single.room == "A")]
    part = part.sort_values("frame_number", key=lambda s: s.astype(int))
    c, left = centres(part[D.BOX_COLUMNS].to_numpy(float))
    idx = np.arange(len(part))
    start = int(len(part) * 0.70) + int(len(part) * 0.10)
    ax.axvspan(start, len(part), color=LIGHT, lw=0, zorder=0)
    ax.text((start + len(part)) / 2, 21.35, "Test", ha="center")
    ax.axhline(16, color=DARK, lw=0.6, ls=":")
    ax.plot(idx, c, color=GREY, lw=0.5, zorder=1)
    ax.scatter(idx[left], c[left], s=6, marker="o", color=BLUE, label="Left", zorder=2, lw=0)
    ax.scatter(idx[~left], c[~left], s=8, marker="^", color="#EE7733", label="Right", zorder=2, lw=0)
    stats["timeline"] = {"frames": len(part), "flips": int((left[1:] != left[:-1]).sum())}
    ax.set_ylim(12, 22.2); ax.set_xlim(0, len(part)); ax.set_xticks([0, 25, 50, 75])
    ax.set_yticks([12, 14, 16, 18, 20, 22])
    ax.set_xlabel("Frame index"); ax.set_ylabel("Box centre $x$ (pixels)")
    ax.legend(loc="upper left", handletextpad=0.0, borderaxespad=0.1, borderpad=0.1, labelspacing=0.1, markerscale=1.5,
              title="Slot", title_fontsize=FS, alignment="left")
    ax.spines[["top", "right"]].set_visible(False)
    below(fig, ax, "(b)", 0.0238)
    save(fig, "rouf3")
    return stats


# ------------------------------------------------------------------------------------------------ Fig. 4
# label position in data units (ms, value), horizontal alignment, leader line
LAB = {"accuracy": {"thermalnet": (3.5, 98.90, "left", False), "mobilenet_v3_small": (5.0, 96.93, "center", False),
                    "shufflenet_v2_x1_0": (8.0, 97.93, "right", False), "mobilenet_v2": (8.6, 97.17, "center", False),
                    "yolov8n": (10.6, 96.47, "right", False), "yolo11n": (25, 97.05, "left", True),
                    "rexnet_100": (25, 97.50, "left", True), "efficientnet_b0": (14.6, 98.62, "left", False),
                    "yolo26n": (15.8, 96.49, "left", False), "resnet18": (22.8, 97.95, "left", False),
                    "vgg16": (82, 98.20, "right", False), "vgg19": (105, 97.72, "right", False)},
       "rmse": {"thermalnet": (3.5, 0.97, "left", False), "mobilenet_v3_small": (4.75, 1.51, "center", False),
                "shufflenet_v2_x1_0": (8.7, 0.94, "left", False), "mobilenet_v2": (8.8, 1.68, "center", False),
                "yolov8n": (10.6, 1.95, "right", False), "yolo11n": (15.8, 1.80, "left", True),
                "rexnet_100": (15.6, 1.56, "left", True), "efficientnet_b0": (15.6, 1.115, "left", True),
                "yolo26n": (15.8, 2.15, "left", False), "resnet18": (22.8, 1.34, "left", False),
                "vgg16": (82, 1.30, "right", False), "vgg19": (105, 1.13, "right", False)}}


def rouf4(S, lat):
    fig = plt.figure(figsize=(3.5, 2.94))
    axes = [fig.add_axes([0.125, 0.5633, 0.865, 0.3619]), fig.add_axes([0.125, 0.1518, 0.865, 0.3292])]
    for ax, key, label, ylim in ((axes[0], "accuracy", "Per-half accuracy (%)", (95.35, 99.15)),
                                 (axes[1], "rmse", "Box RMSE (pixels)", (0.82, 2.42))):
        for m in P.TABLE1:
            f, v, x = family(m), S["table1"][m]["test"][key], lat[m]
            tx, ty, ha, lead = LAB[key][m]
            if lead:
                ax.plot([x, tx * (0.985 if ha == "left" else 1.015)], [v["mean"], ty], color=GREY, lw=0.5, zorder=1)
            ax.errorbar(x, v["mean"], yerr=v["sd"], fmt=MARKER[f], color=COLOR[f], ms=8.5 if f == "thermalnet" else 4,
                        mec="white", mew=0.4, elinewidth=0.7, capsize=1.4, capthick=0.7,
                        zorder=4 if f == "thermalnet" else 3)
            ax.text(tx, ty, SHORT[m], ha=ha, va="center", fontsize=FS, zorder=5,
                    fontweight="bold" if f == "thermalnet" else "normal")
        ax.set_xscale("log"); ax.set_xlim(3.3, 160); ax.set_ylim(*ylim)
        ax.set_xticks([5, 10, 20, 50, 100]); ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylabel(label); ax.grid(alpha=0.3, linewidth=0.35)
    axes[0].set_yticks([96, 97, 98, 99]); axes[0].set_xticklabels([])
    axes[1].set_yticks([1.0, 1.5, 2.0])
    axes[1].set_xlabel("CPU latency, one thread (ms, log scale)")
    below(fig, axes[0], "(a)", 0.5063)
    below(fig, axes[1], "(b)", 0.0127)
    handles = [plt.Line2D([], [], marker=MARKER[f], color=COLOR[f], ls="", ms=ms, mec="white", mew=0.4, label=lab)
               for f, lab, ms in (("thermalnet", "ThermalNet", 8.5), ("backbone", "ImageNet backbones", 5),
                                  ("yolo", "YOLO detectors", 5))]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0127), handletextpad=0.0,
               columnspacing=0.9, borderaxespad=0.1)
    save(fig, "rouf4")


# ------------------------------------------------------------------------------------------------ Fig. 5
def rouf5(N):
    mid = N["midline"]
    bins = mid["thermalnet"]["bins"]
    labels = [f"{a:g}\N{EN DASH}{b:g}" for a, b in zip(bins[:-2], bins[1:-1])] + [f">{bins[-2]:g}"]
    x = np.arange(len(labels))
    fig = plt.figure(figsize=(3.5, 3.30))
    ax = fig.add_axes([0.125, 0.7294, 0.865, 0.2582])
    for m in P.TABLE1[::-1]:
        arr, f = np.array(mid[m]["rmse_by_distance"], float), family(m)
        if f == "thermalnet":
            ax.fill_between(x, arr.min(0), arr.max(0), color=RED, alpha=0.25, lw=0, zorder=3)
            ax.plot(x, arr.mean(0), color=RED, lw=1.3, marker="*", ms=6, mec="white", mew=0.3, zorder=4, label="ThermalNet")
        else:
            ax.plot(x, arr.mean(0), color=COLOR[f], lw=0.7, alpha=0.8, ls="-" if f == "backbone" else (0, (3, 1.5)), zorder=2)
    ax.plot([], [], color=BLUE, lw=0.7, label="ImageNet backbones")
    ax.plot([], [], color=GREEN, lw=0.7, ls=(0, (3, 1.5)), label="YOLO detectors")
    ax.axvspan(-0.5, 2.5, color=GREY, alpha=0.18, lw=0)
    ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 5, 10])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks(x, [f"{l}\n({n:,})" for l, n in zip(labels, mid["thermalnet"]["bin_frames"])], linespacing=1.12)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_xlabel("Distance of the box centre from $x$ = 16 (pixels)")
    ax.set_ylabel("Box RMSE (pixels)"); ax.grid(alpha=0.3, linewidth=0.35)
    ax.legend(loc="upper right", handlelength=1.9, labelspacing=0.15, borderaxespad=0.2, borderpad=0.2)
    below(fig, ax, "(a)", 0.5574)

    ax = fig.add_axes([0.200, 0.1350, 0.790, 0.4111])
    rows = sorted(P.TABLE1, key=lambda m: mid[m]["midline_sq_share"]["mean"])
    y, sh = np.arange(len(rows)), [mid[m]["midline_sq_share"] for m in rows]
    err = [[s["mean"] - s["min"] for s in sh], [s["max"] - s["mean"] for s in sh]]
    bars = ax.barh(y, [s["mean"] for s in sh], xerr=err, height=0.66, color=[COLOR[family(m)] for m in rows],
                   error_kw={"elinewidth": 0.7, "capsize": 1.4, "capthick": 0.7, "ecolor": "black"})
    for b, m in zip(bars, rows):
        if family(m) == "yolo":
            b.set_hatch("////"); b.set_edgecolor("white"); b.set_linewidth(0)
    share = 100 * mid["thermalnet"]["midline_frames"] / mid["thermalnet"]["test_frames"]
    ax.axvline(share, color="black", ls=":", lw=0.9)
    ax.set_ylim(-0.6, len(rows) + 0.9)
    ax.text(share + 0.8, len(rows) + 0.10, f"Midline frames: {share:.1f}% of the test frames", va="center")
    ax.set_yticks(y, [SHORT[m] for m in rows]); ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[rows.index("thermalnet")].set_fontweight("bold")
    ax.set_xlim(0, 52); ax.set_xlabel("Share of squared box error from midline frames (%)")
    ax.grid(axis="x", alpha=0.3, linewidth=0.35); ax.set_axisbelow(True)
    below(fig, ax, "(b)", 0.0103)
    save(fig, "rouf5")


# ------------------------------------------------------------------------------------------------ graphical abstract
def iou(a, b):
    w, h = max(min(a[2], b[2]) - max(a[0], b[0]), 0), max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    area = lambda x: max(x[2] - x[0], 0) * max(x[3] - x[1], 0)
    return w * h / max(area(a) + area(b) - w * h, 1e-6)


def graphical_abstract(S, N, table):
    d = np.load(WD / "runs" / "thermalnet" / "seed7_pred.npz", allow_pickle=True)
    boxes, tgt, sid = d["boxes"], d["target"], d["sample_id"]
    prob, l8 = 1 / (1 + np.exp(-d["logits"].reshape(-1, 2, 4))), d["labels"].reshape(-1, 2, 4)
    cand = [(min(iou(boxes[i, :4], tgt[i, :4]), iou(boxes[i, 4:], tgt[i, 4:])), i) for i in range(len(l8))
            if l8[i, 0, 0] > 0.5 and l8[i, 1, 0] > 0.5 and l8[i, 0, 1] > 0.5 and l8[i, 1, 3] > 0.5
            and (prob[i, :, 0] >= 0.5).all() and prob[i, 0, 1:].argmax() == 0 and prob[i, 1, 1:].argmax() == 2
            and boxes[i, 4] - boxes[i, 2] >= 1.0]                  # left person standing, right person lying, both correct
    _, k = max(cand)
    raw = table.set_index("sample_id").loc[str(sid[k]), D.PIXEL_COLUMNS].to_numpy(np.float32).reshape(24, 32)
    m = N["midline"]["thermalnet"]
    share, frac = m["midline_sq_share"]["mean"], 100 * m["midline_frames"] / m["test_frames"]
    dev = [json.loads((WD / "esp32" / "results" / "test" / f"seed{n}" / "summary.json").read_text()) for n in (7, 8, 9)]
    kb = np.mean([v["model_bytes"] for v in dev]) / 1e3
    ms = np.mean([v["on_board_us"]["median"] for v in dev]) / 1e3

    fig = plt.figure(figsize=(3.0, 1.47))
    ax = fig.add_axes([0.004, 0.368, 0.330, 0.330 * 3.0 / 1.47 * 0.75])
    ax.imshow(raw - np.median(raw), cmap="inferno", vmin=-2, vmax=5, extent=(0, 32, 24, 0), rasterized=True)
    for off, name in ((0, "standing"), (4, "lying")):
        x0, y0, x1, y1 = boxes[k, off:off + 4]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=CYAN, lw=1.0))
        ax.text(x0 + 0.5, y0 + 0.5, name, color="white", fontsize=7, va="top",
                bbox=dict(fc="black", ec="none", alpha=0.6, pad=0.4))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    box = dict(boxstyle="round,pad=0.008,rounding_size=0.02", transform=fig.transFigure, lw=0.7)
    fig.text(0.169, 0.917, "32\N{MULTIPLICATION SIGN}24 thermal frame", ha="center")
    fig.patches.append(FancyBboxPatch((0.398, 0.375), 0.236, 0.600, fc="#F7E3DF", ec=RED, **box))
    fig.text(0.516, 0.868, "ThermalNet", ha="center", weight="bold")
    fig.text(0.516, 0.412, f"{S['table1']['thermalnet']['parameters'] / 1e6:.2f} million\nparameters\n{kb:.0f} kB, {ms:.0f} ms\non ESP32-S3",
             ha="center", linespacing=1.18)
    for x0, x1 in ((0.338, 0.392), (0.641, 0.695)):
        fig.patches.append(FancyArrowPatch((x0, 0.67), (x1, 0.67), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=7, lw=0.8, color=DARK))
    fig.patches.append(FancyBboxPatch((0.702, 0.375), 0.288, 0.600, fc="#DFF1EA", ec=GREEN, **box))
    fig.text(0.846, 0.868, "Per frame", ha="center", weight="bold")
    fig.text(0.846, 0.412, "people (0 to 2),\nposture and\nbox of each\nperson", ha="center", linespacing=1.18)
    fig.patches.append(FancyBboxPatch((0.010, 0.022), 0.980, 0.300, fc="#F2F2F2", ec=GREY, **box))
    fig.text(0.5, 0.170, f"People near the image centre: {frac:.0f}% of test frames,\n{share:.0f}% of squared box error. "
             "The left/right output rule,\nnot the network size, limits localization.", ha="center", va="center", linespacing=1.05)
    save(fig, "fig_graphical_abstract")
    return str(sid[k])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = json.loads((WD / "results" / "summary.json").read_text())
    N = json.loads((WD / "results" / "paper_numbers.json").read_text())
    lat = json.loads((WD / "results" / "latency_table1.json").read_text())
    table = D.load_table()
    print("frames of Fig. 2:", rouf2(table))
    print("Fig. 3:", rouf3(table))
    rouf4(S, lat)
    rouf5(N)
    print("graphical abstract: test frame", graphical_abstract(S, N, table))


if __name__ == "__main__":
    main()
