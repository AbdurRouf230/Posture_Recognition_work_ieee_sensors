"""Scores every finished run of plan.py and writes the paper numbers (no training, CPU).

  results/summary.json     all numbers: Table I (+ per room, inference set, midline share), scratch rows, ablations,
                           order-invariant loss, room balance, held-out recordings, cross-validation, Welch tests
  results/tables.md        the same as readable tables
  results/tables/tab_main.tex, tab_ablation.tex, tab_holdout.tex   LaTeX rows (each file ends with \\bottomrule)

Means +- SD are over seeds. p-values: Welch t-tests over seeds against ThermalNet (runs/thermalnet).
Missing runs are reported as missing; the script never fails because a run is not finished.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

import plan as P
from metrics import compute_metrics
from baselines import DISPLAY

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RUNS = WD / "runs"
RES = WD / "results"
TEX = RES / "tables"
KEYS = ["accuracy", "count_accuracy", "posture_macro_f1", "rmse", "mean_iou", "det_f1", "agn_accuracy", "agn_rmse",
        "midline_sq_share"]
PCT = {"accuracy", "count_accuracy", "posture_macro_f1", "mean_iou", "det_f1", "agn_accuracy", "midline_sq_share"}


def load(tag):
    return [json.loads(f.read_text()) for f in sorted((RUNS / tag).glob("seed*.json"))]


def vals(rs, key, part="test"):
    out = []
    for r in rs:
        d = r.get(part)
        if part == "room_A":
            d = r.get("test_by_room", {}).get("A")
        elif part == "room_B":
            d = r.get("test_by_room", {}).get("B")
        if d and key in d:
            out.append(d[key] * (100 if key in PCT else 1))
    return np.array(out)


def ms(v):
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))} if len(v) \
        else None


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def latency():
    f = RES / "latency.json"
    return json.loads(f.read_text())["models"] if f.exists() else {}


def row(tag, ref=None, parts=("test", "room_A", "room_B", "inference")):
    rs = load(tag)
    if not rs:
        return {"tag": tag, "missing": True}
    out = {"tag": tag, "seeds": [r["seed"] for r in rs], "model": rs[0]["model"],
           "parameters": rs[0]["parameters"], "gflops": rs[0]["gflops"], "lr": rs[0]["lr"],
           "best_epochs": [r["best_epoch"] for r in rs]}
    for part in parts:
        out[part] = {k: ms(vals(rs, k, part)) for k in KEYS if len(vals(rs, k, part))}
    if ref is not None and ref:
        out["p_vs_thermalnet"] = {k: welch(vals(rs, k), vals(ref, k)) for k in ("accuracy", "rmse", "agn_rmse",
                                                                              "count_accuracy", "det_f1")}
    return out


def pooled_cv():
    """Five-fold CV by recording: per seed, the five test folds pooled into one prediction set."""
    out = {"per_fold": {}, "pooled": {}, "pooled_room": {"A": {}, "B": {}}, "inference": {}}
    for k in range(5):
        out["per_fold"][k] = row(f"cv5_fold{k}", parts=("test",)).get("test")
    per_seed, inf_seed = {}, {}
    for s in P.SEEDS:
        fs = [RUNS / f"cv5_fold{k}" / f"seed{s}_pred.npz" for k in range(5)]
        if not all(f.exists() for f in fs):
            continue
        d = [np.load(f, allow_pickle=True) for f in fs]
        cat = {q: np.concatenate([x[q] for x in d]) for q in ("logits", "boxes", "labels", "target", "room")}
        per_seed[s] = {"all": compute_metrics(cat["logits"], cat["boxes"], cat["labels"], cat["target"])}
        for r in ("A", "B"):
            m = cat["room"] == r
            per_seed[s][r] = compute_metrics(cat["logits"][m], cat["boxes"][m], cat["labels"][m], cat["target"][m])
        fi = [RUNS / f"cv5_fold{k}" / f"seed{s}_inference_pred.npz" for k in range(5)]
        fi = [np.load(f, allow_pickle=True) for f in fi if f.exists()]
        if fi:
            c = {q: np.concatenate([x[q] for x in fi]) for q in ("logits", "boxes", "labels", "target")}
            inf_seed[s] = compute_metrics(c["logits"], c["boxes"], c["labels"], c["target"])
    if not per_seed:
        return out
    for key in KEYS:
        f = 100 if key in PCT else 1
        out["pooled"][key] = ms(np.array([per_seed[s]["all"][key] * f for s in per_seed]))
        for r in ("A", "B"):
            out["pooled_room"][r][key] = ms(np.array([per_seed[s][r][key] * f for s in per_seed]))
        if inf_seed:
            out["inference"][key] = ms(np.array([inf_seed[s][key] * f for s in inf_seed]))
    ref = load("thermalnet")
    acc = np.array([per_seed[s]["all"]["accuracy"] * 100 for s in per_seed])
    out["p_vs_time_split_accuracy"] = welch(acc, vals(ref, "accuracy"))
    out["seeds"] = sorted(per_seed)
    return out


def fmt(d, key, digits=None, bold=False):
    if not d or key not in d or d[key] is None:
        return "--"
    v = d[key]
    digits = digits if digits is not None else (1 if key in PCT else 2)
    s = f"{v['mean']:.{digits}f}$\\pm${v['sd']:.{digits}f}" if v["n"] > 1 else f"{v['mean']:.{digits}f}"
    return f"\\textbf{{{s}}}" if bold else s


def md(d, key, digits=None):
    return fmt(d, key, digits).replace("$\\pm$", " ± ")


def main():
    RES.mkdir(exist_ok=True)
    TEX.mkdir(exist_ok=True)
    ref = load("thermalnet")
    lat = latency()
    S = {"table1": {}, "scratch": {}, "ablation": {}, "holdout": {}, "notes": __doc__}
    for m in P.TABLE1:
        S["table1"][m] = row(m, ref if m != "thermalnet" else None)
        if m in lat:
            S["table1"][m]["latency_ms"] = lat[m]["median_of_round_medians_ms"]
    for m in P.SCRATCH:
        S["scratch"][m] = row(m + "_scratch", ref)
        pre = load(m)
        if pre and load(m + "_scratch"):
            S["scratch"][m]["p_vs_pretrained"] = {k: welch(vals(load(m + "_scratch"), k), vals(pre, k))
                                                  for k in ("accuracy", "rmse")}
    S["ablation"]["thermalnet"] = S["table1"]["thermalnet"]
    for tag, _, _ in P.ABLATIONS:
        S["ablation"][tag] = row(tag, ref)
    S["slot_free"] = row("slot_free", ref)
    S["room_balanced"] = row("room_balanced", ref)
    if not S["room_balanced"].get("missing"):
        rb = load("room_balanced")
        S["room_balanced"]["p_room_A_accuracy"] = welch(vals(rb, "accuracy", "room_A"), vals(ref, "accuracy", "room_A"))
        S["room_balanced"]["p_room_B_accuracy"] = welch(vals(rb, "accuracy", "room_B"), vals(ref, "accuracy", "room_B"))
    for g in P.HOLDOUT_GROUPS:
        S["holdout"][g] = {v: row(f"holdout_{v}_{g}", parts=("test",)) for v in P.HOLDOUT_VARIANTS}
        a = [load(f"holdout_{v}_{g}") for v in P.HOLDOUT_VARIANTS]
        S["holdout"][g]["p_final_vs_plain_accuracy"] = welch(vals(a[1], "accuracy"), vals(a[0], "accuracy"))
    S["cv"] = pooled_cv()
    (RES / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- markdown
    L = ["# Results (means ± SD over seeds; p = Welch t-test against ThermalNet)", "",
         "## Table I: test set (time split), all models", "",
         "| Model | Params (M) | GFLOPs | Latency (ms) | Acc (%) | Count acc (%) | Posture F1 (%) | RMSE (px) | IoU (%) "
         "| Det. F1 (%) | Room A acc | Room B acc | Inference acc | p acc | p RMSE |", "|" + "---|" * 15]
    for m in P.TABLE1 + [s + "_scratch" for s in P.SCRATCH]:
        r = S["table1"].get(m) or S["scratch"].get(m.replace("_scratch", ""))
        name = DISPLAY[m.replace("_scratch", "")] + (" (scratch)" if m.endswith("_scratch") else "")
        if not r or r.get("missing"):
            L.append(f"| {name} | missing |" + " |" * 14)
            continue
        p = r.get("p_vs_thermalnet") or {}
        pf = lambda x: "--" if x is None else f"{x:.3f}"
        L.append(f"| {name} | {r['parameters'] / 1e6:.2f} | {r['gflops']:.3f} | "
                 f"{r.get('latency_ms', float('nan')):.2f} | {md(r['test'], 'accuracy', 2)} | "
                 f"{md(r['test'], 'count_accuracy', 2)} | {md(r['test'], 'posture_macro_f1')} | {md(r['test'], 'rmse')} | "
                 f"{md(r['test'], 'mean_iou')} | {md(r['test'], 'det_f1')} | {md(r.get('room_A'), 'accuracy')} | "
                 f"{md(r.get('room_B'), 'accuracy')} | {md(r.get('inference'), 'accuracy', 2)} | "
                 f"{pf(p.get('accuracy'))} | {pf(p.get('rmse'))} |")
    L += ["", "## Midline frames (share of squared box error) and slot-agnostic scores", "",
          "| Model | Midline share (%) | Slot-agn. acc (%) | Slot-agn. RMSE (px) |", "|---|---|---|---|"]
    for m in P.TABLE1:
        r = S["table1"][m]
        if not r.get("missing"):
            L.append(f"| {DISPLAY[m]} | {md(r['test'], 'midline_sq_share')} | {md(r['test'], 'agn_accuracy', 2)} | "
                     f"{md(r['test'], 'agn_rmse')} |")
    L += ["", "## Table II: ablations (ThermalNet)", "", "| Variant | Acc (%) | RMSE (px) | IoU (%) | p acc | p RMSE |",
          "|---|---|---|---|---|---|"]
    labels = {"thermalnet": "ThermalNet (final recipe)", **{t: lab for t, _, lab in P.ABLATIONS},
              "slot_free": "Order-invariant loss", "room_balanced": "Room-balanced training"}
    for tag in ["thermalnet", *[t for t, _, _ in P.ABLATIONS], "slot_free", "room_balanced"]:
        r = S["ablation"].get(tag) or S.get(tag)
        if not r or r.get("missing"):
            L.append(f"| {labels[tag]} | missing | | | | |")
            continue
        p = r.get("p_vs_thermalnet") or {}
        pf = lambda x: "--" if x is None else f"{x:.3f}"
        L.append(f"| {labels[tag]} | {md(r['test'], 'accuracy', 2)} | {md(r['test'], 'rmse')} | "
                 f"{md(r['test'], 'mean_iou')} | {pf(p.get('accuracy'))} | {pf(p.get('rmse'))} |")
    L += ["", "## Table III: held-out recordings (test = all frames of the held-out recordings; seeds 7, 8)", "",
          "| Group | Plain acc | Final acc | Plain RMSE | Final RMSE | p (final vs plain, acc) |", "|---|---|---|---|---|---|"]
    for g in P.HOLDOUT_GROUPS:
        h = S["holdout"][g]
        pl, fi = h["plain"].get("test"), h["final"].get("test")
        p = h["p_final_vs_plain_accuracy"]
        L.append(f"| {g} | {md(pl, 'accuracy')} | {md(fi, 'accuracy')} | {md(pl, 'rmse')} | {md(fi, 'rmse')} | "
                 f"{'--' if p is None else f'{p:.3f}'} |")
    cv = S["cv"]
    L += ["", "## Five-fold cross-validation by recording (folds pooled per seed)", ""]
    if cv["pooled"]:
        L += [f"- all: acc {md(cv['pooled'], 'accuracy', 2)} %, RMSE {md(cv['pooled'], 'rmse')} px "
              f"(time split p = {cv['p_vs_time_split_accuracy']})",
              f"- room A: acc {md(cv['pooled_room']['A'], 'accuracy', 2)} %, room B: acc "
              f"{md(cv['pooled_room']['B'], 'accuracy', 2)} %",
              f"- inference set (frames of the held-out recordings): acc {md(cv['inference'], 'accuracy', 2)} %"]
    else:
        L.append("- missing")
    (RES / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- LaTeX rows
    t1 = []
    for m in P.TABLE1:
        r = S["table1"][m]
        if r.get("missing"):
            continue
        t1.append(f"{DISPLAY[m]} & {r['parameters'] / 1e6:.2f} & {r['gflops'] / 2 * 1e3:.0f} & "
                  f"{r.get('latency_ms', float('nan')):.1f} & {fmt(r['test'], 'accuracy', 2)} & "
                  f"{fmt(r['test'], 'count_accuracy', 2)} & {fmt(r['test'], 'rmse')} & {fmt(r['test'], 'mean_iou')} & "
                  f"{fmt(r.get('inference'), 'accuracy', 2)} \\\\")
    (TEX / "tab_main.tex").write_text("\n".join(t1 + [r"\bottomrule"]) + "\n", encoding="utf-8")
    t2 = []
    for tag in ["thermalnet", *[t for t, _, _ in P.ABLATIONS], "slot_free", "room_balanced"]:
        r = S["ablation"].get(tag) or S.get(tag)
        if r and not r.get("missing"):
            t2.append(f"{labels[tag]} & {fmt(r['test'], 'accuracy', 2)} & {fmt(r['test'], 'rmse')} & "
                      f"{fmt(r['test'], 'mean_iou')} \\\\")
    (TEX / "tab_ablation.tex").write_text("\n".join(t2 + [r"\bottomrule"]) + "\n", encoding="utf-8")
    t3 = []
    for g in P.HOLDOUT_GROUPS:
        h = S["holdout"][g]
        t3.append(f"{g.replace('_', ' ')} & {fmt(h['plain'].get('test'), 'accuracy')} & "
                  f"{fmt(h['final'].get('test'), 'accuracy')} & {fmt(h['plain'].get('test'), 'rmse')} & "
                  f"{fmt(h['final'].get('test'), 'rmse')} \\\\")
    (TEX / "tab_holdout.tex").write_text("\n".join(t3 + [r"\bottomrule"]) + "\n", encoding="utf-8")
    print((RES / "tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
