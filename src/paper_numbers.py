"""Every number quoted in the paper text that is not already in results/summary.json, computed from the saved runs.
Run after score.py.  ->  results/paper_numbers.json (and a short printout).

  midline      per Table I model: midline frames, share of squared box error, RMSE of single-person test frames by
               distance of the box centre from x = 16, frames whose slots are swapped by slot-agnostic scoring, and
               hedged frames (a box wider than 2 px in both slots) among midline and other single-person frames
  slot_free    order-invariant loss: slot-agnostic scores, hedging, midline share of the slot-agnostic error, and
               "reslot" scores (a single predicted person is put in the slot given by its predicted box centre)
  ablation     slot-agnostic scores of every ablation and Welch p-values against ThermalNet
  scratch      pretrained vs scratch backbones (Welch p)
  contrast     person contrast per room-A recording (98th percentile minus frame median), by held-out group
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

import plan as P
from main import SENSOR_W, SWAP, decode_classes, decode_targets
from metrics import align_single, compute_metrics, midline_mask

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RUNS = WD / "runs"
RES = WD / "results"
BINS = [0, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0, 16.0]


def load(tag, seeds=P.SEEDS):
    out = []
    for s in seeds:
        f = RUNS / tag / f"seed{s}_pred.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            out.append({k: d[k] for k in d.files} | {"seed": s})
    return out


def t(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def ms(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()),
            "max": float(v.max()), "values": [float(x) for x in v]}


def single_info(p):
    """Single-person test frames: box centre distance to the midline, slot of the label."""
    lab, tgt = t(p["labels"]), t(p["target"])
    occ = decode_targets(lab)[0]
    single = occ.sum(1) == 1
    box = torch.where(occ[:, :1], tgt[:, :4], tgt[:, 4:])
    dist = ((box[:, 0] + box[:, 2]) / 2 - SENSOR_W / 2).abs()
    return single.numpy(), dist.numpy()


def midline_stats(p):
    lg, bx, lab, tgt = t(p["logits"]), t(p["boxes"]), t(p["labels"]), t(p["target"])
    single, dist = single_info(p)
    mid = midline_mask(lab, tgt)[0].numpy()
    sq = ((bx - tgt) ** 2).sum(1).numpy()
    rmse_bins = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = single & (dist >= lo) & (dist < hi)
        rmse_bins.append({"lo": lo, "hi": hi, "frames": int(sel.sum()),
                          "rmse": float(np.sqrt(sq[sel].mean() / 8)) if sel.any() else None})
    sw = ((bx[:, SWAP] - tgt) ** 2).sum(1).numpy()
    swapped = single & (sw < sq)
    width = (bx[:, [2, 6]] - bx[:, [0, 4]]).numpy()
    hedged = single & (width > 2).all(1)
    return {"midline_frames": int(mid.sum()), "test_frames": int(len(sq)),
            "midline_sq_share": float(sq[mid].sum() / sq.sum()), "rmse_by_distance": rmse_bins,
            "swapped_midline": int((swapped & mid).sum()), "swapped_other_single": int((swapped & ~mid).sum()),
            "hedged_midline": int((hedged & mid).sum()), "hedged_other_single": int((hedged & single & ~mid).sum()),
            "single_frames": int(single.sum()),
            "rmse_far": float(np.sqrt(sq[single & (dist > 2.5)].mean() / 8)),
            "rmse_near": float(np.sqrt(sq[single & (dist < 0.5)].mean() / 8))}


def reslot(p):
    """Order-invariant model in a fixed-slot application: a single predicted person goes to the slot of its
    predicted box centre (left if x < 16); class halves and boxes move together."""
    lg, bx = t(p["logits"]).clone(), t(p["boxes"]).clone()
    occ = decode_classes(lg)[0]
    one = occ.sum(1) == 1
    in_left = occ[:, 0]
    box = torch.where(in_left[:, None], bx[:, :4], bx[:, 4:])
    want_left = (box[:, 0] + box[:, 2]) / 2 < SENSOR_W / 2
    flip = one & (in_left != want_left)
    lg = torch.where(flip[:, None], lg[:, SWAP], lg)
    bx = torch.where(flip[:, None], bx[:, SWAP], bx)
    return compute_metrics(lg, bx, t(p["labels"]), t(p["target"]))


def agn_midline_share(p):
    lg, bx, lab, tgt = t(p["logits"]), t(p["boxes"]), t(p["labels"]), t(p["target"])
    _, ab = align_single(lg, bx, lab, tgt)
    mid = midline_mask(lab, tgt)[0]
    sq = ((ab - tgt) ** 2).sum(1)
    return float(sq[mid].sum() / sq.sum())


def seed_json(tag, seeds=P.SEEDS, part="test"):
    return [json.loads((RUNS / tag / f"seed{s}.json").read_text())[part] for s in seeds
            if (RUNS / tag / f"seed{s}.json").exists()]


def main():
    out = {"midline": {}, "ablation": {}, "scratch": {}, "slot_free": {}, "contrast": {}}
    for m in P.TABLE1:
        per = [midline_stats(p) for p in load(m)]
        out["midline"][m] = {
            "midline_frames": per[0]["midline_frames"], "test_frames": per[0]["test_frames"],
            "single_frames": per[0]["single_frames"],
            "midline_sq_share": ms([x["midline_sq_share"] * 100 for x in per]),
            "swapped_midline": ms([x["swapped_midline"] for x in per]),
            "swapped_other_single": ms([x["swapped_other_single"] for x in per]),
            "hedged_midline": ms([x["hedged_midline"] for x in per]),
            "hedged_other_single": ms([x["hedged_other_single"] for x in per]),
            "rmse_far": ms([x["rmse_far"] for x in per]), "rmse_near": ms([x["rmse_near"] for x in per]),
            "rmse_by_distance": [[b["rmse"] for b in x["rmse_by_distance"]] for x in per],
            "bins": BINS, "bin_frames": [b["frames"] for b in per[0]["rmse_by_distance"]]}

    ref = seed_json("thermalnet")
    keys = ("accuracy", "rmse", "agn_accuracy", "agn_rmse", "mean_iou", "det_f1", "posture_macro_f1")
    for tag, _, label in [("thermalnet", None, "ThermalNet")] + P.ABLATIONS + [("slot_free", None, "Order-invariant"),
                                                                             ("room_balanced", None, "Room-balanced")]:
        rs = seed_json(tag)
        if not rs:
            continue
        row = {"label": label}
        for k in keys:
            v = [r[k] * (1 if "rmse" in k else 100) for r in rs]
            row[k] = ms(v)
            if tag != "thermalnet":
                row[k]["p"] = welch(v, [r[k] * (1 if "rmse" in k else 100) for r in ref])
        out["ablation"][tag] = row

    for m in P.SCRATCH:
        a, b = seed_json(m), seed_json(m + "_scratch")
        out["scratch"][m] = {k: {"pretrained": ms([r[k] * (1 if k == "rmse" else 100) for r in a]),
                                 "scratch": ms([r[k] * (1 if k == "rmse" else 100) for r in b]),
                                 "p": welch([r[k] for r in a], [r[k] for r in b]),
                                 "p_vs_thermalnet": welch([r[k] for r in b], [r[k] for r in ref])}
                             for k in ("accuracy", "rmse")}

    sf = load("slot_free")
    per = [midline_stats(p) for p in sf]
    rs = [reslot(p) for p in sf]
    out["slot_free"] = {
        "hedged_midline": ms([x["hedged_midline"] for x in per]),
        "agn_midline_share": ms([agn_midline_share(p) * 100 for p in sf]),
        "agn_midline_share_thermalnet": ms([agn_midline_share(p) * 100 for p in load("thermalnet")]),
        "reslot": {k: ms([r[k] * (1 if "rmse" in k else 100) for r in rs])
                   for k in ("accuracy", "rmse", "mean_iou", "det_f1", "count_accuracy", "posture_macro_f1")},
        "reslot_p_vs_thermalnet": {k: welch([r[k] for r in rs], [r[k] for r in ref])
                                   for k in ("accuracy", "rmse", "det_f1", "mean_iou")}}

    import data as D
    tab = D.load_table()
    px = [f"px{i}" for i in range(768)]
    a = tab[(tab.room == "A") & (tab.class_name != "No person")]
    v = a[px].to_numpy(np.float32)
    contrast = np.percentile(v, 98, axis=1) - np.median(v, axis=1)
    per_rec = pd.Series(contrast, index=a.index).groupby([a.group, a.scene]).mean()
    for g in ("Single_Person_New", "Single_Person_Old", "Dual_Person"):
        s = per_rec.loc[g]
        out["contrast"][g] = {"min": float(s.min()), "max": float(s.max()), "mean": float(s.mean())}
    (RES / "paper_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # short printout
    for m, d in out["midline"].items():
        print(f"{m:20s} midline {d['midline_frames']}/{d['test_frames']} share {d['midline_sq_share']['min']:.1f}-"
              f"{d['midline_sq_share']['max']:.1f} swapped {d['swapped_midline']['values']} hedged mid "
              f"{d['hedged_midline']['values']} other {d['hedged_other_single']['values']} far "
              f"{d['rmse_far']['min']:.2f}-{d['rmse_far']['max']:.2f} near {d['rmse_near']['min']:.2f}-"
              f"{d['rmse_near']['max']:.2f}")
    for tag, r in out["ablation"].items():
        print(f"{tag:26s} acc {r['accuracy']['mean']:.2f} agn {r['agn_accuracy']['mean']:.2f} rmse {r['rmse']['mean']:.3f}"
              f" agn {r['agn_rmse']['mean']:.3f} " + " ".join(f"p_{k}={r[k].get('p', float('nan')):.3f}"
                                                         for k in ("accuracy", "agn_accuracy", "rmse", "agn_rmse")))
    print(json.dumps(out["scratch"], indent=0)[:1500])
    print(json.dumps(out["slot_free"], indent=0)[:2500])
    print(json.dumps(out["contrast"], indent=0))


if __name__ == "__main__":
    main()
