"""Test metrics, identical for every model (ThermalNet, ImageNet backbones, YOLO). Inputs are CPU tensors or arrays:
class logits N x 8, decoded boxes N x 8 (pixels), targets N x 8 and true boxes N x 8.

  accuracy            per image half: frame count and that half's posture (or emptiness) both right
  count_accuracy      per frame: none / single / dual
  posture_macro_f1    over halves with a person (a missed person counts as a wrong posture)
  rmse, mae           over all 8 box coordinates (empty slot = 0, 0, 0, 0), pixels
  mean_iou, precision_iou50   over true boxes
  det_f1              per slot: hit = predicted occupied, truly occupied, IoU >= 0.5
  midline_*           single-person frames with box centre within 1.5 px of x = 16, and their share of squared error
  agn_*               slot-agnostic: single-person frames take the slot order with the lower box error
"""
import numpy as np
import torch

from main import SENSOR_W, SWAP, decode_classes, decode_targets

MIDLINE_TOL = 1.5


def _t(x):
    return x if isinstance(x, torch.Tensor) else torch.from_numpy(np.asarray(x))


def box_iou(a, b):
    left, top = torch.maximum(a[:, 0], b[:, 0]), torch.maximum(a[:, 1], b[:, 1])
    right, bottom = torch.minimum(a[:, 2], b[:, 2]), torch.minimum(a[:, 3], b[:, 3])
    inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    return inter / (area_a + area_b - inter).clamp(min=1e-6)


def present(boxes):
    """N x 2: slot holds a box (area > 1 px)."""
    v = boxes.reshape(-1, 2, 4)
    return ((v[..., 2] - v[..., 0]).clamp(min=0) * (v[..., 3] - v[..., 1]).clamp(min=0)) > 1


def midline_mask(labels, target, tol=MIDLINE_TOL):
    occupied = decode_targets(labels)[0]
    single = occupied.sum(1) == 1
    box = torch.where(occupied[:, :1], target[:, :4], target[:, 4:])
    centre = (box[:, 0] + box[:, 2]) / 2
    return single & ((centre - SENSOR_W / 2).abs() <= tol), single


def align_single(logits, pred, labels, target):
    """Slot-agnostic scoring: for single-person frames, swap the predicted halves when that lowers the box error."""
    single = decode_targets(labels)[2] == 1
    sq = ((pred - target) ** 2).sum(1)
    sq_sw = ((pred[:, SWAP] - target) ** 2).sum(1)
    flip = single & (sq_sw < sq)
    return torch.where(flip[:, None], logits[:, SWAP], logits), torch.where(flip[:, None], pred[:, SWAP], pred)


def _core(logits, pred, labels, target):
    occ, posture, count = decode_classes(logits)
    t_occ, t_posture, t_count = decode_targets(labels)
    half_ok = (count == t_count).unsqueeze(1) & (posture == t_posture)
    diff = pred - target
    tp = present(target)
    ious = box_iou(pred.reshape(-1, 4), target.reshape(-1, 4)).reshape(-1, 2)
    true_ious = ious[tp]
    hit = occ & tp & (ious >= 0.5)
    n_hit, n_pred, n_true = int(hit.sum()), int(occ.sum()), int(tp.sum())
    prec = n_hit / n_pred if n_pred else 0.0
    rec = n_hit / n_true if n_true else 0.0
    f1s = []
    for k in range(3):                               # F1 = 2 TP / (true k + predicted k), halves with a person
        sel_t, sel_p = t_occ & (t_posture == k), t_occ & (posture == k)
        denom = int(sel_t.sum()) + int(sel_p.sum())
        f1s.append(2 * int((sel_t & sel_p).sum()) / denom if denom else 0.0)
    return {
        "accuracy": float(half_ok.float().mean()),
        "count_accuracy": float((count == t_count).float().mean()),
        "posture_macro_f1": float(np.mean(f1s)),
        "rmse": float(torch.sqrt((diff ** 2).mean())),
        "mae": float(diff.abs().mean()),
        "mean_iou": float(true_ious.mean()) if len(true_ious) else 0.0,
        "precision_iou50": float((true_ious >= 0.5).float().mean()) if len(true_ious) else 0.0,
        "det_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }


def compute_metrics(logits, pred, labels, target):
    logits, pred, labels, target = (_t(x).float() for x in (logits, pred, labels, target))
    out = _core(logits, pred, labels, target)
    mid, _ = midline_mask(labels, target)
    sq = ((pred - target) ** 2).sum(1)
    out["rmse_away_from_midline"] = float(torch.sqrt(((pred - target)[~mid] ** 2).mean())) if (~mid).any() else 0.0
    out["midline_frames"] = int(mid.sum())
    out["midline_sq_share"] = float(sq[mid].sum() / sq.sum().clamp(min=1e-9))
    al, ap = align_single(logits, pred, labels, target)
    agn = _core(al, ap, labels, target)
    out.update({f"agn_{k}": agn[k] for k in ("accuracy", "rmse", "mean_iou", "det_f1")})
    out["frames"] = int(len(labels))
    return out


def by_room(logits, pred, labels, target, rooms):
    rooms = np.asarray(rooms)
    return {r: compute_metrics(_t(logits)[torch.from_numpy(rooms == r)], _t(pred)[torch.from_numpy(rooms == r)],
                               _t(labels)[torch.from_numpy(rooms == r)], _t(target)[torch.from_numpy(rooms == r)])
            for r in sorted(set(rooms.tolist()))}
