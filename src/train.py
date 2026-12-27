"""Train and test one model on the whole dataset (GPU only). Every model (ThermalNet, ImageNet backbones, YOLO) uses
the same data, split, augmentation, epochs, optimizer schedule, checkpoint rule and test metrics.

  python train.py --model thermalnet --seeds 7 8 9
  python train.py --model resnet18                         # learning-rate search on seed 7, then seeds 8 and 9
  python train.py --model yolo11n
  python train.py --model thermalnet --tag ablation_no_smooth --no-smooth
  python train.py --model thermalnet --tag holdout_final_dual_loc1 --holdout dual_loc1 --seeds 7 8
  python train.py --model thermalnet --tag cv5_fold0 --cv-fold 0

Recipe (default, from the earlier whole-dataset experiments): no noisy empty-room copies, per-frame median
subtraction, random 1-pixel shift, Gaussian noise (0.03 SD of the normalized frame), random left-right mirror with
slot swap, random contrast gain U(0.5, 1.5) around the frame median, slot smoothing for single-person frames
(0.5 px), box-loss weight 5, Adam (weight decay 3e-4), cosine schedule to 1e-5, 50 epochs (ThermalNet: 30,
main.THERMALNET_EPOCHS), early stop after 28
epochs without improvement. Checkpoint: lowest validation RMSE among epochs with validation accuracy >= 0.98.
Flags switch single parts off (ablations); --no-coords / --no-fusion / --no-dw / --no-se switch off parts of the
ThermalNet architecture.

Outputs in <out-root>/<tag>/ (default runs/<model>/), one set per seed, written when the seed is finished, so an
interrupted job continues with the next missing seed:
  seed<N>.json            config, learning rate, best epoch, val / test / per-room / inference-set metrics, history
  seed<N>.pt              weights (input normalization included) + config
  seed<N>_pred.npz        test predictions (logits, boxes, targets, room, scene, sample id)
  seed<N>_inference_pred.npz   predictions on the human-checked inference set (if it has frames for this split)
  lr_search.json          learning-rate trials (models with more than one learning rate)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

import baselines as M
from data import HOLDOUTS, build_arrays, norm_stats
from main import (ARCH_DEFAULT, BOX_SCALE, SENSOR_H, SENSOR_W, SWAP, THERMALNET_EPOCHS, class_loss, decode_boxes,
                  decode_targets, parameter_count)
from metrics import by_room, compute_metrics

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RUNS = WD / "runs"
DEVICE = torch.device("cuda")
EPOCHS = 50
PATIENCE = 28
HEAD_LR = 1e-3
WEIGHT_DECAY = 3e-4
ETA_MIN = 1e-5
BOX_LOSS_WEIGHT = 5.0
SLOT_SMOOTH_PX = 0.5
MAX_SHIFT = 1
NOISE_Z = 0.03
YOLO_CONF_TRAIN = 0.25
YOLO_CONF_GRID = [round(0.05 * k, 2) for k in range(2, 15)]     # 0.10 ... 0.70, chosen on validation


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- augmentation (raw deg C frames)
def shift_frames(images, boxes, max_shift=MAX_SHIFT):
    """Shift each frame up to max_shift px (replicate padding); boxes move with it and never cross the midline."""
    n, dev = images.shape[0], images.device
    dx = torch.randint(-max_shift, max_shift + 1, (n,), device=dev)
    dy = torch.randint(-max_shift, max_shift + 1, (n,), device=dev)
    occupied = boxes[:, [2, 6]] > boxes[:, [0, 4]]
    centre = (boxes[:, [0, 4]] + boxes[:, [2, 6]]) / 2 + dx.unsqueeze(1)
    keeps = (~occupied[:, 0] | (centre[:, 0] < SENSOR_W / 2)) & (~occupied[:, 1] | (centre[:, 1] >= SENSOR_W / 2))
    dx = torch.where(keeps, dx, torch.zeros_like(dx))
    padded = F.pad(images, (max_shift,) * 4, mode="replicate")
    rows = torch.arange(SENSOR_H, device=dev).unsqueeze(0) + max_shift - dy.unsqueeze(1)
    cols = torch.arange(SENSOR_W, device=dev).unsqueeze(0) + max_shift - dx.unsqueeze(1)
    shifted = padded[torch.arange(n, device=dev).view(-1, 1, 1), 0, rows.unsqueeze(2), cols.unsqueeze(1)].unsqueeze(1)
    moved = torch.minimum((boxes + torch.stack([dx, dy] * 4, 1).float()).clamp(min=0), BOX_SCALE.to(dev))
    return shifted, torch.where(occupied.repeat_interleave(4, dim=1), moved, boxes)


def flip_boxes(b):
    """Mirror boxes left-right and swap the two slots; empty slots stay (0, 0, 0, 0)."""
    L, R = b[:, 0:4], b[:, 4:8]

    def mirror(x):
        return torch.stack([SENSOR_W - x[:, 2], x[:, 1], SENSOR_W - x[:, 0], x[:, 3]], 1)

    nL = torch.where((R[:, 2] > R[:, 0]).unsqueeze(1), mirror(R), torch.zeros_like(R))
    nR = torch.where((L[:, 2] > L[:, 0]).unsqueeze(1), mirror(L), torch.zeros_like(L))
    return torch.cat([nL, nR], 1)


def augment(images, labels, boxes, cfg):
    if cfg["shift"]:
        images, boxes = shift_frames(images, boxes)
    if cfg["flip"]:
        m = torch.rand(images.shape[0], device=images.device) < 0.5
        images = torch.where(m[:, None, None, None], images.flip(-1), images)
        boxes = torch.where(m[:, None], flip_boxes(boxes), boxes)
        labels = torch.where(m[:, None], labels[:, SWAP], labels)
    if cfg["gain"] > 0:            # person-to-background contrast: scale the frame around its median
        med = images.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
        g = 1 + (torch.rand(images.shape[0], 1, 1, 1, device=images.device) * 2 - 1) * cfg["gain"]
        images = med + (images - med) * g
    if cfg["noise"]:
        images = images + torch.randn_like(images) * (NOISE_Z * cfg.get("noise_c", cfg["norm"][1]))
    return images, labels, boxes


# ----------------------------------------------------------------------------- loss (ThermalNet and backbones)
def present_mask(boxes):
    area = lambda o: (boxes[:, o + 2] - boxes[:, o]).clamp(min=0) * (boxes[:, o + 3] - boxes[:, o + 1]).clamp(min=0)
    return torch.cat([(area(o) > 1).unsqueeze(1).expand(-1, 4) for o in (0, 4)], 1)


def soften_single_boxes(boxes, single, width=SLOT_SMOOTH_PX):
    """Single person near the midline: the box target is shared between the slots by a sigmoid of its distance."""
    left_used = boxes[:, 2] > boxes[:, 0]
    box = torch.where(left_used.unsqueeze(1), boxes[:, :4], boxes[:, 4:])
    left_share = torch.sigmoid((SENSOR_W / 2 - (box[:, 0] + box[:, 2]) / 2) / width).unsqueeze(1)
    soft = torch.cat([left_share * box, (1 - left_share) * box], 1)
    return torch.where(single.unsqueeze(1), soft, boxes)


def slot_loss(logits, pred, labels, boxes, cfg, training):
    scale = BOX_SCALE.to(pred.device)
    single = decode_targets(labels)[2] == 1
    weight = torch.where(present_mask(boxes), scale.new_tensor(2.0), scale.new_tensor(1.0))
    if training:
        weight = torch.where(single.unsqueeze(1), scale.new_tensor(2.0), weight)
    if cfg["slot_free"]:          # order-invariant: single-person frames take the cheaper slot order (hard targets)
        def per_sample(lab, box):
            return (class_loss(logits, lab, "none").mean(1)
                    + BOX_LOSS_WEIGHT * (weight * ((pred - box) / scale) ** 2).mean(1))
        l0, l1 = per_sample(labels, boxes), per_sample(labels[:, SWAP], boxes[:, SWAP])
        return torch.where(single, torch.minimum(l0, l1), l0).mean()
    target = soften_single_boxes(boxes, single) if (training and cfg["smooth"]) else boxes
    return class_loss(logits, labels) + BOX_LOSS_WEIGHT * (weight * ((pred - target) / scale) ** 2).mean()


# ----------------------------------------------------------------------------- epochs
def epoch_order(data, training, cfg):
    n = len(data["images"])
    if not training:
        return torch.arange(n, device=DEVICE)
    if cfg["room_balance"]:      # half the draws from room A, half from room B (with replacement)
        ia, ib, half = data["idx_a"], data["idx_b"], n // 2
        order = torch.cat([ia[torch.randint(len(ia), (half,), device=DEVICE)],
                           ib[torch.randint(len(ib), (n - half,), device=DEVICE)]])
        return order[torch.randperm(n, device=DEVICE)]
    return torch.randperm(n, device=DEVICE)


def train_epoch(model, data, opt, cfg, yolo, bs=128):
    model.train()
    total, count = 0.0, 0
    order = epoch_order(data, True, cfg)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        images, labels, boxes = augment(data["images"][idx], data["labels"][idx], data["boxes"][idx], cfg)
        if yolo:
            batch = M.slots_to_yolo_targets(labels, boxes)
            loss, _ = model.det.loss(batch, model(images))
            loss = loss.sum() / images.shape[0]
        else:
            logits, raw = model(images)
            loss = slot_loss(logits, decode_boxes(raw), labels, boxes, cfg, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if yolo:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        total += loss.item() * len(idx)
        count += len(idx)
    if yolo and hasattr(getattr(model.det, "criterion", None), "update"):
        model.det.criterion.update()                     # YOLO26: one-to-many / one-to-one loss schedule
    return total / count


@torch.no_grad()
def predict(model, images, yolo=False, conf=YOLO_CONF_TRAIN, bs=256):
    """-> class logits (N x 8) and boxes in pixels (N x 8), CPU. YOLO: detections converted to the slot format."""
    model.eval()
    logits, boxes = [], []
    for s in range(0, len(images), bs):
        x = images[s:s + bs]
        if yolo:
            lg, bx = M.yolo_to_slots(M.detections(model, model(x), conf), len(x), x.device)
        else:
            lg, raw = model(x)
            bx = decode_boxes(raw)
        logits.append(lg.float().cpu())
        boxes.append(bx.float().cpu())
    return torch.cat(logits), torch.cat(boxes)


@torch.no_grad()
def yolo_raw_detections(model, images, bs=256):
    model.eval()
    out = []
    for s in range(0, len(images), bs):
        out += [d.cpu() for d in M.detections(model, model(images[s:s + bs]), conf=min(YOLO_CONF_GRID))]
    return out


def evaluate(model, split, yolo=False, conf=YOLO_CONF_TRAIN):
    lg, bx = predict(model, split["t"]["images"], yolo, conf)
    return lg, bx, compute_metrics(lg, bx, split["t"]["labels"].cpu(), split["t"]["boxes"].cpu())


def val_metrics(model, arrays, cfg, yolo):
    if cfg["room_balance"]:      # each room counts equally in the checkpoint rule
        parts = [evaluate(model, arrays["val_" + r], yolo)[2] for r in ("A", "B")]
        return {k: (parts[0][k] + parts[1][k]) / 2 for k in ("accuracy", "rmse")}
    return evaluate(model, arrays["val"], yolo)[2]


def choose_conf(model, split):
    """YOLO: confidence threshold with the highest validation accuracy (ties: lower RMSE)."""
    dets = yolo_raw_detections(model, split["t"]["images"])
    labels, boxes = split["t"]["labels"].cpu(), split["t"]["boxes"].cpu()
    best = None
    for c in YOLO_CONF_GRID:
        lg, bx = M.yolo_to_slots([d[d[:, 4] >= c] for d in dets], len(dets))
        m = compute_metrics(lg, bx, labels, boxes)
        key = (-round(m["accuracy"], 6), m["rmse"])
        if best is None or key < best[0]:
            best = (key, c)
    return best[1]


def train_run(name, arrays, cfg, seed, lr, label, pretrained):
    set_seed(seed)
    yolo = M.is_yolo(name)
    model = M.build_model(name, pretrained, cfg["median"], EPOCHS, arch_of(cfg))
    model.prep.set_stats(*cfg["norm"])
    model = model.to(DEVICE)
    if isinstance(model, M.BaselineNet):
        model.backbone.to(memory_format=torch.channels_last)
    if name == "thermalnet":
        groups = [{"params": list(model.parameters()), "lr": lr}]
    else:
        groups = [{"params": model.backbone_parameters(), "lr": lr}, {"params": model.head_parameters(), "lr": HEAD_LR}]
    opt = torch.optim.Adam(groups, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=ETA_MIN)
    best, state, best_epoch, stale, hist = float("inf"), None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, arrays["train"]["t"], opt, cfg, yolo)
        va = val_metrics(model, arrays, cfg, yolo)
        sched.step()
        hist.append({"epoch": epoch, "train_loss": loss, "val_accuracy": va["accuracy"], "val_rmse": va["rmse"]})
        improved = va["accuracy"] >= 0.98 and va["rmse"] < best - 0.005
        if improved:
            best, best_epoch, stale = va["rmse"], epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif best_epoch:
            stale += 1
        print(f"[{label}] epoch {epoch:02d}/{EPOCHS} train loss {loss:.4f} | val acc {va['accuracy']:.4f} "
              f"rmse {va['rmse']:.3f}{'  *' if improved else ''}  ({time.time() - t0:.0f}s)", flush=True)
        if not np.isfinite(loss):
            print(f"[{label}] loss is not finite, stopping this run", flush=True)
            break
        if stale >= PATIENCE:
            print(f"[{label}] early stop at epoch {epoch}", flush=True)
            break
    qualified = state is not None
    if not qualified:                 # rule never met: keep the last epoch
        state, best_epoch = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, len(hist)
    model.load_state_dict(state)
    conf = choose_conf(model, arrays["val"]) if yolo else None
    va = evaluate(model, arrays["val"], yolo, conf or YOLO_CONF_TRAIN)[2]
    return {"model": model, "state": state, "best_epoch": best_epoch, "qualified": qualified, "history": hist,
            "seconds": time.time() - t0, "val": va, "conf": conf}


def arch_of(cfg):
    """ThermalNet architecture switches of a run config (None for the baselines)."""
    return {k: cfg[k] for k in (*ARCH_DEFAULT, "contrast_floor") if k in cfg} or None


def gflops(model):
    model.eval()
    amp = getattr(model, "amp", None)
    if amp is not None:
        model.amp = False
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(20 + torch.zeros(1, 1, SENSOR_H, SENSOR_W, device=DEVICE))
    if amp is not None:
        model.amp = amp
    return counter.get_total_flops() / 1e9


# ----------------------------------------------------------------------------- saving
def finish_seed(out, name, tag, seed, run, lr, cfg, arrays, pretrained):
    model, yolo = run["model"], M.is_yolo(name)
    out.mkdir(parents=True, exist_ok=True)
    conf = run["conf"] or YOLO_CONF_TRAIN
    lg, bx, test = evaluate(model, arrays["test"], yolo, conf)
    t = arrays["test"]
    rooms = by_room(lg, bx, t["labels"], t["boxes"], t["room"])
    np.savez_compressed(out / f"seed{seed}_pred.npz", logits=lg.numpy(), boxes=bx.numpy(), labels=t["labels"],
                        target=t["boxes"], room=t["room"], scene=t["scene"], sample_id=t["sample_id"],
                        recording_key=t["recording_key"])
    inf = None
    if arrays["inference"] is not None:
        il, ib, inf = evaluate(model, arrays["inference"], yolo, conf)
        i = arrays["inference"]
        np.savez_compressed(out / f"seed{seed}_inference_pred.npz", logits=il.numpy(), boxes=ib.numpy(),
                            labels=i["labels"], target=i["boxes"], sample_id=i["sample_id"],
                            recording_key=i["recording_key"])
    meta = {"model": name, "display_name": M.DISPLAY[name], "tag": tag, "seed": seed, "lr": lr,
            "head_lr": None if name == "thermalnet" else HEAD_LR, "pretrained": pretrained,
            "cfg": {k: v for k, v in cfg.items()}, "conf": run["conf"],
            "parameters": parameter_count(model), "gflops": gflops(model)}
    torch.save({**meta, "state_dict": run["state"]}, out / f"seed{seed}.pt")
    result = {**meta, "best_epoch": run["best_epoch"], "qualified": run["qualified"], "train_seconds": run["seconds"],
              "sizes": {k: (len(v["t"]["images"]) if v else 0) for k, v in arrays.items() if k in
                        ("train", "val", "test", "inference")},
              "val": run["val"], "test": test, "test_by_room": rooms, "inference": inf, "history": run["history"]}
    (out / f"seed{seed}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"[{tag}] seed {seed} TEST acc {test['accuracy']:.4f} rmse {test['rmse']:.3f} IoU {test['mean_iou']:.3f} "
          f"count {test['count_accuracy']:.4f}" + (f" | inference acc {inf['accuracy']:.4f}" if inf else "")
          + f" | epoch {run['best_epoch']} lr {lr:g}" + (f" conf {run['conf']}" if run["conf"] else ""), flush=True)


def selection_key(trial):
    return (0, trial["val_rmse"]) if trial["qualified"] else (1, -trial["val_accuracy"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=M.ALL_MODELS)
    p.add_argument("--tag", default=None, help="output folder name (default: the model name)")
    p.add_argument("--out-root", default=str(RUNS))
    p.add_argument("--seeds", nargs="*", type=int, default=[7, 8, 9])
    p.add_argument("--lrs", nargs="*", type=float, default=None, help="learning rates to try (default: models.LR_GRID)")
    p.add_argument("--scratch", action="store_true", help="no pretrained weights (ImageNet / COCO)")
    p.add_argument("--no-median", action="store_true")
    p.add_argument("--no-smooth", action="store_true")
    p.add_argument("--no-shift", action="store_true")
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--no-coords", action="store_true", help="ThermalNet: no coordinate maps (ablation)")
    p.add_argument("--no-fusion", action="store_true", help="ThermalNet: no multi-scale fusion (ablation)")
    p.add_argument("--no-dw", action="store_true", help="ThermalNet: standard 3x3 instead of depthwise-separable")
    p.add_argument("--no-se", action="store_true", help="ThermalNet: no squeeze-excitation (ablation)")
    p.add_argument("--gain", type=float, default=0.5, help="contrast gain range a: g ~ U(1-a, 1+a); 0 = off")
    p.add_argument("--slot-free", action="store_true", help="order-invariant loss for single-person frames")
    p.add_argument("--holdout", choices=list(HOLDOUTS), default=None)
    p.add_argument("--cv-fold", type=int, default=None)
    p.add_argument("--cv-k", type=int, default=5)
    p.add_argument("--room-balance", action="store_true")
    p.add_argument("--contrast-floor", type=float, default=0.0,
                   help="ThermalNet: per-frame contrast normalization, frame / max(98th pct - median, floor C); 0 = off")
    p.add_argument("--epochs", type=int, default=None,
                   help=f"default: {THERMALNET_EPOCHS} for ThermalNet (main.THERMALNET_EPOCHS), {EPOCHS} otherwise")
    p.add_argument("--smoke", type=int, default=0, help=argparse.SUPPRESS)              # code tests: N frames/split
    a = p.parse_args()
    assert torch.cuda.is_available(), "GPU required"
    globals()["EPOCHS"] = a.epochs or (THERMALNET_EPOCHS if a.model == "thermalnet" else EPOCHS)
    arch_flags = {"coords": not a.no_coords, "fusion": not a.no_fusion, "dw": not a.no_dw, "se": not a.no_se}
    if a.model != "thermalnet" and not all(arch_flags.values()):
        p.error("--no-coords / --no-fusion / --no-dw / --no-se apply to ThermalNet only")
    if a.contrast_floor > 0 and (a.model != "thermalnet" or a.no_median):
        p.error("--contrast-floor applies to ThermalNet with median subtraction only")
    if M.is_yolo(a.model) and a.slot_free:
        p.error("--slot-free does not apply to YOLO (detections have no slots)")
    tag = a.tag or (a.model + ("_scratch" if a.scratch else ""))
    out = Path(a.out_root) / tag
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in a.seeds if not (out / f"seed{s}.json").exists()]
    if not todo:
        print(f"[{tag}] already done: seeds {a.seeds}")
        return
    pretrained = not a.scratch
    cfg = {"median": not a.no_median, "smooth": not (a.no_smooth or a.slot_free), "shift": not a.no_shift,
           "noise": not a.no_noise, "flip": not a.no_flip, "gain": a.gain,
           "slot_free": a.slot_free, "holdout": a.holdout, "cv_fold": a.cv_fold, "cv_k": a.cv_k,
           "room_balance": a.room_balance, "epochs": EPOCHS}
    if a.model == "thermalnet":
        cfg.update(arch_flags)
    if a.contrast_floor > 0:
        cfg["contrast_floor"] = a.contrast_floor
    arrays, norm = build_arrays(DEVICE, a.holdout, a.cv_fold, a.cv_k, cfg["median"], a.contrast_floor)
    cfg["norm"] = norm
    if a.contrast_floor > 0:      # noise is added in deg C: keep its size as in the fixed normalization
        cfg["noise_c"] = norm_stats(arrays["train"]["t"]["images"].cpu().numpy(), True)[1]
    if a.smoke:
        for k in ("train", "val", "test", "inference"):
            s = arrays[k]
            if s is None:
                continue
            s["t"] = {q: v[:a.smoke] for q, v in s["t"].items()}
            for q in ("labels", "boxes", "sample_id", "room", "scene", "recording_key"):
                s[q] = s[q][:a.smoke]
    if a.room_balance:
        is_a = torch.from_numpy(arrays["train"]["room"] == "A").to(DEVICE)
        arrays["train"]["t"]["idx_a"] = torch.nonzero(is_a).squeeze(1)
        arrays["train"]["t"]["idx_b"] = torch.nonzero(~is_a).squeeze(1)
        for r in ("A", "B"):
            m = torch.from_numpy(arrays["val"]["room"] == r).to(DEVICE)
            arrays["val_" + r] = {"t": {k: v[m] for k, v in arrays["val"]["t"].items()}}
    grid = a.lrs or M.LR_GRID[a.model]
    print(f"[{tag}] model {a.model} ({M.DISPLAY[a.model]}), seeds to train {todo}, learning rates {grid}, "
          f"pretrained {pretrained and a.model != 'thermalnet'}", flush=True)

    # learning rate: searched on the first seed (validation set only); each trial is saved as soon as it ends
    first = a.seeds[0]
    if len(grid) == 1:
        lr = grid[0]
    else:
        search_file = out / "lr_search.json"
        trials = json.loads(search_file.read_text()) if search_file.exists() else {}
        for g in grid:
            if f"{g:g}" in trials:
                continue
            run = train_run(a.model, arrays, cfg, first, g, f"{tag} lr={g:g}", pretrained)
            trials[f"{g:g}"] = {"lr": g, "val_rmse": run["val"]["rmse"], "val_accuracy": run["val"]["accuracy"],
                                "qualified": run["qualified"], "best_epoch": run["best_epoch"]}
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": run["state"], "best_epoch": run["best_epoch"], "qualified": run["qualified"],
                        "history": run["history"], "seconds": run["seconds"], "val": run["val"], "conf": run["conf"]},
                       out / f"trial_lr{g:g}.pt")
            search_file.write_text(json.dumps(trials, indent=1), encoding="utf-8")
            print(f"[{tag}] lr {g:g}: val RMSE {run['val']['rmse']:.3f} acc {run['val']['accuracy']:.3f} "
                  f"epoch {run['best_epoch']}", flush=True)
            del run
            torch.cuda.empty_cache()
        lr = min(trials.values(), key=selection_key)["lr"]
        print(f"[{tag}] chosen learning rate {lr:g}", flush=True)
        if first in todo:             # the first seed is the winning trial: test it, no retraining
            ck = torch.load(out / f"trial_lr{lr:g}.pt", map_location="cpu", weights_only=False)
            model = M.build_model(a.model, False, cfg["median"], EPOCHS, arch_of(cfg))
            model.load_state_dict(ck["state_dict"])
            run = {"model": model.to(DEVICE), "state": ck["state_dict"], "best_epoch": ck["best_epoch"],
                   "qualified": ck["qualified"], "history": ck["history"], "seconds": ck["seconds"],
                   "val": ck["val"], "conf": ck["conf"]}
            finish_seed(out, a.model, tag, first, run, lr, cfg, arrays, pretrained)
            todo.remove(first)
            del run, model
        for g in grid:               # trial weights are no longer needed
            (out / f"trial_lr{g:g}.pt").unlink(missing_ok=True)
    for seed in todo:
        run = train_run(a.model, arrays, cfg, seed, lr, f"{tag} seed={seed}", pretrained)
        finish_seed(out, a.model, tag, seed, run, lr, cfg, arrays, pretrained)
        del run
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
