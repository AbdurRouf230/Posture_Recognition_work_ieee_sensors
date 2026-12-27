"""Whole dataset (rooms A + B): splits, raw frames on the GPU, normalization statistics, the inference set.

Frames stay in deg C (the raw thermal array of the CSV); every model normalizes them itself (main.InputNorm).
Splits (same rules as the earlier experiments):
  * time split: per recording, by time, 70 / 10 / 20 % train / val / test
  * held-out group (--holdout): every recording of the group is test; other recordings with people 87.5 / 12.5 %
    train / val (same 70:10 ratio); empty-room recordings keep the time split
  * cross-validation (--cv-fold k): recordings dealt into k folds (room-B parts of one session together); fold k is
    test, the rest 87.5 / 12.5 % train / val by time
The 2,748 human-checked room-B frames (inference set) are never in train / val / test.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from main import BOX_COLUMNS, CONTRAST_Q, PIXEL_COLUMNS, SENSOR_H, SENSOR_W, encode_targets

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
DATA = WD / "data"                                # see data/README.md

HOLDOUTS = {
    "dual_loc1": lambda g, s: g == "Dual_Person" and "Location_1" in s,
    "dual_loc2": lambda g, s: g == "Dual_Person" and "Location_2" in s,
    "single_new": lambda g, s: g == "Single_Person_New",
    "single_old": lambda g, s: g == "Single_Person_Old",
}


STR_COLUMNS = ["sample_id", "group", "scene", "frame_number", "class_name", "left_state_code", "right_state_code",
               "room", "label_source", "recording_key"]


def _load(labels_csv, frame_files):
    """Labels (CSV) + temperatures (npz, 24 x 32 deg C) -> one table: metadata, boxes and px0..px767 per frame."""
    meta = pd.read_csv(DATA / labels_csv, dtype={c: str for c in STR_COLUMNS}, keep_default_na=False)
    temps, ids = [], []
    for f in frame_files:
        with np.load(DATA / f) as z:
            temps.append(z["temperature_c"].reshape(len(z["temperature_c"]), -1))
            ids.append(z["sample_id"])
    if not np.array_equal(np.concatenate(ids), meta["sample_id"].to_numpy().astype(str)):
        raise ValueError(f"{labels_csv}: frame files are not in label order")
    px = pd.DataFrame(np.concatenate(temps).astype(np.float32), columns=PIXEL_COLUMNS, index=meta.index)
    return pd.concat([meta.drop(columns=["time_split"], errors="ignore"), px], axis=1)


def load_table():
    """The 88,417 frames of train / val / test (both rooms)."""
    return _load("frames_labels.csv.gz", sorted(f.name for f in DATA.glob("frames_part*.npz")))


def load_inference_table():
    """The 2,748 human-checked room-B frames (never in train / val / test)."""
    return _load("inference_labels.csv.gz", ["inference_frames.npz"])


def _ordered_ids(part):
    return part.sort_values("frame_number", key=lambda s: s.astype(int))["sample_id"].tolist()


def cv_unit(key):
    """Room-B parts of one session stay in the same fold."""
    if not key.startswith(("Dual_person__", "No_Person__", "SIngle_person__")):
        return key                                   # room A: one recording = one unit
    name = key.split("__")[-1]
    name = re.sub(r"-part-2$", "", name)
    name = re.sub(r"^(Sit-left-front)-\d$", r"\1", name)
    return key.rsplit("__", 1)[0] + "__" + name


def cv_fold_map(table, k=5):
    """recording_key -> fold. Units sorted within (room, class) and dealt round-robin: every fold has both rooms and
    every class as far as the counts allow."""
    rec = table.groupby("recording_key").agg(room=("room", "first"), cls=("class_name", lambda c: c.mode()[0]))
    rec["unit"] = [cv_unit(key) for key in rec.index]
    units = rec.groupby("unit").agg(room=("room", "first"), cls=("cls", "first"))
    unit_fold, i = {}, 0
    for room in ("A", "B"):
        for cls in ("No person", "Single Person", "Dual Person"):
            for u in sorted(units.index[(units.room == room) & (units.cls == cls)]):
                unit_fold[u] = i % k
                i += 1
    return {key: unit_fold[u] for key, u in rec["unit"].items()}


def split_ids(table, holdout=None, cv_fold=None, cv_k=5):
    train, val, test = set(), set(), set()
    if cv_fold is not None:
        fmap = cv_fold_map(table, cv_k)
        for key, part in table.groupby("recording_key", sort=False):
            ids = _ordered_ids(part)
            if fmap[key] == cv_fold:
                test.update(ids)
            else:
                cut = int(len(ids) * 0.875)
                train.update(ids[:cut]); val.update(ids[cut:])
        return train, val, test
    for (group, scene), part in table.groupby(["group", "scene"], sort=False):
        ids = _ordered_ids(part)
        n = len(ids)
        if holdout and HOLDOUTS[holdout](group, scene):
            test.update(ids)
            continue
        if holdout and group != "No person":
            cut = int(n * 0.875)
            train.update(ids[:cut]); val.update(ids[cut:])
            continue
        a, b = int(n * 0.70), int(n * 0.70) + int(n * 0.10)
        train.update(ids[:a]); val.update(ids[a:b]); test.update(ids[b:])
    return train, val, test


def frames(part):
    return part[PIXEL_COLUMNS].to_numpy(np.float32).reshape(-1, 1, SENSOR_H, SENSOR_W)


def norm_stats(raw, use_median=True, contrast_floor=0.0):
    """Mean and SD of the (median-subtracted) training frames: the model's fixed normalization. With
    contrast_floor > 0 the frames are first divided by max(98th percentile - median, floor), as in main.InputNorm."""
    x = raw.reshape(len(raw), -1).astype(np.float64)
    if use_median:
        x = x - np.median(x, axis=1, keepdims=True)
    if contrast_floor > 0:
        x = x / np.maximum(np.quantile(x, CONTRAST_Q, axis=1, keepdims=True), contrast_floor)
    return float(x.mean()), float(x.std())


def to_split(part, device):
    """One split: raw frames, 8-value targets and boxes on the GPU; ids, rooms and scenes on the host."""
    return {
        "t": {"images": torch.from_numpy(frames(part).copy()).to(device),
              "labels": torch.from_numpy(encode_targets(part)).to(device),
              "boxes": torch.from_numpy(part[BOX_COLUMNS].to_numpy(np.float32)).to(device)},
        "labels": encode_targets(part), "boxes": part[BOX_COLUMNS].to_numpy(np.float32),
        "sample_id": part["sample_id"].to_numpy().astype(str), "room": part["room"].to_numpy().astype(str),
        "scene": part["scene"].to_numpy().astype(str), "recording_key": part["recording_key"].to_numpy().astype(str),
    }


def build_arrays(device, holdout=None, cv_fold=None, cv_k=5, use_median=True, contrast_floor=0.0):
    """-> {"train", "val", "test", "inference"} splits and (mean, std) of the training frames."""
    table = load_table()
    train_ids, val_ids, test_ids = split_ids(table, holdout, cv_fold, cv_k)
    arrays = {}
    for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        part = table.loc[table["sample_id"].isin(ids)]
        if name == "train":
            part = part.sample(frac=1.0, random_state=7)
        arrays[name] = to_split(part, device)
    mean, std = norm_stats(arrays["train"]["t"]["images"].cpu().numpy(), use_median, contrast_floor)
    inf = load_inference_table()
    if cv_fold is not None:            # only frames of the held-out recordings (never seen by this model)
        fmap = cv_fold_map(table, cv_k)
        inf = inf.loc[inf["recording_key"].map(fmap) == cv_fold]
    elif holdout:                      # recordings of a held-out group only
        keep = [HOLDOUTS[holdout](g, s) for g, s in zip(inf["group"], inf["scene"])]
        inf = inf.loc[keep]
    arrays["inference"] = to_split(inf.reset_index(drop=True), device) if len(inf) else None
    del table                                      # host memory: frames are kept on the GPU only
    sizes = {k: (len(v["t"]["images"]) if v else 0) for k, v in arrays.items()}
    print(f"splits {sizes} | normalization mean {mean:.4f} std {std:.4f} (median {'on' if use_median else 'off'}"
          + (f", contrast floor {contrast_floor:g} C" if contrast_floor > 0 else "") + ")", flush=True)
    return arrays, (mean, std)
