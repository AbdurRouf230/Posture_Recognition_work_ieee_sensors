"""Dataset numbers of the paper (Sec. III), computed from the released data in data/.  ->  results/dataset_stats.json

The paper counts 91,295 frames: the 88,417 frames of train / validation / test, the 2,748-frame inference set, and 130
room-B frames on which the warm-blob detector did not find the annotated number of people (115 single-person, 15
dual-person). Those 130 frames have no boxes and are not part of the release, so the class and posture totals below are
given both for the released frames and with the 130 frames added.

usage (from src/):  python dataset_stats.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import data as D

ROOT = Path(__file__).resolve().parents[1]
LEFT_OUT = {"frames": 130, "Single Person": 115, "Dual Person": 15}      # room B, see the docstring
POSTURE = {"100": "standing", "010": "sitting", "001": "lying"}
PX = [f"px{i}" for i in range(768)]


def main():
    t, inf = D.load_table(), D.load_inference_table()
    every = pd.concat([t, inf], ignore_index=True)
    classes = every.class_name.value_counts().to_dict()
    halves = pd.concat([every.left_state_code, every.right_state_code]).map(POSTURE).value_counts().to_dict()
    split = pd.read_csv(ROOT / "data" / "frames_labels.csv.gz", usecols=["time_split"]).time_split
    test = t[split.to_numpy() == "test"]

    v = t[PX].to_numpy(np.float32)
    med = np.median(v, axis=1)
    ambient = pd.Series(med, index=t.index).groupby(t.recording_key).mean()

    # warmest pixel of each labelled box above the frame median, mean per posture (both rooms, both slots)
    grid = v.reshape(-1, 24, 32)
    warm = {p: [] for p in POSTURE.values()}
    width = {}
    for side in ("left", "right"):
        b = t[[f"{side}_xmin", f"{side}_ymin", f"{side}_xmax", f"{side}_ymax"]].to_numpy(np.float32)
        code = t[f"{side}_state_code"].to_numpy()
        for i in np.flatnonzero(code != "000"):
            x0, y0, x1, y1 = b[i].round().astype(int)
            if x1 > x0 and y1 > y0:
                warm[POSTURE[code[i]]].append(grid[i, y0:y1, x0:x1].max() - med[i])
    room_a = t[t.room == "A"]
    room_a_single = room_a[room_a.class_name == "Single Person"]
    for code, name in POSTURE.items():
        g = room_a_single
        w = np.concatenate([(g.left_xmax - g.left_xmin)[g.left_state_code == code],
                            (g.right_xmax - g.right_xmin)[g.right_state_code == code]])
        width[f"room A single person {name}"] = float(np.mean(w)) if len(w) else None

    out = {
        "released_frames": {"train_val_test": len(t), "inference_set": len(inf), "total": len(every)},
        "frames_with_left_out_130": len(every) + LEFT_OUT["frames"],
        "classes_released": classes,
        "classes_with_left_out_130": {k: v + LEFT_OUT.get(k, 0) for k, v in classes.items()},
        "posture_halves_released": halves,
        "rooms_train_val_test": t.room.value_counts().to_dict(),
        "recordings_per_room": every.groupby("room").recording_key.nunique().to_dict(),
        "time_split": split.value_counts().to_dict(),
        "test_classes": test.class_name.value_counts().to_dict(),
        "test_frames_room_A": int((test.room == "A").sum()),
        "ambient_median_c_per_recording": [float(ambient.min()), float(ambient.max())],
        "warmest_box_pixel_above_median_c": {k: float(np.mean(x)) for k, x in warm.items()},
        "room_A_mean_box_width_px": {k: v for k, v in width.items() if k.startswith("room A")},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "dataset_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
