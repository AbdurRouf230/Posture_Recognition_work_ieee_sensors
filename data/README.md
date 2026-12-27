# Dataset

MLX90640 thermopile frames (32×24 elements, Waveshare MLX90640-D55 module, 55°×35° field of view) of zero to two
people standing, sitting, or lying, recorded in two rooms (A and B), 59 recordings in total. Each frame is stored as
768 temperatures in degrees Celsius. The recordings were made with the informed consent of all participants; the data
contain no images or names of people (persons are named "Person A/B" or "Object 1/2").

## Files

| File | Frames | Content |
|---|---|---|
| `frames_labels.csv.gz` | 88,417 | one row per frame: metadata, labels, boxes, and the paper's time split |
| `frames_part1.npz` ... `frames_part4.npz` | 88,417 | `temperature_c` (N × 24 × 32, float32, °C) and `sample_id`, in the same row order as the CSV |
| `inference_labels.csv.gz` | 2,748 | human-checked room-B frames (labels as above, no split column) |
| `inference_frames.npz` | 2,748 | their temperatures |

Rooms: A has 8,663 frames (33 recordings, every frame labelled by hand), B has 79,754 frames (26 recordings).
The inference set is never part of train / validation / test, but it comes from the same room-B recordings.

## Columns of the label files

| Column | Meaning |
|---|---|
| `sample_id` | unique frame id (also in the `.npz` files) |
| `time_split` | `train` / `val` / `test`: per recording, the first 70 % of frames by time, the next 10 %, and the last 20 % (61,866 / 8,815 / 17,736 frames) |
| `group`, `scene`, `recording_key` | recording group, scene, and recording name |
| `frame_number` | frame index within the recording |
| `class_name` | `No person`, `Single Person`, or `Dual Person` |
| `left_state_code`, `right_state_code` | posture in the left / right image half: `100` standing, `010` sitting, `001` lying, `000` empty |
| `room` | `A` or `B` |
| `label_source` | `manual` (room A, hand-labelled), `auto_keyframe` (room B, automatically accepted key frames), `blob` (room B, boxes from the warm-blob detector); see the paper, Sec. III |
| `row` | frame position in the room-B export (`-1` in room A) |
| `left_xmin` ... `right_ymax` | box corners of the left and right slot in sensor pixels (x in 0–32, y in 0–24); all zero for an empty slot |

A single person is stored in the left slot when the box centre is at x < 16 and in the right slot otherwise; with two
people, the left person is in the left slot.

## Loading

```python
import numpy as np, pandas as pd

labels = pd.read_csv("data/frames_labels.csv.gz", dtype=str, keep_default_na=False)
temps = np.concatenate([np.load(f"data/frames_part{i}.npz")["temperature_c"] for i in range(1, 5)])
# temps[i] is the 24 x 32 frame of labels.iloc[i]
```

`load_table()` in `src/data.py` does the same and returns the table the training code uses.
