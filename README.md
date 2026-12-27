# Joint People Counting, Posture Classification, and Localization on a 32-by-24 Thermopile Array

Dataset, code, trained models, all results, and the ESP32-S3 deployment of the paper

> A. Rouf, A. Yasin, S. M. Haa-mim, M. R. Uddin, and R. Hasan, "Joint People Counting, Posture Classification, and
> Localization on a 32-by-24 Thermopile Array With a Compact Multitask Convolutional Network," manuscript prepared for the
> *IEEE Sensors Journal*. (The full citation will be added after publication.)

![Graphical abstract](results/paper_figures/fig_graphical_abstract.png)

**ThermalNet** is a convolutional network with 228,240 parameters. From one 32×24 frame of a Melexis MLX90640
thermopile array (768 temperatures in °C) it returns, for each image half, whether a person is present, the posture of
that person (standing, sitting, or lying), and a bounding box. It is trained from scratch, without pretraining.

| Result (test set of the time-based split, mean ± SD over three seeds) | Value |
|---|---|
| Per-half accuracy | 98.44 ± 0.17 % (most accurate of eight ImageNet-pretrained backbones: 98.52 %) |
| Box root-mean-square error | 1.16 ± 0.02 px, the lowest mean of twelve networks (incl. YOLOv8n, YOLO11n, YOLO26n) |
| 8-bit model on a Seeed Studio XIAO ESP32-S3 | 345 kB, 136.1 ms per frame, 39–108 mJ per frame, same decisions as on the PC |
| Held-out recordings / five-fold cross-validation by recording | 52–88 % / 87.09 ± 1.08 % |

---

## Contents

```
.
├── data/              the dataset (CC BY 4.0): 88,417 labelled frames + 2,748-frame inference set
├── src/               all Python code: model, data, training, baselines, metrics, scoring, tables, figures
├── runs/              every training run used in the paper: per-seed scores, predictions, checkpoints
├── results/           summaries behind every table, figure, and number of the paper (+ the paper's tables/figures)
├── esp32/             8-bit TensorFlow Lite export, Arduino sketches, board benchmark, board results
├── figures_src/       LaTeX source of Fig. 1
├── notebooks/         notebook that trained the three ThermalNet models of Table I
├── requirements.txt
└── LICENSE            MIT (code); data/LICENSE: CC BY 4.0 (dataset)
```

### `data/`: the dataset

59 recordings of zero to two people standing, sitting, or lying, made in two rooms (A: 33 recordings, sensor at
1.5 m side view or 2.4 m tilted view; B: 26 recordings, sensor at 2.4 m), with a Waveshare MLX90640-D55 module
(55°×35° field of view). Every frame has a class (no person, single person, dual person), the posture of the left and
right image half, and one box per half in sensor pixels.

| File | Frames | Content |
|---|---|---|
| `frames_labels.csv.gz` | 88,417 | labels, boxes, recording, room, label source, and the paper's time split (`time_split`) |
| `frames_part1-4.npz` | 88,417 | `temperature_c` (N×24×32, °C) and `sample_id`, same row order as the CSV |
| `inference_labels.csv.gz`, `inference_frames.npz` | 2,748 | human-checked room-B frames used for on-device evaluation; in no split |

Column definitions and a loading example: [`data/README.md`](data/README.md).

### `src/`: code

| File | Purpose |
|---|---|
| `main.py` | ThermalNet (depthwise-separable residual blocks, coordinate maps, squeeze-excitation, multi-scale fusion), fixed input normalization stored in the weights, output encoding/decoding, loss with slot smoothing. `python main.py` runs a self-check on the data |
| `data.py` | loads `data/`; time-based split, held-out recordings, five-fold cross-validation by recording, room-balanced sampling |
| `train.py` | trains and tests one model on one or more seeds (ThermalNet, the eight ImageNet backbones, the three YOLO detectors) with the paper's augmentation, schedule, and checkpoint rule; flags for every ablation |
| `baselines.py` | VGG16/19, ResNet18, EfficientNet-B0, MobileNetV2, MobileNetV3-Small, ReXNet-1.0, ShuffleNetV2 (one input channel, ×4 upsampling, ThermalNet heads) and YOLOv8n/YOLO11n/YOLO26n (detections mapped to the two slots) |
| `metrics.py` | per-half accuracy, count accuracy, posture F1, detection F1, box RMSE, mean IoU, slot-agnostic scores, midline analysis |
| `plan.py` | the list of all runs of the paper (block, tag, model, flags, seeds) |
| `experiments.py` | runs the plan block by block (`python experiments.py status / train / block <name> / post`) |
| `score.py` | scores all runs → `results/summary.json`, `results/tables.md` (incl. Welch *t*-tests) |
| `paper_numbers.py` | numbers of the text (midline, order-invariant loss, contrast) → `results/paper_numbers.json` |
| `paper_tables.py` | Tables I-III → `results/tables/` |
| `verify_paper_tables.py` | checks Tables I-IV against the paper's copies |
| `journal_figures.py` | Figs. 2-5 and the graphical abstract |
| `dataset_stats.py` | dataset numbers of Sec. III → `results/dataset_stats.json` |
| `perf.py` | single-thread CPU latency of the Table I networks; size of the 32-bit model |
| `figures.py` | quick-look figures of the results (not the paper's layout) |

### `runs/`: trained models and their scores

One folder per run tag of `src/plan.py`, with one set of files per seed:

| File | Content |
|---|---|
| `seed<N>.json` | configuration, learning rate, best epoch, validation / test / per-room / inference-set metrics, training history |
| `seed<N>_pred.npz` | test-set outputs (class logits, boxes, targets, room, recording, sample id) |
| `seed<N>_inference_pred.npz` | outputs on the inference set |
| `seed<N>.pt` | weights + configuration (ThermalNet runs; see below for the baselines) |
| `lr_search.json` | learning-rate trials (baselines) |

| Tags | Paper |
|---|---|
| `thermalnet` | ThermalNet, Table I (seeds 7-9) |
| `vgg16`, `vgg19`, `mobilenet_v2`, `mobilenet_v3_small`, `efficientnet_b0`, `rexnet_100`, `resnet18`, `shufflenet_v2_x1_0` | ImageNet backbones, Table I |
| `yolov8n`, `yolo11n`, `yolo26n` | COCO detectors, Table I |
| `mobilenet_v3_small_scratch`, `shufflenet_v2_x1_0_scratch`, `resnet18_scratch` | backbones trained from scratch, Table I |
| `ablation_no_*` (10 runs) | ablation, Table II |
| `slot_free` | order-invariant loss, Table II and Sec. VI-D |
| `room_balanced` | room-balanced sampling, Table II and Sec. VI-E |
| `holdout_plain_<group>`, `holdout_final_<group>` | held-out room-A recordings, Table III (seeds 7-8) |
| `cv5_fold0` ... `cv5_fold4` | five-fold cross-validation by recording, Sec. VI-E |
| `thermalnet_repeat` | three further ThermalNet runs with the same recipe, Sec. VII (Discussion) |

The checkpoints of the 14 baseline networks (about 900 MB) are not in the repository; their scores and predictions are.
Every ThermalNet checkpoint is included.

The three ThermalNet models of Table I were trained with `notebooks/thermalnet_training_colab.ipynb` (same data, split,
recipe, and 30 epochs as `src/train.py`; see `trained_on` in `runs/thermalnet/seed*.json`). All runs were scored with
the same code on one PC (AMD Ryzen 5 3600, NVIDIA GeForce RTX 4060 Ti).

### `results/`: everything the paper reports

[`results/README.md`](results/README.md) maps every table, figure, and number of the paper to its file and script.
`results/paper_tables/` and `results/paper_figures/` hold the tables and figures exactly as in the paper.

### `esp32/`: on-device inference

The three ThermalNet models converted to fully 8-bit TensorFlow Lite and run with TensorFlow Lite Micro on a XIAO
ESP32-S3 (240 MHz), with ready-to-upload Arduino sketches, the benchmark script, per-operator profiles, and all board
results. See [`esp32/README.md`](esp32/README.md).

---

## Installation

Python 3.11 or newer.

```bash
git clone https://github.com/AbdurRouf230/Posture_Recognition_work_ieee_sensors.git
cd Posture_Recognition_work_ieee_sensors
pip install -r requirements.txt          # PyTorch: pick the build for your GPU from pytorch.org first
```

TensorFlow 2.21 is only needed for `esp32/export_esp32.py` and `esp32/pc_latency.py` (best in a separate
environment). The YOLO baselines download their COCO weights into `weights/` on first use.

## Usage

All commands are run from `src/`.

**Check the data and the model**

```bash
python main.py                  # 228,240 parameters; loads both label files and checks the encoding
python dataset_stats.py         # dataset numbers of Sec. III
```

**Reproduce the paper's tables and numbers from the stored runs (CPU, a few minutes, no training)**

```bash
python score.py                 # -> results/summary.json, tables.md
python paper_numbers.py         # -> results/paper_numbers.json
python paper_tables.py          # -> results/tables/
python verify_paper_tables.py   # Tables I-IV against the paper: all "identical"
python journal_figures.py       # -> results/figures/ (Figs. 2-5, graphical abstract)
```

**Use a trained model**

```python
import torch
from main import PIXEL_COLUMNS, STATE_NAMES, thermalnet_from_cfg, decode_classes, decode_boxes
import data as D

ck = torch.load("../runs/thermalnet/seed7.pt", map_location="cpu", weights_only=False)
net = thermalnet_from_cfg(ck["cfg"])
net.load_state_dict(ck["state_dict"])
net.eval()

frames = D.load_inference_table()[PIXEL_COLUMNS].to_numpy()[:4]        # raw temperatures in deg C
x = torch.tensor(frames).view(-1, 1, 24, 32)                            # normalization is inside the network
with torch.no_grad():
    cls_logits, raw_boxes = net(x)
occupied, posture, count = decode_classes(cls_logits)   # per half: occupied?, posture index; people per frame
boxes = decode_boxes(raw_boxes)                         # (left xmin, ymin, xmax, ymax, right ...) in sensor pixels
print(count[0].item(), [STATE_NAMES[p] if o else "empty" for o, p in zip(occupied[0], posture[0])], boxes[0])
```

**Train (GPU)**

```bash
python train.py --model thermalnet --seeds 7 8 9                                  # Table I, ThermalNet
python train.py --model efficientnet_b0                                            # a backbone (learning-rate search on seed 7)
python train.py --model yolo11n                                                    # a detector
python train.py --model thermalnet --tag ablation_no_smooth --no-smooth            # an ablation
python train.py --model thermalnet --tag holdout_final_dual_loc1 --holdout dual_loc1 --seeds 7 8
python train.py --model thermalnet --tag cv5_fold0 --cv-fold 0
python experiments.py status    # or: python experiments.py train  (the whole plan, long)
```

ThermalNet trains in about 7 s per epoch on an RTX 4060 Ti (30 epochs per seed).

**Run on the ESP32-S3**: see [`esp32/README.md`](esp32/README.md).

## Method in brief

- **Input**: the frame minus its median, divided by fixed training statistics (μ = 0.128 °C, σ = 0.892 °C); no
  resizing.
- **Outputs**: two groups of four class outputs (occupancy, standing, sitting, lying), one per image half, and eight
  box coordinates (left and right box). A single person goes to the left slot when the box centre is at x < 16.
- **Loss**: binary cross-entropy + 5 × weighted squared box error; near x = 16 the box target of a single person is
  shared between the slots (slot smoothing, τ = 0.5 px).
- **Training**: shift ±1 px, mirror with slot swap, contrast gain U(0.5, 1.5), Gaussian noise; Adam, cosine schedule,
  30 epochs; checkpoint with the lowest validation RMSE among epochs with validation accuracy ≥ 0.98.

## License

Code: [MIT License](LICENSE). Dataset (`data/`, `esp32/data/`): [CC BY 4.0](data/LICENSE). Please cite the paper when
you use the data or code.

## Authors

Abdur Rouf, Abbas Yasin, Saklaen Mohammad Haa-mim, Md. Raihan Uddin, and Raqibul Hasan,
Center for Computational & Data Sciences (CCDS), Department of Computer Science and Engineering,
Independent University, Bangladesh (IUB), Dhaka, Bangladesh.

Contact: Abdur Rouf (abdur230rouf@gmail.com). This work was supported by Independent University, Bangladesh (IUB).
