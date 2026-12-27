"""Every training run of the paper: (block, tag, model, flags, seeds). Used by experiments.py (training) and
score.py (tables). All runs write to runs/<tag>/.

Choices carried over from the earlier whole-dataset experiments (12-output model):
  * recipe = mirror + contrast gain + shift + noise + median subtraction + slot smoothing (best box RMSE);
  * input is the single thermal channel only;
  * ThermalNet = v2-DW (main.py): depthwise-separable residual blocks, fixed
    coordinate maps inside the network, multi-scale fusion, squeeze-excitation; trained 30 epochs
    (main.THERMALNET_EPOCHS). runs/thermalnet = the three v2-DW seeds of the paper (same recipe and split; origin in the
    "trained_on" field of each seed<N>.json), scored on the same PC as every other run (AMD Ryzen 5 3600, NVIDIA
    GeForce RTX 4060 Ti). Block 10 also ablates the four architecture parts;
  * coordinate attention, weight averaging and distillation gave no significant gain and are dropped;
  * held-out recordings: mirror and gain did not help, so Table III compares the plain recipe with the final one.
"""
SEEDS = [7, 8, 9]
HOLDOUT_SEEDS = [7, 8]
COMPACT = ["mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0", "rexnet_100", "resnet18", "shufflenet_v2_x1_0"]
VGG = ["vgg16", "vgg19"]
YOLO = ["yolov8n", "yolo11n", "yolo26n"]
SCRATCH = ["mobilenet_v3_small", "shufflenet_v2_x1_0", "resnet18"]
TABLE1 = ["thermalnet", *VGG, *COMPACT, *YOLO]
HOLDOUT_GROUPS = ["dual_loc1", "dual_loc2", "single_new", "single_old"]
PLAIN = ["--no-flip", "--gain", "0"]                     # no mirror, no contrast gain

ABLATIONS = [  # (tag, flags, label in Table II)
    ("ablation_no_smooth", ["--no-smooth"], "No slot smoothing"),
    ("ablation_no_median", ["--no-median"], "No median subtraction"),
    ("ablation_no_aug", ["--no-shift", "--no-noise"], "No shift or noise augm."),
    ("ablation_no_mirror", ["--no-flip"], "No mirror"),
    ("ablation_no_gain", ["--gain", "0"], "No contrast gain"),
    ("ablation_no_mirror_gain", PLAIN, "No mirror, no gain"),
    ("ablation_no_dw", ["--no-dw"], "Standard 3x3 conv. (no depthwise)"),
    ("ablation_no_fusion", ["--no-fusion"], "No multi-scale fusion"),
    ("ablation_no_se", ["--no-se"], "No squeeze-excitation"),
    ("ablation_no_coords", ["--no-coords"], "No coordinate maps"),
]
HOLDOUT_VARIANTS = {"plain": PLAIN, "final": []}
# Per-frame contrast normalization (train.py --contrast-floor): an extra experiment, NOT used in the paper and not
# part of runs() in this repository. It was tried: per-frame contrast normalization (main.InputNorm) against the
# low person contrast of the room-A east/west/centre recordings. Floor 1.0 C: above the spread of empty room-A frames
# (98th percentile - median about 0.7 C) and below that of nearly all person frames (5th percentile 1.2 C).
# Compared with the final recipe: held-out groups (holdout_final_*), five-fold CV (cv5_fold*), time split (thermalnet).
CONTRAST_FLOOR = 1.0
CONTRAST = ["--contrast-floor", f"{CONTRAST_FLOOR:g}"]
CONTRAST_VARIANTS = {"contrast": CONTRAST, "contrastrb": CONTRAST + ["--room-balance"]}


def runs():
    """(block, tag, model, flags, seeds) in the order they are trained."""
    r = [("block05_thermalnet", "thermalnet", "thermalnet", [], SEEDS)]
    r += [("block06_backbones", m, m, [], SEEDS) for m in COMPACT]
    r += [("block07_yolo", m, m, [], SEEDS) for m in YOLO]
    r += [("block08_vgg", m, m, [], SEEDS) for m in VGG]
    r += [("block09_scratch", m + "_scratch", m, ["--scratch"], SEEDS) for m in SCRATCH]
    r += [("block10_ablation", t, "thermalnet", f, SEEDS) for t, f, _ in ABLATIONS]
    r += [("block11_slot_free", "slot_free", "thermalnet", ["--slot-free"], SEEDS)]
    r += [("block12_room_balanced", "room_balanced", "thermalnet", ["--room-balance"], SEEDS)]
    r += [("block13_holdout", f"holdout_{v}_{g}", "thermalnet", f + ["--holdout", g], HOLDOUT_SEEDS)
          for g in HOLDOUT_GROUPS for v, f in HOLDOUT_VARIANTS.items()]
    r += [("block14_cv", f"cv5_fold{k}", "thermalnet", ["--cv-fold", str(k)], SEEDS) for k in range(5)]
    return r


TRAIN_BLOCKS = list(dict.fromkeys(b for b, *_ in runs()))
