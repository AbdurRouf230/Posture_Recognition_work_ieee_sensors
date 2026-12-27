"""ThermalNet: the paper model (1-channel input, 8-output classifier, 8-output box head).

Architecture: ThermalNet v2-DW (228,240 parameters), chosen over an earlier 793,712-parameter version with standard
convolutions (same accuracy, lower and more stable box error); see the Discussion of the paper.

The model takes the raw thermal array of the CSV (24 x 32 temperatures in deg C, shape B x 1 x 24 x 32).
Its first layer is a fixed (not learned) input normalization, stored in the checkpoint:
    x -> x - median(x of this frame)      (removes the room temperature; can be switched off for the ablation)
      -> (x - train_mean) / train_std     (train_mean / train_std of the training split, set before training)
The input is that single thermal channel only. Inside the network (switches for the ablations, all on by default):
  * coords: two fixed position maps (x, y in [-1, 1]) are appended to the normalized frame (constant buffers, not
    data; the stem is Conv2d(3, 32, 3)); off -> Conv2d(1, 32, 3)
  * dw:     the 3 x 3 convolutions of the residual blocks and of the stride-2 steps are depthwise-separable
            (depthwise 3 x 3 + pointwise 1 x 1); off -> standard 3 x 3 convolutions
  * se:     squeeze-excitation in the residual blocks of stage 2, stage 3 and the merge
  * fusion: stage-1 (24 x 32) and stage-2 (12 x 16) features are brought to 6 x 8 (PixelUnshuffle + 1 x 1 conv) and
            concatenated with stage 3 before the merge
  stage1 32 x 24 x 32 -> stage2 64 x 12 x 16 -> stage3 128 x 6 x 8 -> [fusion] -> merge (1 x 1 conv to 128, dilated
  residual block, residual block) -> the two heads below.

Classifier outputs (one sigmoid each, binary cross-entropy):
    index  0      1         2        3      | 4      5         6        7
           L occ  L stand   L sit    L lie  | R occ  R stand   R sit    R lie
  occ = 1 if a person is in that half (slot), 0 if empty; for an empty half the three posture targets are 0.
  Count = number of occupied halves (0 = no person, 1 = single, 2 = dual); exact for every frame of the whole dataset
  (88,417) and the inference set (2,748).
Box outputs: [xmin, ymin, xmax, ymax] left, then right, decoded as sigmoid * (32, 24, 32, 24, ...); an empty slot is
0, 0, 0, 0. A single person goes in the left slot if the box centre x < 16, else the right; with two people the left
slot holds the person further left.

`python main.py` runs a self-check (parameter count, output shapes, label conversion on the whole dataset).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SENSOR_H, SENSOR_W = 24, 32
PIXEL_COLUMNS = [f"px{i}" for i in range(SENSOR_H * SENSOR_W)]
BOX_COLUMNS = ["left_xmin", "left_ymin", "left_xmax", "left_ymax", "right_xmin", "right_ymin", "right_xmax", "right_ymax"]
BOX_SCALE = torch.tensor([SENSOR_W, SENSOR_H] * 4, dtype=torch.float32)
STATE_INDEX = {"100": 0, "010": 1, "001": 2}          # standing, sitting, lying ("000" = empty half)
STATE_NAMES = ["standing", "sitting", "lying"]
COUNT_NAMES = ["No person", "Single Person", "Dual Person"]
CLASS_OUTPUTS = 8
BOX_OUTPUTS = 8
SWAP = [4, 5, 6, 7, 0, 1, 2, 3]                     # swaps the two halves (class outputs and boxes alike)


# ----------------------------------------------------------------------------- input normalization (fixed)
CONTRAST_Q = 0.98            # contrast normalization: frame spread = 98th percentile - median (robust to a hot pixel)


def contrast_scale(x, floor):
    """Per-frame spread of median-subtracted frames x (B x ...): max(98th percentile, floor), shape B x 1 x 1 x 1."""
    return torch.quantile(x.flatten(1).float(), CONTRAST_Q, dim=1).clamp(min=floor).view(-1, 1, 1, 1)


class InputNorm(nn.Module):
    """Raw deg C frame -> median-subtracted, z-scored frame. mean/std are buffers (saved with the weights).

    contrast_floor > 0 (experiment, Block 19): after the median subtraction each frame is divided by its own spread,
    max(98th percentile - median, contrast_floor) in deg C, so a faint person (room A east/west/centre, spread about
    1.5 C) and a strong one (2.5-3.5 C) reach the same scale; frames with a spread below the floor (empty room A,
    about 0.7 C) are not amplified. mean/std are then the statistics of these divided training frames.
    0 = off (the paper model)."""

    def __init__(self, use_median=True, contrast_floor=0.0):
        super().__init__()
        self.use_median = use_median
        self.contrast_floor = float(contrast_floor)
        if self.contrast_floor > 0 and not use_median:
            raise ValueError("contrast normalization needs the median subtraction")
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))

    def set_stats(self, mean, std):
        self.mean.fill_(float(mean))
        self.std.fill_(float(std))

    def forward(self, x):
        if self.use_median:
            x = x - x.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
        if self.contrast_floor > 0:
            x = x / contrast_scale(x, self.contrast_floor)
        return (x - self.mean) / self.std


# ----------------------------------------------------------------------------- model (ThermalNet v2-DW)
ARCH_DEFAULT = {"coords": True, "fusion": True, "dw": True, "se": True}      # the paper model; False = ablation
THERMALNET_EPOCHS = 30        # training epochs for ThermalNet runs (the chosen v2-DW runs were trained for 30)


def conv_bn_relu(cin, cout, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def dw_sep(cin, cout, stride=1, dilation=1, act=True):
    """Depthwise 3x3 (one filter per channel) + pointwise 1x1 (mixes channels)."""
    layers = [nn.Conv2d(cin, cin, 3, stride=stride, padding=dilation, dilation=dilation, groups=cin, bias=False),
              nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
              nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def conv3x3(cin, cout, stride=1, use_dw=True):
    return dw_sep(cin, cout, stride=stride) if use_dw else conv_bn_relu(cin, cout, stride=stride)


class SE(nn.Module):
    """Squeeze-excitation: reweights channels using the whole frame."""

    def __init__(self, c, r=8):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // r, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(c // r, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1, se=True, use_dw=True):
        super().__init__()
        if use_dw:
            self.block = nn.Sequential(dw_sep(channels, channels, dilation=dilation),
                                       dw_sep(channels, channels, act=False))
            nn.init.zeros_(self.block[-1][-1].weight)       # last BN -> the block starts as the identity
        else:
            self.block = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
            nn.init.zeros_(self.block[-1].weight)
        self.se = SE(channels) if se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.se(self.block(x)))


class FeatureExtractor(nn.Module):
    """1 x 24 x 32 (normalized) -> 128 x 6 x 8."""

    def __init__(self, use_coords=True, use_fusion=True, use_dw=True, use_se=True):
        super().__init__()
        self.use_coords, self.use_fusion = use_coords, use_fusion
        if use_coords:
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, SENSOR_H), torch.linspace(-1, 1, SENSOR_W), indexing="ij")
            self.register_buffer("coords", torch.stack([xx, yy])[None])          # 1 x 2 x 24 x 32, fixed
        cin = 3 if use_coords else 1
        self.stage1 = nn.Sequential(conv_bn_relu(cin, 32),                                       # 32 x 24 x 32
                                    ResidualBlock(32, se=False, use_dw=use_dw),
                                    ResidualBlock(32, se=False, use_dw=use_dw))
        self.stage2 = nn.Sequential(conv3x3(32, 64, stride=2, use_dw=use_dw),                    # 64 x 12 x 16
                                    ResidualBlock(64, se=use_se, use_dw=use_dw),
                                    ResidualBlock(64, se=use_se, use_dw=use_dw))
        self.stage3 = nn.Sequential(conv3x3(64, 128, stride=2, use_dw=use_dw),                   # 128 x 6 x 8
                                    ResidualBlock(128, se=use_se, use_dw=use_dw))
        if use_fusion:
            self.lat1 = nn.Sequential(nn.PixelUnshuffle(4), conv_bn_relu(32 * 16, 32, k=1))       # 32 x 6 x 8
            self.lat2 = nn.Sequential(nn.PixelUnshuffle(2), conv_bn_relu(64 * 4, 32, k=1))        # 32 x 6 x 8
            merge_in = 128 + 32 + 32
        else:
            merge_in = 128
        self.merge = nn.Sequential(conv_bn_relu(merge_in, 128, k=1),
                                   ResidualBlock(128, dilation=2, se=use_se, use_dw=use_dw),
                                   ResidualBlock(128, se=use_se, use_dw=use_dw))

    def forward(self, x):
        if self.use_coords:
            # B x 2 x 24 x 32 by broadcasting (identical values; written this way so torch.fx can trace it for INT8)
            x = torch.cat([x, torch.zeros_like(x[:, :1]) + self.coords], dim=1)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        if self.use_fusion:
            s3 = torch.cat([s3, self.lat1(s1), self.lat2(s2)], dim=1)
        return self.merge(s3)


class ThermalNet(nn.Module):
    def __init__(self, use_median=True, use_coords=True, use_fusion=True, use_dw=True, use_se=True,
                 contrast_floor=0.0):
        super().__init__()
        self.prep = InputNorm(use_median, contrast_floor)
        self.features = FeatureExtractor(use_coords, use_fusion, use_dw, use_se)
        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, CLASS_OUTPUTS)
        )
        self.box_head = nn.Sequential(
            nn.Conv2d(128, 32, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * 6 * 8, BOX_OUTPUTS)
        )

    def forward_normalized(self, x):
        """Network after the fixed normalization (used for INT8 export)."""
        f = self.features(x)
        return self.class_head(f), self.box_head(f)

    def forward(self, raw):
        """raw: B x 1 x 24 x 32 temperatures (deg C) -> (class logits B x 8, box logits B x 8)."""
        return self.forward_normalized(self.prep(raw))

    def head_parameters(self):
        return list(self.class_head.parameters()) + list(self.box_head.parameters())

    def backbone_parameters(self):
        return list(self.features.parameters())


def thermalnet_from_cfg(cfg):
    """ThermalNet with the median / contrast / architecture switches of a run config (train.py cfg, saved in
    seed<N>.pt). Old configs without "contrast_floor" give the fixed normalization (0)."""
    a = {k: cfg.get(k, v) for k, v in ARCH_DEFAULT.items()}
    return ThermalNet(use_median=cfg.get("median", True), use_coords=a["coords"], use_fusion=a["fusion"],
                      use_dw=a["dw"], use_se=a["se"], contrast_floor=cfg.get("contrast_floor", 0.0) or 0.0)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- targets
def encode_targets(df):
    """Label table (columns left_state_code, right_state_code) -> N x 8 float32 targets."""
    out = np.zeros((len(df), CLASS_OUTPUTS), np.float32)
    for half, col in ((0, "left_state_code"), (1, "right_state_code")):
        codes = df[col].astype(str).to_numpy()
        for code, k in STATE_INDEX.items():
            hit = codes == code
            out[hit, 4 * half] = 1.0
            out[hit, 4 * half + 1 + k] = 1.0
    return out


def class_loss(logits, target, reduction="mean"):
    """Binary cross-entropy over all 8 outputs (empty half: posture targets are 0)."""
    return F.binary_cross_entropy_with_logits(logits, target, reduction=reduction)


# ----------------------------------------------------------------------------- decoding
def decode_classes(logits, threshold=0.5):
    """-> occupied (B x 2 bool), posture (B x 2 long, -1 for an empty half), count (B long: 0, 1, 2)."""
    view = torch.sigmoid(logits.float()).reshape(-1, 2, 4)
    occupied = view[..., 0] >= threshold
    posture = torch.where(occupied, view[..., 1:].argmax(dim=-1), torch.full_like(occupied, -1, dtype=torch.long))
    return occupied, posture, occupied.sum(dim=1)


def decode_targets(target):
    view = target.reshape(-1, 2, 4)
    occupied = view[..., 0] > 0.5
    posture = torch.where(occupied, view[..., 1:].argmax(dim=-1), torch.full_like(occupied, -1, dtype=torch.long))
    return occupied, posture, occupied.sum(dim=1)


def decode_boxes(raw_boxes, scale=BOX_SCALE):
    return torch.sigmoid(raw_boxes.float()) * scale.to(raw_boxes.device)


def classifier_accuracy(logits, target):
    """Per-half accuracy: a half is correct when the frame count and that half's posture (or emptiness) are correct."""
    _, posture, count = decode_classes(logits)
    _, true_posture, true_count = decode_targets(target)
    return ((count == true_count).unsqueeze(1) & (posture == true_posture)).float().mean()


# ----------------------------------------------------------------------------- self-check
def _self_check():
    import pandas as pd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ThermalNet().to(device).eval()
    print(f"parameters: {parameter_count(net):,}  (input: 1 thermal channel)")
    for k in ARCH_DEFAULT:          # ablation variants build and run
        v = thermalnet_from_cfg({k: False}).to(device).eval()
        with torch.no_grad():
            v(20 + torch.randn(2, 1, SENSOR_H, SENSOR_W, device=device))
        print(f"  ablation no_{k}: {parameter_count(v):,} parameters")
    with torch.no_grad():
        cls, box = net(20 + torch.randn(4, 1, SENSOR_H, SENSOR_W, device=device))
    print(f"input 4x1x24x32 (deg C) -> class {tuple(cls.shape)}, box {tuple(box.shape)}")
    import data as D
    for name, df in (("dataset", D.load_table()), ("inference set", D.load_inference_table())):
        t8 = torch.from_numpy(encode_targets(df))
        true_count = df["class_name"].map({n: i for i, n in enumerate(COUNT_NAMES)}).to_numpy()
        assert (decode_targets(t8)[2].numpy() == true_count).all(), "count is not the number of occupied halves"
        assert float(classifier_accuracy(t8 * 20 - 10, t8)) == 1.0
        print(f"{name}: {len(df):,} frames, count = occupied halves for all, perfect logits score 1.0")


if __name__ == "__main__":
    _self_check()
