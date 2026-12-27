"""Baseline networks. Every model takes the raw 1 x 24 x 32 thermal frame (deg C) and normalizes it with the same fixed
layer as ThermalNet (main.InputNorm). One input channel everywhere.

  * ImageNet backbones (torchvision / timm): the first convolution is changed from 3 input channels to 1. For
    pretrained weights its kernel is the sum of the RGB kernels (same response to a grey image). Input upsampled 4x
    (96 x 128) so the stride-32 feature map is 3 x 4. Heads as ThermalNet: 8 class outputs + 8 box outputs.
  * YOLOv8n, YOLO11n, YOLO26n (ultralytics): detectors with 1 input channel and 3 classes (standing, sitting,
    lying); one box per person. Input upsampled 4x. COCO weights: first convolution summed over RGB, the class
    layers (80 -> 3 classes) start fresh. Outputs are converted to the slot format by yolo_to_slots (train.py
    scores them with the same metrics as every other model).
"""
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from main import SENSOR_H, SENSOR_W, InputNorm, ThermalNet, CLASS_OUTPUTS, BOX_OUTPUTS, thermalnet_from_cfg

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
WEIGHTS = WD / "weights"
UPSCALE = 4

DISPLAY = {
    "thermalnet": "ThermalNet (ours)",
    "vgg16": "VGG16", "vgg19": "VGG19", "mobilenet_v2": "MobileNetV2", "mobilenet_v3_small": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0", "rexnet_100": "ReXNet-1.0", "resnet18": "ResNet18",
    "shufflenet_v2_x1_0": "ShuffleNetV2-1.0x",
    "yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo26n": "YOLO26n",
}
BACKBONES = ["vgg16", "vgg19", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0", "rexnet_100", "resnet18",
             "shufflenet_v2_x1_0"]
YOLOS = {"yolov8n": "yolov8n", "yolo11n": "yolo11n", "yolo26n": "yolo26n"}     # name -> ultralytics model
ALL_MODELS = ["thermalnet", *BACKBONES, *YOLOS]
# backbone learning rates tried on seed 7 (best on validation is kept); heads always 1e-3
LR_GRID = {"thermalnet": [1e-3], "vgg16": [5e-5, 2e-4], "vgg19": [5e-5, 2e-4],
           **{m: [3e-4, 1e-3] for m in BACKBONES if not m.startswith("vgg")},
           **{m: [3e-4, 1e-3] for m in YOLOS}}


def is_yolo(name):
    return name in YOLOS


# ----------------------------------------------------------------------------- ImageNet backbones, 1 input channel
def one_channel_conv(conv):
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups,
                    conv.bias is not None, conv.padding_mode)
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def replace_first_conv(module):
    """Replace the first Conv2d with 3 input channels by a 1-channel one (RGB kernels summed)."""
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d) and child.in_channels == 3:
            parent = module
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, one_channel_conv(child))
            return module
    raise ValueError("no 3-channel convolution found")


def build_backbone(name, pretrained):
    w = pretrained
    if name == "vgg16":
        net = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if w else None).features
    elif name == "vgg19":
        net = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1 if w else None).features
    elif name == "mobilenet_v2":
        net = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if w else None).features
    elif name == "mobilenet_v3_small":
        net = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if w else None).features
    elif name == "efficientnet_b0":
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if w else None).features
    elif name == "resnet18":
        r = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if w else None)
        net = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
    elif name == "shufflenet_v2_x1_0":
        s = tvm.shufflenet_v2_x1_0(weights=tvm.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if w else None)
        net = nn.Sequential(s.conv1, s.maxpool, s.stage2, s.stage3, s.stage4, s.conv5)
    elif name == "rexnet_100":
        return TimmFeatures(timm.create_model("rexnet_100", pretrained=w, in_chans=1))   # timm sums the RGB kernels
    else:
        raise ValueError(name)
    return replace_first_conv(net)


class TimmFeatures(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_features(x)


class BaselineNet(nn.Module):
    """InputNorm -> 4x bilinear upsample -> backbone (1 input channel, bfloat16 autocast) -> ThermalNet heads."""

    def __init__(self, name, pretrained=True, use_median=True, amp=True):
        super().__init__()
        self.prep = InputNorm(use_median)
        self.amp = amp
        self.backbone = build_backbone(name, pretrained)
        was = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            c, h, w = self.backbone(torch.zeros(1, 1, SENSOR_H * UPSCALE, SENSOR_W * UPSCALE)).shape[1:]
        self.backbone.train(was)
        self.class_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, CLASS_OUTPUTS))
        self.box_head = nn.Sequential(nn.Conv2d(c, 32, 1, bias=False), nn.ReLU(inplace=True), nn.Flatten(),
                                      nn.Linear(32 * h * w, BOX_OUTPUTS))

    def forward(self, raw):
        x = F.interpolate(self.prep(raw), scale_factor=UPSCALE, mode="bilinear", align_corners=False)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            f = self.backbone(x)
        f = f.float()
        return self.class_head(f), self.box_head(f)

    def head_parameters(self):
        return list(self.class_head.parameters()) + list(self.box_head.parameters())

    def backbone_parameters(self):
        return list(self.backbone.parameters())


# ----------------------------------------------------------------------------- YOLO detectors
def _coco_weights(name):
    """COCO checkpoint of the nano model: Whole Dataset/weights/<name>.pt (downloaded by ultralytics if missing)."""
    path = WEIGHTS / f"{name}.pt"
    if not path.exists():
        WEIGHTS.mkdir(exist_ok=True)
        from ultralytics.utils.downloads import attempt_download_asset
        got = Path(attempt_download_asset(str(path)))
        if not got.exists():
            raise FileNotFoundError(f"{path} missing and the download failed; put {name}.pt in {WEIGHTS}")
        path = got
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return (ck.get("ema") or ck["model"]).float().state_dict()


class YoloNet(nn.Module):
    """InputNorm -> 4x bilinear upsample -> ultralytics DetectionModel (1 channel, 3 posture classes)."""

    def __init__(self, name, pretrained=True, use_median=True, epochs=50):
        super().__init__()
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import LOGGER
        LOGGER.setLevel(40)
        self.name = name
        self.prep = InputNorm(use_median)
        self.det = DetectionModel(f"{YOLOS[name]}.yaml", ch=1, nc=3, verbose=False)
        args = get_cfg()
        args.epochs = epochs
        self.det.args = args                               # loss gains (box 7.5, cls 0.5, dfl 1.5): ultralytics defaults
        self.pretrained_keys = 0
        if pretrained:
            self.pretrained_keys = self.load_coco(_coco_weights(YOLOS[name]))
        head = self.det.model[-1]
        if getattr(head, "one2one_cv2", None) is not None:
            head.end2end = True                            # YOLO26: NMS-free one-to-one head at inference
        self.end2end = bool(getattr(head, "end2end", False))

    def load_coco(self, coco):
        own = self.det.state_dict()
        keep = {}
        for k, v in coco.items():
            if k not in own:
                continue
            if v.shape == own[k].shape:
                keep[k] = v
            elif v.dim() == 4 and v.shape[1] == 3 and own[k].shape[1] == 1 and v.shape[0] == own[k].shape[0]:
                keep[k] = v.sum(dim=1, keepdim=True)        # first convolution: RGB kernels summed
        self.det.load_state_dict(keep, strict=False)
        return len(keep)

    def forward(self, raw):
        x = F.interpolate(self.prep(raw), scale_factor=UPSCALE, mode="bilinear", align_corners=False)
        return self.det(x)

    def head_parameters(self):
        return list(self.det.model[-1].parameters())

    def backbone_parameters(self):
        head = {id(p) for p in self.head_parameters()}
        return [p for p in self.det.parameters() if id(p) not in head]


def detections(model, out, conf=0.25, max_det=10):
    """Eval-mode YOLO output -> per frame list of (x1, y1, x2, y2, score, class) in sensor pixels."""
    y = out[0] if isinstance(out, (tuple, list)) else out
    if model.end2end:                                        # (B, max_det, 6), already NMS-free
        dets = [d[d[:, 4] >= conf][:max_det] for d in y]
    else:
        from ultralytics.utils.nms import non_max_suppression
        dets = non_max_suppression(y, conf, 0.7, max_det=max_det)
    scale = torch.tensor([1 / UPSCALE] * 4, device=y.device)
    return [torch.cat([d[:, :4] * scale, d[:, 4:6]], 1) for d in dets]


def yolo_to_slots(dets, n_frames, device="cpu"):
    """Detections -> ThermalNet outputs: 8 class logits (+-10) and 8 boxes. The two most confident detections are
    kept; one detection goes in the left slot if its centre x < 16, two go left / right by centre x."""
    logits = torch.full((n_frames, 2, 4), -10.0, device=device)
    boxes = torch.zeros((n_frames, 2, 4), device=device)
    for i, d in enumerate(dets):
        if not len(d):
            continue
        d = d[d[:, 4].argsort(descending=True)][:2]
        d = d[((d[:, 0] + d[:, 2]) / 2).argsort()]          # left to right
        if len(d) == 1:
            slots = [0 if float(d[0, 0] + d[0, 2]) / 2 < SENSOR_W / 2 else 1]
        else:
            slots = [0, 1]
        for s, row in zip(slots, d):
            logits[i, s, 0] = 10.0
            logits[i, s, 1 + int(row[5])] = 10.0
            boxes[i, s] = row[:4].clamp(min=0).clamp(max=torch.tensor([SENSOR_W, SENSOR_H, SENSOR_W, SENSOR_H],
                                                                        device=row.device, dtype=row.dtype))
    return logits.view(n_frames, 8), boxes.view(n_frames, 8)


def slots_to_yolo_targets(labels, boxes):
    """Slot targets (B x 8 classes, B x 8 boxes) -> ultralytics batch dict (normalized xywh, one row per person)."""
    occ = labels.view(-1, 2, 4)[..., 0] > 0.5
    cls = labels.view(-1, 2, 4)[..., 1:].argmax(-1)
    b = boxes.view(-1, 2, 4)
    idx = torch.nonzero(occ)                                  # (k, 2): frame, slot
    bb = b[idx[:, 0], idx[:, 1]]
    w, h = (bb[:, 2] - bb[:, 0]).clamp(min=0.5), (bb[:, 3] - bb[:, 1]).clamp(min=0.5)
    xywh = torch.stack([(bb[:, 0] + bb[:, 2]) / 2 / SENSOR_W, (bb[:, 1] + bb[:, 3]) / 2 / SENSOR_H,
                        w / SENSOR_W, h / SENSOR_H], 1)
    return {"batch_idx": idx[:, 0].float(), "cls": cls[idx[:, 0], idx[:, 1]].float().unsqueeze(1), "bboxes": xywh}


# ----------------------------------------------------------------------------- factory
def build_model(name, pretrained=True, use_median=True, epochs=50, arch=None):
    """arch: ThermalNet architecture switches (main.ARCH_DEFAULT keys); only for ThermalNet."""
    if name == "thermalnet":
        return thermalnet_from_cfg({"median": use_median, **(arch or {})})
    if is_yolo(name):
        return YoloNet(name, pretrained=pretrained, use_median=use_median, epochs=epochs)
    return BaselineNet(name, pretrained=pretrained, use_median=use_median)
