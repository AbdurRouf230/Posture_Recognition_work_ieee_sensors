"""CPU cost of the Table I models and INT8 quantization of ThermalNet (CPU only; no training).

  python perf.py latency    batch 1, FP32, one thread, round-robin: 7 rounds x 60 inferences, median of round medians
                            -> results/latency.json. Timed from the raw 24 x 32 frame to the final outputs (YOLO: with
                            confidence filtering / NMS and the conversion to the two image halves).
  python perf.py int8       post-training INT8 quantization (FX graph mode, oneDNN) of the ThermalNet runs (seeds
                            7-9): the fixed input normalization stays in FP32, the network is quantized; calibration on
                            512 training frames -> results/quant.json (accuracy / RMSE change, serialized size)
"""
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import baselines as M
import plan as P

WD = Path(__file__).resolve().parents[1]                # repository root (code lives in src/)
RES = WD / "results"
RUNS = WD / "runs"


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or platform.processor()
    except Exception:  # noqa: BLE001
        return platform.processor()


class Timed(torch.nn.Module):
    """Raw frame -> final outputs (YOLO: detections converted to the two halves)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        if isinstance(self.net, M.YoloNet):
            return M.yolo_to_slots(M.detections(self.net, self.net(x), 0.25), len(x))
        return self.net(x)


def latency(rounds=7, reps=60):
    torch.set_num_threads(1)
    nets = {}
    for m in P.TABLE1:
        net = M.build_model(m, pretrained=False)
        if hasattr(net, "amp"):
            net.amp = False
        nets[m] = Timed(net).eval()
    x = 20 + torch.randn(1, 1, 24, 32)
    with torch.inference_mode():
        for n in nets.values():
            for _ in range(20):
                n(x)
    per = {k: [] for k in nets}
    for r in range(rounds):
        for k, n in nets.items():
            t = []
            with torch.inference_mode():
                for _ in range(reps):
                    s = time.perf_counter(); n(x); t.append(time.perf_counter() - s)
            per[k].append(float(np.median(t) * 1e3))
        print(f"round {r + 1}/{rounds}: " + ", ".join(f"{k} {v[-1]:.2f}" for k, v in per.items()), flush=True)
    out = {"cpu": cpu_name(), "torch": torch.__version__, "threads": 1, "rounds": rounds, "reps_per_round": reps,
           "models": {k: {"median_of_round_medians_ms": float(np.median(v)), "round_medians_ms": v}
                      for k, v in per.items()}}
    RES.mkdir(exist_ok=True)
    (RES / "latency.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out["models"].items():
        print(f"{k:22s} {v['median_of_round_medians_ms']:8.2f} ms", flush=True)


class Core(torch.nn.Module):
    """ThermalNet after the fixed input normalization (what gets quantized)."""

    def __init__(self, net):
        super().__init__()
        self.features, self.class_head, self.box_head = net.features, net.class_head, net.box_head

    def forward(self, x):
        f = self.features(x)
        return self.class_head(f), self.box_head(f)


class QuantNet(torch.nn.Module):
    def __init__(self, prep, core):
        super().__init__()
        self.prep, self.core = prep, core

    def forward(self, raw):
        return self.core(self.prep(raw))


def size_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def int8():
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    from data import build_arrays
    from main import decode_boxes, thermalnet_from_cfg
    from metrics import compute_metrics

    torch.backends.quantized.engine = "onednn"
    torch.set_num_threads(2)
    arrays, _ = build_arrays(torch.device("cpu"))
    test, calib = arrays["test"], arrays["train"]["t"]["images"][:512]

    def run(net):
        lg, bx = [], []
        with torch.no_grad():
            for s in range(0, len(test["t"]["images"]), 512):
                a, b = net(test["t"]["images"][s:s + 512])
                lg.append(a); bx.append(decode_boxes(b))
        return compute_metrics(torch.cat(lg), torch.cat(bx), test["labels"], test["boxes"])

    out = {}
    for seed in P.SEEDS:
        f = RUNS / "thermalnet" / f"seed{seed}.pt"
        if not f.exists():
            print("missing", f)
            continue
        ck = torch.load(f, map_location="cpu", weights_only=False)
        net = thermalnet_from_cfg(ck["cfg"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        fp = run(net)
        x = net.prep(calib)
        prepared = prepare_fx(Core(net).eval(), get_default_qconfig_mapping("onednn"), (x[:1],))
        with torch.no_grad():
            for i in range(0, len(x), 64):
                prepared(x[i:i + 64])
        q = QuantNet(net.prep, convert_fx(prepared)).eval()
        qm = run(q)
        out[seed] = {"fp32": fp, "int8": qm, "fp32_bytes": size_bytes(net), "int8_bytes": size_bytes(q)}
        print(f"seed {seed}: FP32 acc {fp['accuracy']:.4f} rmse {fp['rmse']:.4f} | INT8 acc {qm['accuracy']:.4f} "
              f"rmse {qm['rmse']:.4f} | {out[seed]['fp32_bytes']} -> {out[seed]['int8_bytes']} bytes", flush=True)
    if out:
        s = list(out)
        out["summary"] = {
            "max_abs_accuracy_change_pp": max(abs(out[k]["int8"]["accuracy"] - out[k]["fp32"]["accuracy"]) * 100 for k in s),
            "max_rmse_change_px": max(abs(out[k]["int8"]["rmse"] - out[k]["fp32"]["rmse"]) for k in s),
            "fp32_mb": float(np.mean([out[k]["fp32_bytes"] for k in s])) / 1e6,
            "int8_mb": float(np.mean([out[k]["int8_bytes"] for k in s])) / 1e6}
        print(out["summary"], flush=True)
    RES.mkdir(exist_ok=True)
    (RES / "quant.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"latency": latency, "int8": int8}[sys.argv[1]]()
