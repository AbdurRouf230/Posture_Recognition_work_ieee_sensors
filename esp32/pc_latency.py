"""PC CPU latency of ThermalNet: 32-bit PyTorch vs the 8-bit TensorFlow Lite model (the one flashed to the ESP32-S3).

Same protocol as Table I (perf.py / Comparison/compare_models.py): batch 1, one thread, 7 round-robin rounds x 60
inferences, median of round medians. Both are timed from the raw 24 x 32 frame in deg C to the raw outputs:
  32-bit: PyTorch model (input normalization is inside the network)
  8-bit : numpy median subtraction + z-score + int8 quantization + coordinate maps, then TFLite Invoke (one thread,
          default CPU kernels incl. XNNPACK), outputs read back
Run (needs tensorflow==2.21):  python pc_latency.py [seed]   -> results/pc_latency_seed<N>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

HERE = Path(__file__).resolve().parent
WD = HERE.parent
sys.path.insert(0, str(WD / "src"))
sys.path.insert(0, str(HERE))
from main import thermalnet_from_cfg  # noqa: E402
from export_esp32 import coords_hw2, quantise  # noqa: E402
from perf import cpu_name  # noqa: E402


def main(seed=7, rounds=7, reps=60):
    torch.set_num_threads(1)
    ck = torch.load(WD / "runs" / "thermalnet" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
    net = thermalnet_from_cfg(ck["cfg"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    meta = json.loads((HERE / "models" / f"seed{seed}" / "model_meta.json").read_text())
    it = tf.lite.Interpreter(model_path=str(HERE / "models" / f"seed{seed}" / "model_int8.tflite"), num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    outs = [o["index"] for o in it.get_output_details()]
    coords = coords_hw2()
    mean, std = meta["train_mean"], meta["train_std"]
    s_in, z_in = meta["input_scale"], meta["input_zero_point"]
    frame = np.load(HERE / "data" / "test_frames.npz")["raw"][0].astype(np.float32).reshape(24, 32)
    xt = torch.from_numpy(frame.reshape(1, 1, 24, 32))

    def fp32():
        with torch.inference_mode():
            net(xt)

    def int8():
        z = ((frame - np.float32(np.sort(frame.ravel())[383])) - np.float32(mean)) / np.float32(std)
        x = np.concatenate([z.reshape(24, 32, 1), coords], -1)
        it.set_tensor(inp, quantise(x, s_in, z_in).reshape(1, 24, 32, -1))
        it.invoke()
        for o in outs:
            it.get_tensor(o)

    fns = {"fp32_pytorch": fp32, "int8_tflite": int8}
    for f in fns.values():
        for _ in range(20):
            f()
    per = {k: [] for k in fns}
    for r in range(rounds):
        for k, f in fns.items():
            t = []
            for _ in range(reps):
                s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
            per[k].append(float(np.median(t) * 1e3))
        print(f"round {r + 1}/{rounds}: " + ", ".join(f"{k} {v[-1]:.3f} ms" for k, v in per.items()), flush=True)
    out = {"cpu": cpu_name(), "torch": torch.__version__, "tensorflow": tf.__version__, "threads": 1, "seed": seed,
           "rounds": rounds, "reps_per_round": reps,
           "models": {k: {"median_of_round_medians_ms": float(np.median(v)), "round_medians_ms": v}
                      for k, v in per.items()}}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"pc_latency_seed{seed}.json").write_text(json.dumps(out, indent=1))
    for k, v in out["models"].items():
        print(f"{k:14s} {v['median_of_round_medians_ms']:.3f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
