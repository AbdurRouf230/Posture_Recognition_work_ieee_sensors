"""XIAO ESP32-S3 USB bench: stream recorded frames to the board, collect its outputs and timings, score them.

    python bench_esp32.py --port COM5 --seed 7 --set test          # 17,736 test frames (Table I test set)
    python bench_esp32.py --port COM5 --seed 7 --set inference     # 2,748 human-checked room-B frames
    python bench_esp32.py --port COM5 --seed 7 --set test --frames 200    # quick first check
    python bench_esp32.py --port COM5 --seed 7 --power 60          # power, with a USB power meter
    python bench_esp32.py --port COM5 --seed 7 --profile           # time of every layer on the board
    python bench_esp32.py --simulate --seed 7 --set test           # no board (PC TFLite, needs TensorFlow)

The board must run the sketch of the same seed (Arduino/ThermalNet_v2_seed<N>); the script stops otherwise.
An interrupted run continues where it stopped (results/<set>/seed<N>/partial.npz); --restart starts again.

Writes results/<set>/seed<N>/ (an earlier finished run is renamed, never overwritten):
    device_outputs.npz  raw int8 outputs and per-frame timings, in frame order
    info.json           the board's INFO line (chip, clock, model size, arena used, internal RAM or PSRAM)
    summary.json        board metrics (same definitions as the paper), the same INT8 model on the PC,
                        agreement board vs PC, latency statistics, per-room accuracy
and, with --power, results/power_seed<N>.json.
Needs numpy, torch, pyserial (pip install pyserial); metrics come from ../src/metrics.py.
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from metrics import compute_metrics  # noqa: E402  (paper metric definitions)

MODELS = HERE / "models"
RESULTS = HERE / "results"
SCALE_XY = np.array([32, 24] * 4, np.float32)
KEYS = ("accuracy", "count_accuracy", "posture_macro_f1", "det_f1", "rmse", "mean_iou")


def load_meta(seed):
    return json.loads((MODELS / f"seed{seed}" / "model_meta.json").read_text())


def decode(cq, bq, meta):
    logits = (np.asarray(cq, np.float32) - meta["class_zero_point"]) * meta["class_scale"]
    raw = (np.asarray(bq, np.float32) - meta["box_zero_point"]) * meta["box_scale"]
    return logits, (1 / (1 + np.exp(-raw)) * SCALE_XY).astype(np.float32)


def score(logits, boxes, labels, target):
    m = compute_metrics(logits, boxes, labels, target)
    return {k: float(m[k]) for k in KEYS}


def decisions(logits):
    """Per image half: occupied and posture (-1 if empty), as decoded in the paper (threshold 0.5)."""
    p = 1 / (1 + np.exp(-logits.reshape(-1, 2, 4)))
    occ = p[..., 0] >= 0.5
    return np.where(occ, p[..., 1:].argmax(-1), -1)


def stats_us(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


# ----------------------------------------------------------------------------- links
class SerialLink:
    def __init__(self, port, baud):
        import serial
        self.s = serial.Serial(port, baud, timeout=0.5)
        time.sleep(0.3)

    def write(self, b):
        self.s.write(b)

    def readline(self, timeout):
        end = time.time() + timeout
        buf = b""
        while time.time() < end:
            buf += self.s.readline()
            if buf.endswith(b"\n"):
                return buf.decode("ascii", "replace").strip()
        return buf.decode("ascii", "replace").strip() if buf else None

    def flush_input(self):
        self.s.reset_input_buffer()


class SimLink:
    """Software stand-in for the board: the PC TFLite INT8 model, same protocol and preprocessing."""

    def __init__(self, seed):
        import tensorflow as tf
        from export_esp32 import coords_hw2, normalise, quantise
        self.meta = load_meta(seed)
        self.it = tf.lite.Interpreter(model_path=str(MODELS / f"seed{seed}" / "model_int8.tflite"),
                                      experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        outs = self.it.get_output_details()
        self.ci = outs[self.meta["class_output_index"]]["index"]
        self.bi = outs[self.meta["box_output_index"]]["index"]
        self.norm, self.quant = normalise, quantise
        self.coord_q = quantise(coords_hw2(), self.meta["input_scale"], self.meta["input_zero_point"])
        self.lines = [f"READY,thermalnet_v2,{seed}"]
        self.seed = seed

    def write(self, b):
        cmd = chr(b[1])
        m = self.meta
        if cmd == "I":
            self.lines.append("INFO," + json.dumps({"target": "simulated (PC)", "model": "thermalnet_v2",
                                                    "seed": self.seed, "model_bytes": m["tflite_bytes"],
                                                    "arena_used_bytes": 0, "arena_in_psram": False, "cpu_mhz": 0}))
        elif cmd == "F":
            idx = struct.unpack("<I", b[2:6])[0]
            frame = np.frombuffer(b[6:6 + 3072], "<f4")
            x = np.zeros((1, 24, 32, 3), np.int8)
            x[0, :, :, 0] = self.quant(self.norm(frame, m["train_mean"], m["train_std"]),
                                       m["input_scale"], m["input_zero_point"]).reshape(24, 32)
            x[0, :, :, 1:] = self.coord_q
            t = time.perf_counter()
            self.it.set_tensor(self.inp, x)
            self.it.invoke()
            inf = int((time.perf_counter() - t) * 1e6)
            vals = list(self.it.get_tensor(self.ci)[0]) + list(self.it.get_tensor(self.bi)[0])
            self.lines.append(f"R,{idx},0,{inf}," + ",".join(str(int(v)) for v in vals))
        elif cmd == "L":
            self.lines.append(f"L,{struct.unpack('<H', b[2:4])[0]},1,1,1,1,1")
        elif cmd in "PD":
            secs = struct.unpack("<H", b[2:4])[0]
            self.lines.append(f"P,{secs},1,1" if cmd == "P" else f"D,{secs}")

    def readline(self, timeout):
        return self.lines.pop(0) if self.lines else None

    def flush_input(self):
        pass


def wait_for(link, prefix, timeout):
    end = time.time() + timeout
    while time.time() < end:
        line = link.readline(max(0.1, end - time.time()))
        if line is None:
            continue
        if line.startswith(prefix):
            return line
        if line.startswith("ERR"):
            sys.exit(f"board error: {line}")
        if line.strip():
            print("  board:", line[:160])
    return None


def frame_packet(idx, raw):
    payload = np.asarray(raw, "<f4").tobytes()
    return (b"\xa5F" + struct.pack("<I", idx) + payload
            + bytes([int(np.bitwise_xor.reduce(np.frombuffer(payload, np.uint8)))]))


def ask_float(prompt):
    while True:
        try:
            return float(input(prompt).strip().replace(",", "."))
        except ValueError:
            print("  please type a number")


def keep_old(path):
    if path.exists():
        path.rename(path.with_name(f"{path.stem}_old_{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}"))


# ----------------------------------------------------------------------------- power
def power(link, a, info):
    s = a.power
    print(f"\nIDLE: the board idles for {s} s. Read the AVERAGE current and the voltage on the USB meter.")
    link.write(b"\xa5D" + struct.pack("<H", s))
    wait_for(link, "D,", s + 30)
    v = ask_float("  meter voltage (V): ")
    i_idle = ask_float("  idle average current (mA): ")
    print(f"\nACTIVE: back-to-back inference for {s} s. Read the AVERAGE current.")
    link.write(b"\xa5P" + struct.pack("<H", s))
    line = wait_for(link, "P,", s + 60)
    if line is None:
        sys.exit("no reply to the power command")
    i_act = ask_float("  active average current (mA): ")
    meter = input("  meter make/model (e.g. FNIRSI FNB58): ").strip()
    secs, count, busy = map(int, line.split(",")[1:4])
    t_inf = busy / count / 1e6
    rec = {"seed": a.seed, "board": info, "meter": meter, "seconds": secs, "inferences": count, "busy_us": busy,
           "voltage_v": v, "idle_ma": i_idle, "active_ma": i_act, "mean_invoke_ms": t_inf * 1e3,
           "active_power_mw": i_act * v, "energy_per_inference_mj": i_act * v * t_inf,
           "incremental_energy_per_inference_mj": (i_act - i_idle) * v * t_inf,
           "note": "USB-meter board-level measurement (includes regulator and USB); energy uses Invoke time."}
    out = RESULTS / f"power_seed{a.seed}.json"
    RESULTS.mkdir(exist_ok=True)
    keep_old(out)
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


# ----------------------------------------------------------------------------- per-operator profile
def op_shapes(seed):
    """Operator list of the INT8 model in execution order: name and output shape (needs TensorFlow)."""
    try:
        import tensorflow as tf
    except ImportError:
        return None
    it = tf.lite.Interpreter(model_path=str(MODELS / f"seed{seed}" / "model_int8.tflite"))
    it.allocate_tensors()
    t = {d["index"]: d for d in it.get_tensor_details()}
    return [(o["op_name"], [[int(v) for v in t[i]["shape"]] for i in o["outputs"]][0] if len(o["outputs"]) else [])
            for o in it._get_ops_details()]


def profile(link, a, info, reps=5):
    runs = []
    for _ in range(reps):
        link.write(b"\xa5Q")
        ops = []
        while True:
            line = wait_for(link, "Q,", 30)
            if line is None:
                sys.exit("no reply to the profile command (old sketch? upload the current one)")
            f = line.split(",")
            if f[1] == "end":
                break
            ops.append((f[2], int(f[3])))
        runs.append(ops)
    names = [o[0] for o in runs[0]]
    us = np.median(np.array([[o[1] for o in r] for r in runs]), axis=0)
    shapes = op_shapes(a.seed)
    rows = []
    for i, (n, t) in enumerate(zip(names, us)):
        shp = shapes[i][1] if shapes and i < len(shapes) else None
        rows.append({"index": i, "op": n, "output_shape": shp, "us": float(t)})
    total = float(us.sum())
    by_op = {}
    for r in rows:
        by_op.setdefault(r["op"], [0.0, 0])
        by_op[r["op"]][0] += r["us"]
        by_op[r["op"]][1] += 1
    print(f"\nper-operator time, median of {reps} runs, total {total / 1000:.1f} ms")
    for op, (t, k) in sorted(by_op.items(), key=lambda x: -x[1][0]):
        print(f"  {op:20s} {k:3d} ops  {t / 1000:7.1f} ms  {100 * t / total:5.1f} %")
    print("slowest single operators:")
    for r in sorted(rows, key=lambda r: -r["us"])[:12]:
        print(f"  #{r['index']:3d} {r['op']:20s} out {str(r['output_shape']):18s} {r['us'] / 1000:6.2f} ms")
    out = RESULTS / f"profile_seed{a.seed}.json"
    RESULTS.mkdir(exist_ok=True)
    keep_old(out)
    out.write_text(json.dumps({"seed": a.seed, "board": info, "runs": reps, "total_us": total,
                               "by_op_type": by_op, "ops": rows}, indent=1))
    print("wrote", out)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port, e.g. COM5")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seed", type=int, required=True, choices=[7, 8, 9])
    ap.add_argument("--set", default="test", choices=["test", "inference"])
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames (0 = all)")
    ap.add_argument("--latency-reps", type=int, default=500)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--restart", action="store_true", help="ignore a partial run and start from frame 0")
    ap.add_argument("--power", type=int, default=0, metavar="SECONDS", help="power measurement only")
    ap.add_argument("--profile", action="store_true", help="time of every operator (5 runs), nothing else")
    a = ap.parse_args()
    if not a.simulate and not a.port:
        sys.exit("give --port (e.g. --port COM5) or --simulate")

    meta = load_meta(a.seed)
    d = np.load(HERE / "data" / f"{a.set}_frames.npz", allow_pickle=True)
    raw, labels, boxes, rooms = d["raw"], d["labels"], d["boxes"], d["room"]
    ref = np.load(MODELS / f"seed{a.seed}" / "reference_outputs.npz")
    ref_c, ref_b = ref[f"{a.set}_class_q"], ref[f"{a.set}_box_q"]
    n = len(raw) if a.frames <= 0 else min(a.frames, len(raw))
    link = SimLink(a.seed) if a.simulate else SerialLink(a.port, a.baud)

    if wait_for(link, "READY", 6) is None:
        print("no READY line (board already running), asking for INFO")
    link.write(b"\xa5I")
    line = wait_for(link, "INFO,", 5)
    if line is None:
        sys.exit("board did not answer INFO: check the port, close the Serial Monitor, press RESET and retry")
    info = json.loads(line[5:])
    print("board:", info)
    if info.get("model") != "thermalnet_v2" or info.get("seed") != a.seed:
        sys.exit(f"board runs {info.get('model')} seed {info.get('seed')}, not thermalnet_v2 seed {a.seed}: "
                 f"upload Arduino/ThermalNet_v2_seed{a.seed}")
    if a.power:
        return power(link, a, info)
    if a.profile:
        return profile(link, a, info)

    out = RESULTS / ("simulated" if a.simulate else "") / a.set / f"seed{a.seed}"
    part = out / "partial.npz"
    out_c = np.zeros((n, 8), np.int8)
    out_b = np.zeros((n, 8), np.int8)
    pre_us = np.zeros(n, np.int64)
    inf_us = np.zeros(n, np.int64)
    rt_us = np.zeros(n, np.int64)
    start = 0
    if part.exists() and not a.restart:
        p = np.load(part)
        if int(p["n"]) == n:
            start = int(p["done"])
            out_c[:start], out_b[:start] = p["class_q"][:start], p["box_q"][:start]
            pre_us[:start], inf_us[:start], rt_us[:start] = p["pre_us"][:start], p["inf_us"][:start], p["rt_us"][:start]
            print(f"continuing a partial run at frame {start}")
    elif (out / "summary.json").exists():
        out.rename(out.with_name(f"seed{a.seed}_old_{time.strftime('%Y%m%d-%H%M%S')}"))
    out.mkdir(parents=True, exist_ok=True)

    retries = 0
    t0 = time.time()
    for i in range(start, n):
        for _ in range(4):
            t_send = time.perf_counter()
            link.write(frame_packet(i, raw[i]))
            line = wait_for(link, "R,", 30)
            if line is not None:
                f = line.split(",")
                if len(f) == 20 and int(f[1]) == i:
                    rt_us[i] = int((time.perf_counter() - t_send) * 1e6)
                    pre_us[i], inf_us[i] = int(f[2]), int(f[3])
                    out_c[i] = [int(v) for v in f[4:12]]
                    out_b[i] = [int(v) for v in f[12:20]]
                    break
            retries += 1
            link.flush_input()
        else:
            np.savez(part, n=n, done=i, class_q=out_c, box_q=out_b, pre_us=pre_us, inf_us=inf_us, rt_us=rt_us)
            sys.exit(f"frame {i}: no valid reply after 4 attempts; progress saved, run the same command again")
        if (i + 1) % 500 == 0 or i + 1 == n:
            np.savez(part, n=n, done=i + 1, class_q=out_c, box_q=out_b, pre_us=pre_us, inf_us=inf_us, rt_us=rt_us)
            left = (time.time() - t0) / (i + 1 - start) * (n - i - 1)
            print(f"  {i + 1:,}/{n:,} frames | median inference {np.median(inf_us[:i + 1]) / 1000:.2f} ms | "
                  f"about {left / 60:.0f} min left", flush=True)

    link.write(b"\xa5L" + struct.pack("<H", a.latency_reps))
    lat = wait_for(link, "L,", 3600)
    lat_fields = [int(v) for v in lat.split(",")[1:]] if lat else None

    lg, bx = decode(out_c, out_b, meta)
    rlg, rbx = decode(ref_c[:n], ref_b[:n], meta)
    dc, rc = decisions(lg), decisions(rlg)
    diff_c = np.abs(out_c.astype(int) - ref_c[:n].astype(int))
    diff_b = np.abs(out_b.astype(int) - ref_b[:n].astype(int))
    dm = score(lg, bx, labels[:n], boxes[:n])
    rm = score(rlg, rbx, labels[:n], boxes[:n])
    by_room = {}
    for r in ("A", "B"):
        k = rooms[:n] == r
        if k.any():
            by_room[r] = {"frames": int(k.sum()), **score(lg[k], bx[k], labels[:n][k], boxes[:n][k])}
    summary = {
        "model": "thermalnet_v2", "seed": a.seed, "set": a.set, "frames": n, "frames_in_set": int(len(raw)),
        "retries": retries, "simulated": a.simulate,
        "device_metrics": dm, "device_metrics_by_room": by_room,
        "pc_int8_metrics": rm,
        "pc_fp32_metrics_full_set": meta["pc_metrics"][a.set]["pytorch_fp32_cpu"],
        "agreement_with_pc_int8": {
            "halves_same_decision": float((dc == rc).mean()),
            "frames_bit_exact": int(((diff_c.max(1) == 0) & (diff_b.max(1) == 0)).sum()),
            "max_abs_diff_lsb_class": int(diff_c.max()), "max_abs_diff_lsb_box": int(diff_b.max()),
            "box_rmse_vs_pc_px": float(np.sqrt(np.mean((bx - rbx) ** 2)))},
        "preprocess_us": stats_us(pre_us), "invoke_us": stats_us(inf_us),
        "on_board_us": stats_us(pre_us + inf_us), "usb_round_trip_us": stats_us(rt_us),
        "latency_loop_us": dict(zip(["reps", "min", "median", "p90", "max", "mean"], lat_fields)) if lat_fields else None,
        "model_bytes": info.get("model_bytes"), "sketch_bytes": info.get("sketch_bytes"),
        "arena_used_bytes": info.get("arena_used_bytes"), "arena_in_psram": info.get("arena_in_psram"),
        "cpu_mhz": info.get("cpu_mhz"), "host_wall_seconds": round(time.time() - t0, 1),
        "definitions": {"agreement": "share of image halves where board and PC INT8 model give the same "
                                     "occupied/posture decision",
                        "on_board_us": "preprocessing + Invoke on the board (no USB transfer)",
                        "usb_round_trip_us": "laptop send -> board reply, includes the USB transfer"},
    }
    np.savez_compressed(out / "device_outputs.npz", class_q=out_c, box_q=out_b, pre_us=pre_us, inf_us=inf_us,
                        rt_us=rt_us)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    try:
        part.unlink(missing_ok=True)
    except OSError as e:                         # e.g. file held open by another program; results are already saved
        print("note: could not delete", part, "-", e)
    print(json.dumps({k: summary[k] for k in ("device_metrics", "pc_int8_metrics", "agreement_with_pc_int8",
                                              "on_board_us")}, indent=1))
    ok = abs(dm["accuracy"] - rm["accuracy"]) <= 0.002 and abs(dm["rmse"] - rm["rmse"]) <= 0.02
    print("\nPARITY OK: the board matches the PC INT8 model" if ok else
          "\nPARITY PROBLEM: board and PC INT8 model differ; keep results/ and report it")


if __name__ == "__main__":
    main()
