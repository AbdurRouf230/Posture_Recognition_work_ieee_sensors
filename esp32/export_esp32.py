"""Export the paper model (ThermalNet v2-DW, runs/thermalnet/seed7-9.pt) to full-INT8 TensorFlow Lite for the
XIAO ESP32-S3 and write one Arduino sketch folder per seed.

Run once on the PC (no board needed; needs tensorflow==2.21), from the repository root:
    python esp32/export_esp32.py [seed ...]

Per seed:
 1. Rebuild the network as a TensorFlow graph (batch norm folded, NHWC). Equivalent rewrites, chosen so that the
    ESP-NN accelerated kernels run every heavy layer (same function, same weights):
      PixelUnshuffle(r) + 1x1 conv  -> r x r convolution with stride r
      global mean (SE, class head)  -> AVERAGE_POOL_2D over the whole map
      dilated 3x3 depthwise (d=2)   -> 5x5 depthwise with zeros between the taps
      SE scaling x * s              -> BROADCAST_TO + same-shape MUL
 2. Check that the float graph reproduces PyTorch on 1,000 test frames.
 3. Full-INT8 conversion (int8 input and outputs, per-channel weights), calibrated on 1,024 training frames.
 4. Run the INT8 model on the PC (TFLite reference kernels) with exactly the board's preprocessing, on the
    17,736 test frames and the 2,748 inference-set frames. The board must reproduce these outputs.
 5. Write models/seed<N>/ (tflite, meta, PC reference outputs) and Arduino/ThermalNet_v2_seed<N>/ (sketch).
Also writes data/test_frames.npz and data/inference_frames.npz (raw deg C frames + labels) for bench_esp32.py.

Board preprocessing (= ThermalNet InputNorm in main.py): median = the LOWER of the two middle values of the 768
sorted pixels (torch.median), x = ((t - median) - mean) / std, int8 quantization, plus the fixed x / y channels.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

HERE = Path(__file__).resolve().parent
WD = HERE.parent
sys.path.insert(0, str(WD / "src"))
from data import build_arrays  # noqa: E402
from main import thermalnet_from_cfg  # noqa: E402
from metrics import compute_metrics  # noqa: E402

SEEDS = (7, 8, 9)
SCALE = np.array([32, 24] * 4, np.float32)
ARENA_KB = 200                       # starting guess; the sketch measures the exact arena with PSRAM
N_CALIB = 1024
SKETCH = "ThermalNet_v2_seed{}"
OP_CALL = {"ADD": "AddAdd", "CONV_2D": "AddConv2D", "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
           "FULLY_CONNECTED": "AddFullyConnected", "MEAN": "AddMean", "PAD": "AddPad", "RESHAPE": "AddReshape",
           "MUL": "AddMul", "LOGISTIC": "AddLogistic", "RELU": "AddRelu", "CONCATENATION": "AddConcatenation",
           "QUANTIZE": "AddQuantize", "DEQUANTIZE": "AddDequantize", "SPACE_TO_BATCH_ND": "AddSpaceToBatchNd",
           "BATCH_TO_SPACE_ND": "AddBatchToSpaceNd", "TRANSPOSE": "AddTranspose", "SUB": "AddSub",
           "AVERAGE_POOL_2D": "AddAveragePool2D", "SPACE_TO_DEPTH": "AddSpaceToDepth",
           "BROADCAST_TO": "AddBroadcastTo"}


# ============================================================================ PyTorch -> TensorFlow
def np_(t):
    return t.detach().double().numpy()


def fold_w(w, b, bn):
    """Conv weight (O, I, kh, kw) [+ bias] [+ eval BatchNorm] -> folded weight, bias (float64)."""
    b = np.zeros(w.shape[0]) if b is None else b
    if bn is not None:
        s = np_(bn.weight) / np.sqrt(np_(bn.running_var) + bn.eps)
        w = w * s[:, None, None, None]
        b = (b - np_(bn.running_mean)) * s + np_(bn.bias)
    return w, b


def conv(x, m, bn=None):
    """nn.Conv2d (dense or depthwise) [+ BN] as a TF op (no activation)."""
    w, b = fold_w(np_(m.weight), None if m.bias is None else np_(m.bias), bn)
    s, p, d = m.stride[0], m.padding[0], m.dilation[0]
    k = m.kernel_size[0]
    if s == 1 and 2 * p == d * (k - 1):
        pad = "SAME"
    else:
        x = tf.pad(x, [[0, 0], [p, p], [p, p], [0, 0]]) if p else x
        pad = "VALID"
    if m.groups == 1:
        y = tf.nn.conv2d(x, tf.constant(np.transpose(w, (2, 3, 1, 0)).astype(np.float32)), s, pad, dilations=d)
    else:
        assert m.groups == m.in_channels == m.out_channels, "only depthwise grouped convs"
        if d > 1:
            # dilated k x k kernel == (d(k-1)+1)^2 kernel with zeros between the taps: same output, but no
            # dilation, so ESP-NN runs it (TFLM falls back to the slow reference kernel for dilation > 1)
            assert s == 1 and pad == "SAME"
            ke = d * (k - 1) + 1
            we = np.zeros(w.shape[:2] + (ke, ke))
            we[:, :, ::d, ::d] = w
            w, d = we, 1
        kern = tf.constant(np.transpose(w, (2, 3, 0, 1)).astype(np.float32))        # kh kw C 1
        y = tf.raw_ops.DepthwiseConv2dNative(input=x, filter=kern, strides=[1, s, s, 1], padding=pad,
                                             dilations=[1, d, d, 1])
    return tf.nn.bias_add(y, tf.constant(b.astype(np.float32)))


def seq(mods, x):
    """Sequential of Conv2d [BatchNorm2d] [ReLU] ... (conv_bn_relu, dw_sep)."""
    mods = list(mods)
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, torch.nn.Conv2d):
            bn = mods[i + 1] if i + 1 < len(mods) and isinstance(mods[i + 1], torch.nn.BatchNorm2d) else None
            x = conv(x, m, bn)
            i += 2 if bn is not None else 1
        elif isinstance(m, torch.nn.ReLU):
            x = tf.nn.relu(x)
            i += 1
        elif isinstance(m, torch.nn.Sequential):
            x = seq(m, x)
            i += 1
        else:
            x = block(m, x)
            i += 1
    return x


def gap(x):
    """Global average pool as AVERAGE_POOL_2D over the whole map (= mean; ESP-NN runs it, TFLM's int8 MEAN
    is a slow reference kernel)."""
    return tf.nn.avg_pool2d(x, ksize=[x.shape[1], x.shape[2]], strides=1, padding="VALID")


def se(m, x):
    g = m.gate                                   # AvgPool, Conv, ReLU, Conv, Sigmoid
    s = gap(x)
    s = tf.nn.relu(conv(s, g[1]))
    s = tf.sigmoid(conv(s, g[3]))
    # explicit BROADCAST_TO + same-shape MUL (ESP-NN); a broadcasting MUL uses the slow reference kernel
    return x * tf.broadcast_to(s, [tf.shape(x)[0], x.shape[1], x.shape[2], x.shape[3]])


def block(m, x):
    name = type(m).__name__
    if name == "ResidualBlock":
        y = seq(m.block, x)
        if type(m.se).__name__ == "SE":
            y = se(m.se, y)
        return tf.nn.relu(x + y)
    raise TypeError(name)


def lateral(lat, x):
    """PixelUnshuffle(r) -> Conv1x1 -> BN -> ReLU  ==  Conv r x r, stride r -> BN -> ReLU (same arithmetic)."""
    r = lat[0].downscale_factor
    c1 = lat[1][0]
    w = np_(c1.weight)                                       # (O, C*r*r, 1, 1), input index c*r*r + i*r + j
    w = w.reshape(w.shape[0], -1, r, r)                      # (O, C, r, r): kernel row i, column j
    w, b = fold_w(w, None, lat[1][1])
    y = tf.nn.conv2d(x, tf.constant(np.transpose(w, (2, 3, 1, 0)).astype(np.float32)), r, "VALID")
    return tf.nn.relu(tf.nn.bias_add(y, tf.constant(b.astype(np.float32))))


def graph(net, x):
    """x: N x 24 x 32 x 3 (normalized frame, x map, y map) -> class logits N x 8, box raw N x 8."""
    f = net.features
    s1 = seq(f.stage1, x)
    s2 = seq(f.stage2, s1)
    s3 = seq(f.stage3, s2)
    m = tf.concat([s3, lateral(f.lat1, s1), lateral(f.lat2, s2)], axis=-1)
    m = seq(f.merge, m)
    lin = net.class_head[2]
    cls = tf.matmul(tf.reshape(gap(m), [-1, m.shape[3]]), tf.constant(lin.weight.detach().numpy().T)) \
        + tf.constant(lin.bias.detach().numpy())
    y = tf.nn.relu(conv(m, net.box_head[0]))
    h, w, c = y.shape[1], y.shape[2], y.shape[3]
    wl = net.box_head[3].weight.detach().numpy().reshape(8, c, h, w).transpose(2, 3, 1, 0).reshape(h * w * c, 8)
    box = tf.matmul(tf.reshape(y, [-1, h * w * c]), tf.constant(wl)) + tf.constant(net.box_head[3].bias.detach().numpy())
    return cls, box


# ============================================================================ preprocessing (= sketch)
def coords_hw2():
    cols = np.linspace(-1, 1, 32, dtype=np.float32)
    rows = np.linspace(-1, 1, 24, dtype=np.float32)
    return np.stack(np.meshgrid(cols, rows, indexing="xy"), -1)          # [..., 0] = x (column), [..., 1] = y


def normalise(raw768, mean, std):
    t = np.asarray(raw768, np.float32)
    med = np.sort(t)[383]                                                 # torch.median: lower middle value
    return ((t - med) - np.float32(mean)) / np.float32(std)


def round_half_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def quantise(v, scale, zp):
    return np.clip(round_half_away(np.asarray(v, np.float32) / np.float32(scale)) + zp, -128, 127).astype(np.int8)


# ============================================================================ C export
def c_array(name, data, per_line=20):
    rows = [",".join(f"0x{b:02x}" for b in data[i:i + per_line]) for i in range(0, len(data), per_line)]
    return f"alignas(16) const unsigned char {name}[] = {{\n" + ",\n".join(rows) + "\n};\n"


def write_c(folder, seed, tfl, meta, coord_q, ops):
    calls = " ".join(f"r.{OP_CALL[o]}();" for o in ops)
    h = [f"// Generated by esp32/export_esp32.py: ThermalNet v2-DW, seed {seed}. Do not edit.",
         "#pragma once", "#include <cstdint>", "",
         '#define TN_MODEL_NAME "thermalnet_v2"', f"#define THERMALNET_SEED {seed}", f"#define TN_ARENA_KB {ARENA_KB}",
         f"#define TN_CLASS_OUTPUT {meta['class_output_index']}   // output tensor index of the 8 class logits",
         f"#define TN_BOX_OUTPUT {meta['box_output_index']}     // output tensor index of the 8 box values",
         f"constexpr float kTrainMean = {meta['train_mean']!r}f;",
         f"constexpr float kTrainStd = {meta['train_std']!r}f;",
         f"constexpr float kInputScale = {meta['input_scale']!r}f;",
         f"constexpr int kInputZeroPoint = {meta['input_zero_point']};",
         f"constexpr unsigned int kModelDataLen = {len(tfl)};",
         f"// TFLite builtin ops of this model: {', '.join(ops)}",
         f"#define TN_NUM_OPS {len(ops)}",
         f"#define TN_REGISTER_OPS(r) {{ {calls} }}",
         "extern const unsigned char g_model_data[];",
         "// Quantized x/y coordinate channels, row-major 24x32, interleaved [x, y] per pixel.",
         "extern const int8_t g_coord_q[1536];", ""]
    (folder / "model_data.h").write_text("\n".join(h), encoding="utf-8")
    coords = ",".join(str(int(v)) for v in coord_q.ravel())
    cc = (f"// Generated by esp32/export_esp32.py: ThermalNet v2-DW, seed {seed}. Do not edit.\n"
          '#include "model_data.h"\n\n' + c_array("g_model_data", tfl) + f"\nconst int8_t g_coord_q[1536] = {{{coords}}};\n")
    (folder / "model_data.cpp").write_text(cc, encoding="utf-8")


def op_names(tfl):
    from tensorflow.lite.python import schema_py_generated as schema
    m = schema.Model.GetRootAsModel(tfl, 0)
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    return sorted({names[max(m.OperatorCodes(i).BuiltinCode(), m.OperatorCodes(i).DeprecatedBuiltinCode())]
                   for i in range(m.OperatorCodesLength())})


def score(logits, boxes, labels, target):
    m = compute_metrics(logits, boxes, labels, target)
    return {k: float(m[k]) for k in ("accuracy", "count_accuracy", "posture_macro_f1", "det_f1", "rmse", "mean_iou")}


def run_int8(it, raw, meta, coord_q):
    inp = it.get_input_details()[0]["index"]
    outs = it.get_output_details()
    cq = np.zeros((len(raw), 8), np.int8)
    bq = np.zeros((len(raw), 8), np.int8)
    x = np.zeros((1, 24, 32, 3), np.int8)
    x[0, :, :, 1:] = coord_q
    for n, frame in enumerate(raw):
        x[0, :, :, 0] = quantise(normalise(frame, meta["train_mean"], meta["train_std"]),
                                 meta["input_scale"], meta["input_zero_point"]).reshape(24, 32)
        it.set_tensor(inp, x)
        it.invoke()
        cq[n] = it.get_tensor(outs[meta["class_output_index"]]["index"])[0]
        bq[n] = it.get_tensor(outs[meta["box_output_index"]]["index"])[0]
    return cq, bq


def decode(cq, bq, meta):
    logits = (cq.astype(np.float32) - meta["class_zero_point"]) * meta["class_scale"]
    raw = (bq.astype(np.float32) - meta["box_zero_point"]) * meta["box_scale"]
    return logits, (1 / (1 + np.exp(-raw)) * SCALE).astype(np.float32)


# ============================================================================ main
def main():
    arrays, _ = build_arrays(torch.device("cpu"))
    take = lambda s: (s["t"]["images"].numpy().reshape(-1, 768).astype(np.float32), s["labels"], s["boxes"])
    sets = {"test": arrays["test"], "inference": arrays["inference"]}
    (HERE / "data").mkdir(exist_ok=True)
    for name, s in sets.items():
        raw, labels, boxes = take(s)
        np.savez_compressed(HERE / "data" / f"{name}_frames.npz", raw=raw, labels=labels, boxes=boxes,
                            sample_id=s["sample_id"], room=s["room"])
        print(f"data/{name}_frames.npz: {len(raw):,} frames", flush=True)
    train_raw = arrays["train"]["t"]["images"].numpy().reshape(-1, 768)[:N_CALIB]
    coords = coords_hw2()
    summary_path = HERE / "models" / "export_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    seeds = [int(v) for v in sys.argv[1:]] or list(SEEDS)        # e.g. "export_esp32.py 9" redoes seed 9 only
    for seed in seeds:
        ck = torch.load(WD / "runs" / "thermalnet" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
        net = thermalnet_from_cfg(ck["cfg"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        mean, std = float(net.prep.mean), float(net.prep.std)
        params = int(sum(p.numel() for p in net.parameters()))

        # 2. float parity on 1,000 test frames
        raw_t, lab_t, box_t = take(sets["test"])
        sub = raw_t[:1000]
        with torch.no_grad():
            pl, pb = net(torch.from_numpy(sub.reshape(-1, 1, 24, 32)))
        x = np.stack([np.concatenate([normalise(f, mean, std).reshape(24, 32, 1), coords], -1) for f in sub])
        tl, tb = graph(net, tf.constant(x))
        d_cls = float(np.abs(tl.numpy() - pl.numpy()).max())
        d_box = float(np.abs(tb.numpy() - pb.numpy()).max())
        print(f"seed {seed}: float TF vs PyTorch max |diff| class {d_cls:.2e}, box logits {d_box:.2e}", flush=True)
        assert d_cls < 2e-3 and d_box < 2e-3, "float graph does not match PyTorch"

        # 3. INT8 conversion
        @tf.function(input_signature=[tf.TensorSpec([1, 24, 32, 3], tf.float32, name="frame")])
        def fwd(inp):
            c, b = graph(net, inp)
            return {"class_logits": c, "box_raw": b}

        def rep():
            for f in train_raw:
                yield [np.concatenate([normalise(f, mean, std).reshape(24, 32, 1), coords], -1)[None].astype(np.float32)]

        cv = tf.lite.TFLiteConverter.from_concrete_functions([fwd.get_concrete_function()], fwd)
        cv.optimizations = [tf.lite.Optimize.DEFAULT]
        cv.representative_dataset = rep
        cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        cv.inference_input_type = tf.int8
        cv.inference_output_type = tf.int8
        tfl = cv.convert()
        ops = op_names(tfl)
        missing = [o for o in ops if o not in OP_CALL]
        assert not missing, f"no resolver call for {missing}"

        # which output tensor is which: compare with the float graph on a few frames
        it = tf.lite.Interpreter(model_content=tfl,
                                 experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        it.allocate_tensors()
        ind = it.get_input_details()[0]
        outs = it.get_output_details()
        in_s, in_z = ind["quantization"]
        coord_q = quantise(coords, in_s, in_z)
        meta = {"model": "thermalnet_v2", "seed": seed, "train_mean": float(np.float32(mean)),
                "train_std": float(np.float32(std)), "input_scale": float(in_s), "input_zero_point": int(in_z),
                "class_output_index": 0, "box_output_index": 1}
        probe_c, probe_b = run_int8(it, sub[:50], meta, coord_q)
        deq = [(probe_c.astype(np.float32) - o["quantization"][1]) * o["quantization"][0] for o in outs[:1]]
        err0 = np.abs(deq[0] - tl.numpy()[:50]).mean()
        deq1 = (probe_b.astype(np.float32) - outs[1]["quantization"][1]) * outs[1]["quantization"][0]
        err1 = np.abs(deq1 - tl.numpy()[:50]).mean()
        if err1 < err0:
            meta["class_output_index"], meta["box_output_index"] = 1, 0
        ci, bi = outs[meta["class_output_index"]], outs[meta["box_output_index"]]
        meta.update({"class_scale": float(ci["quantization"][0]), "class_zero_point": int(ci["quantization"][1]),
                     "box_scale": float(bi["quantization"][0]), "box_zero_point": int(bi["quantization"][1]),
                     "tflite_bytes": len(tfl), "ops": ops, "parameters": params,
                     "input_layout": "int8 NHWC (1,24,32,3); channel 0 = normalized frame, 1 = x, 2 = y",
                     "median_rule": "lower middle value of the 768 sorted pixels (torch.median)",
                     "tensorflow": tf.__version__,
                     "float_graph_max_abs_diff": {"class_logits": d_cls, "box_logits": d_box}})

        # 4. INT8 on the PC with the board's preprocessing, both frame sets
        mdir = HERE / "models" / f"seed{seed}"
        mdir.mkdir(parents=True, exist_ok=True)
        meta["pc_metrics"] = {}
        ref = {}
        for name in ("test", "inference"):
            raw, labels, boxes = take(sets[name])
            cq, bq = run_int8(it, raw, meta, coord_q)
            ref[f"{name}_class_q"], ref[f"{name}_box_q"] = cq, bq
            lg, bx = decode(cq, bq, meta)
            with torch.no_grad():
                fl, fb = [], []
                for i in range(0, len(raw), 2048):
                    a, b = net(torch.from_numpy(raw[i:i + 2048].reshape(-1, 1, 24, 32)))
                    fl.append(a.numpy()); fb.append((torch.sigmoid(b).numpy() * SCALE))
            meta["pc_metrics"][name] = {"pytorch_fp32_cpu": score(np.concatenate(fl), np.concatenate(fb), labels, boxes),
                                        "tflite_int8_pc": score(lg, bx, labels, boxes)}
            m8, m32 = meta["pc_metrics"][name]["tflite_int8_pc"], meta["pc_metrics"][name]["pytorch_fp32_cpu"]
            print(f"seed {seed} {name}: FP32 acc {m32['accuracy']:.4f} rmse {m32['rmse']:.3f} | INT8 acc "
                  f"{m8['accuracy']:.4f} rmse {m8['rmse']:.3f}", flush=True)
        print(f"seed {seed}: {len(tfl):,} B | ops {ops} | class output {meta['class_output_index']}", flush=True)

        # 5. files
        (mdir / "model_int8.tflite").write_bytes(tfl)
        (mdir / "model_meta.json").write_text(json.dumps(meta, indent=1))
        np.savez_compressed(mdir / "reference_outputs.npz", **ref)
        sk = HERE / "Arduino" / SKETCH.format(seed)
        sk.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "sketch_template" / "ThermalNet_ESP32S3.ino", sk / f"{SKETCH.format(seed)}.ino")
        for f in ("thermalnet.cpp", "thermalnet.h"):
            shutil.copy(HERE / "sketch_template" / f, sk / f)
        write_c(sk, seed, tfl, meta, coord_q, ops)
        summary[str(seed)] = {"tflite_bytes": len(tfl), "ops": ops, "parameters": params, **meta["pc_metrics"]}
        summary_path.write_text(json.dumps(summary, indent=1))
    print("done: sketches in", HERE / "Arduino")


if __name__ == "__main__":
    main()
