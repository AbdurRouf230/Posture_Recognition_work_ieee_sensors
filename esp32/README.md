# ThermalNet on the Seeed Studio XIAO ESP32-S3

The trained ThermalNet models (`../runs/thermalnet/seed7-9.pt`) are converted to fully 8-bit TensorFlow Lite models
and run with TensorFlow Lite Micro on a XIAO ESP32-S3 (240 MHz). A PC streams recorded test frames to the board over
USB; the board does the input encoding (median subtraction, normalization, 8-bit quantization), runs the network, and
returns its outputs and timings. The PC scores them with the same metric code as the paper (`../src/metrics.py`).

```
PC: bench_esp32.py --USB--> XIAO ESP32-S3: input encoding + 8-bit ThermalNet --USB--> outputs + timings
```

## Results (test set, 17,736 frames, three seeds)

| Model, platform | Size (kB) | Time (ms) | Energy (mJ) | Accuracy (%) | Detection F1 (%) | RMSE (px) |
|---|---|---|---|---|---|---|
| 32-bit, PC (1 thread, AMD Ryzen 5 3600, PyTorch) | 1,030 | 4.6 | – | 98.44 ± 0.17 | 98.5 ± 0.1 | 1.16 ± 0.02 |
| 8-bit, PC (1 thread, TensorFlow Lite) | 345 | 0.64 | – | 98.45 ± 0.20 | 98.5 ± 0.2 | 1.17 ± 0.03 |
| 8-bit, XIAO ESP32-S3 | 345 | 136.1 | 39–108 | 98.45 ± 0.20 | 98.5 ± 0.2 | 1.17 ± 0.03 |

This is Table IV of the paper (`../results/paper_tables/rouf.t4.tex`; `../src/verify_paper_tables.py` rebuilds it
from the files here).

On every test frame and seed the board made the same decision as the 8-bit model on the PC in every image half, and
no output differed by more than one quantization step. Tensor arena: 165 kB in internal RAM. On the board, input
encoding takes 0.70 ms and inference 135.4 ms per frame. Full results: `results/` (`device_table.md`,
`test/seed*/summary.json`, `inference/seed*/summary.json`, per-operator profiles `profile_seed*.json`,
PC latency `pc_latency_seed*.json`, power readings `power_readings_2026-12-26.json`).

Power: the board drew 0.09 to 0.24 A at 3.2 to 3.3 V, read on an external meter by the authors. The paper gives the
bounds 0.29 to 0.79 W (lowest V × lowest I, highest V × highest I) and 39 to 108 mJ per frame (power × 136.1 ms);
these are bounds, not a measured mean.

## Folder

| Path | What |
|---|---|
| `Arduino/ThermalNet_v2_seed7/` (and `seed8`, `seed9`) | ready-to-upload sketches, one per seed |
| `sketch_template/` | shared sketch code (copied into each seed folder by the export) |
| `models/seed<N>/` | 8-bit TFLite model, constants, PC reference outputs |
| `data/test_frames.npz`, `data/inference_frames.npz` | the 17,736 test frames and 2,748 inference-set frames (°C) |
| `export_esp32.py` | PyTorch -> 8-bit TFLite -> sketches (already run; needs `tensorflow==2.21`) |
| `bench_esp32.py` | streams the frames to the board and scores the results |
| `make_device_table.py` | results table (`results/device_table.md`, `results/tab_device.tex`) |
| `pc_latency.py` | PC latency of the 32-bit and 8-bit models (same protocol as the paper) |
| `run_board_seeds.sh` | uploads and benchmarks several seeds in a row with `arduino-cli` |

## Reproducing the board results

1. **Arduino IDE**: install *esp32 by Espressif Systems* 3.x (includes TensorFlow Lite Micro). Tools menu:
   Board **XIAO_ESP32S3**, USB CDC On Boot **Enabled**, PSRAM **OPI PSRAM**, CPU Frequency **240MHz (WiFi)**,
   default partition scheme. The sketch uses 0.78 MB of 3.3 MB (tested with core 3.3.12).
2. **Upload** `Arduino/ThermalNet_v2_seed7/ThermalNet_v2_seed7.ino`. In the Serial Monitor (921600 baud) the board
   prints `READY,thermalnet_v2,7` after a reset. Close the Serial Monitor afterwards.
3. **Run** (from this folder; needs numpy, torch, pyserial):
   ```
   python bench_esp32.py --port COM5 --seed 7 --set test --frames 200          # quick check, must print PARITY OK
   python bench_esp32.py --port COM5 --seed 7 --set test --restart             # all 17,736 frames, about 45 min
   python bench_esp32.py --port COM5 --seed 7 --set inference --restart        # 2,748 frames, about 7 min
   python bench_esp32.py --port COM5 --seed 7 --profile                        # time of every layer
   ```
   A stopped run continues where it stopped when the same command is run again.
4. Repeat for seeds 8 and 9 (or `bash run_board_seeds.sh COM5 7 8 9`), then `python make_device_table.py`.

Optional: `python bench_esp32.py --port COM5 --seed 7 --power 60` runs 60 s idle and 60 s of inference for a reading
on a USB power meter (the paper's power figures were read on an external meter, see above).

## Notes

- The frames are recorded frames streamed over USB, not the live sensor.
- The inference-set frames come from the same room-B recordings as training frames, so their accuracy overstates
  generalization; the test set is the fair comparison.
- Export rewrites (same function, same weights): pixel unshuffle + 1×1 convolution as an r×r stride-r convolution,
  global means as average pooling, and each dilated 3×3 depthwise convolution as a 5×5 one with zeros between the
  taps, so that the ESP-NN optimized kernels run these layers.
