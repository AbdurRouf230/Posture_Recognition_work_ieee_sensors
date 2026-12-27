# Results behind the paper

Every table, figure, and number of the paper, with the file it comes from and the script that makes it. Scripts are in
`../src/` and are run from there. Unless stated otherwise, values are the mean ± sample standard deviation over the
seeds 7, 8, and 9 (held-out recordings: seeds 7 and 8).

To check the tables yourself without training anything:

```bash
cd src
python paper_tables.py          # results/summary.json + paper_numbers.json -> results/tables/tab_*.tex
python verify_paper_tables.py   # compares them, and a rebuilt Table IV, with the paper's tables
```

Expected output: `Table I: 225 numbers, identical`, `Table II: 104 ...`, `Table III: 64 ...`, `Table IV: 26 ...`.

## Files in this folder

| File | Content | Made by |
|---|---|---|
| `summary.json` | scores of every run: Table I models, scratch backbones, ablations, order-invariant loss, room-balanced training, held-out recordings, five-fold cross-validation; Welch *p*-values | `score.py` (reads `../runs/`) |
| `tables.md` | the same as readable Markdown tables | `score.py` |
| `paper_numbers.json` | numbers quoted in the text that are not in `summary.json`: midline analysis, slot-agnostic ablation scores, order-invariant loss, person contrast of the held-out groups | `paper_numbers.py` (reads `../runs/*/seed*_pred.npz`) |
| `latency_table1.json` | single-thread CPU latency (ms) of the 12 Table I networks as printed in Table I and Fig. 4 | `perf.py latency` (see the note below) |
| `latency.json` | a later run of the same latency measurement (differs by up to 0.4 ms; not used in the paper) | `perf.py latency` |
| `quant.json` | file size of the 32-bit model (`fp32_bytes`, 1,025,879 B, Table IV "1,030 kB") and an earlier PyTorch INT8 test (not used in the paper; the paper's 8-bit model is the TensorFlow Lite one in `../esp32/`) | `perf.py int8` |
| `dataset_stats.json` | dataset numbers of Sec. III computed from `../data/` | `dataset_stats.py` |
| `label_quality.json` | automatic room-B labels against the human-checked labels of the 2,740 inference-set frames that have an automatic label (Sec. III-C: 99.95 %, IoU 90.1 %, RMSE 0.86 px) | label-quality check of the annotation pipeline (needs the raw warm-blob detector output, not part of this release) |
| `paper_tables/rouf.t1-t4.tex` | the table bodies exactly as in the paper | copied from the paper |
| `paper_figures/rouf1-5.pdf`, `fig_graphical_abstract.pdf` | the figures exactly as in the paper (`.png` previews at 200 dpi) | `journal_figures.py`, `../figures_src/rouf1.tex` |
| `tables/tab_main.tex`, `tab_ablation.tex`, `tab_holdout.tex` | Tables I-III written again from the stored results (* instead of the paper's footnote letter a) | `paper_tables.py` |

Latency note: `latency_table1.json` holds the timings of the Table I run (AMD Ryzen 5 3600, one thread, PyTorch 2.11,
32-bit, batch size 1, median over seven rounds of 60 inferences). The measurement was repeated afterwards
(`latency.json`); `paper_tables.py` and `journal_figures.py` use `latency_table1.json` so that they give the paper's
values.

## Tables

| Paper | Body | Source |
|---|---|---|
| Table I, test results on the time-based split (12 networks + 3 trained from scratch) | `paper_tables/rouf.t1.tex` | `summary.json` → `table1`, `scratch`; latency `latency_table1.json`; runs `../runs/<model>/` |
| Table II, ablation, order-invariant loss, room-balanced sampling | `paper_tables/rouf.t2.tex` | hard scores `summary.json` → `ablation`, `slot_free`, `room_balanced`; slot-agnostic scores and *p*-values `paper_numbers.json` → `ablation` |
| Table III, held-out room-A recordings (plain and final recipe) | `paper_tables/rouf.t3.tex` | `summary.json` → `holdout`; runs `../runs/holdout_{plain,final}_<group>/` |
| Table IV, before and after quantization | `paper_tables/rouf.t4.tex` | 32-bit: `../runs/thermalnet/seed*.json`, `quant.json`, `latency_table1.json`; 8-bit PC: `../esp32/results/pc_latency_seed*.json`, `../esp32/results/test/seed*/summary.json` (`pc_int8_metrics`); ESP32-S3: same summaries (`device_metrics`, `on_board_us`, `model_bytes`), energy `../esp32/results/power_readings_2026-12-26.json` |

## Figures

| Paper | File | Source |
|---|---|---|
| Fig. 1, system and network | `paper_figures/rouf1.pdf` | `../figures_src/rouf1.tex` (xelatex) |
| Fig. 2, example frames | `paper_figures/rouf2.pdf` | `journal_figures.py` (frames from `../data/`) |
| Fig. 3, slot ambiguity at the midline | `paper_figures/rouf3.pdf` | `journal_figures.py` (box centres from `../data/`) |
| Fig. 4, accuracy and RMSE against latency | `paper_figures/rouf4.pdf` | `journal_figures.py` (`summary.json`, `latency_table1.json`) |
| Fig. 5, box error at the slot boundary | `paper_figures/rouf5.pdf` | `journal_figures.py` (`paper_numbers.json` → `midline`) |
| Graphical abstract | `paper_figures/fig_graphical_abstract.pdf` | `journal_figures.py` (`../runs/thermalnet/seed7_pred.npz`, `../esp32/results/test/`) |

`python journal_figures.py` writes Figs. 2-5 and the graphical abstract to `results/figures/` (Times New Roman is
needed for identical typesetting).

## Numbers in the text

| Section | Number(s) | Source |
|---|---|---|
| III-B, III-D | 59 recordings (33 room A, 26 room B), 91,295 frames, 17,873 / 42,210 / 31,212 empty / single / dual, 8,663 room-A frames, split 61,866 / 8,815 / 17,736, test 3,561 / 8,182 / 5,993 and 1,762 from room A | `dataset_stats.json` (the 130 room-B frames without boxes are counted there but not released) |
| III-C | mean box width 10.4 px (standing) to 16.3 px (lying) in room A | `dataset_stats.json` → `room_A_mean_box_width_px` |
| III-C | automatic vs checked labels: 99.95 %, IoU 90.1 %, RMSE 0.86 px | `label_quality.json` |
| IV-A | ambient 28.9 to 35.1 °C; warmest box pixel 3.2 to 4.1 °C above the median | `dataset_stats.json` |
| IV-A | μ = 0.128 °C, σ = 0.892 °C | stored in the checkpoints, `../runs/thermalnet/seed*.pt` (`InputNorm`) and `seed*.json` → `cfg.norm` |
| IV-B | 228,240 parameters, 17 million multiply-accumulates | `summary.json` → `table1.thermalnet.parameters`, `gflops` (0.034 GFLOPs = 2 × MACs) |
| VI-A | accuracy, RMSE and *p*-values against the backbones and detectors; count accuracy 99.65 %; room A 96.1 %, room B 98.7 % | `summary.json` → `table1.<model>.test`, `.room_A`, `.room_B`, `p_vs_thermalnet` |
| VI-A | scratch vs pretrained (*p* ≥ 0.17; ShuffleNetV2 RMSE 1.22 → 1.64, *p* = 0.016) | `paper_numbers.json` → `scratch` |
| VI-B | RMSE 0.72-0.79 px far from the midline, 9.4-10.0 px within 0.5 px; midline share 38.6 % (34.5-40.8 %), backbones 30.3-41.2 %, detectors 17.7-18.9 %; 15-26 swapped and 162-249 hedged midline frames, 43-63 hedged elsewhere; slot-agnostic RMSE 1.11 px and share 33.4 % | `paper_numbers.json` → `midline.<model>`, `slot_free.agn_midline_share_thermalnet` |
| VI-C | ablation *p*-values | `summary.json` → `ablation.<tag>.p_vs_thermalnet`, `paper_numbers.json` → `ablation` |
| VI-D | order-invariant loss: slot-agnostic 98.47 %, 1.09 px (*p* = 0.87, 0.83); hedged 24-118; share 16-26 %; reslot 98.28 %, IoU 82.8 %, RMSE 1.40 px | `summary.json` → `slot_free`; `paper_numbers.json` → `slot_free` |
| VI-E | held-out accuracies 52-88 % and *p*-values | `summary.json` → `holdout` |
| VI-E | person contrast 1.28-1.69 °C (east/west/centre) vs 1.82-3.18 °C | `paper_numbers.json` → `contrast` |
| VI-E | cross-validation 87.09 ± 1.08 %, RMSE 1.87 ± 0.23 px, *p* = 0.0025; folds 77.3-96.4 %; room A 77.8 %, room B 88.1 %, inference set 85.2 % | `summary.json` → `cv` (runs `../runs/cv5_fold0-4/`) |
| VI-E | room-balanced: room A 96.14 → 97.30 % (*p* = 0.001), room B *p* = 0.15 | `summary.json` → `room_balanced` |
| VI-F | input encoding 0.70 ms, 165 kB arena, same decision in every image half, at most one quantization step | `../esp32/results/test/seed*/summary.json` (`preprocess_us`, `arena_used_bytes`, `agreement_with_pc_int8`) |
| VI-F, VII | 0.09-0.24 A at 3.2-3.3 V, 0.29-0.79 W, 39-108 mJ per frame, 6.9-19 Wh per day | `../esp32/results/power_readings_2026-12-26.json` (read on an external meter; bounds, not a mean) |
| VII | three further ThermalNet runs with the same recipe: 98.23 ± 0.19 %, RMSE 1.24 ± 0.02 px | `../runs/thermalnet_repeat/seed*.json` |
