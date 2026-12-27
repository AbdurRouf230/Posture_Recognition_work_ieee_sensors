// ThermalNet v2-DW INT8 inference with TensorFlow Lite Micro on the XIAO ESP32-S3 (Arduino-ESP32 core 3.x).
// Preprocessing matches export_esp32.py (normalise / quantise) exactly.
#pragma once
#include <cstddef>
#include <cstdint>

struct TnOutput {
  int8_t class_q[8];  // raw int8 class logits: L occ, L stand, L sit, L lie, R occ, R stand, R sit, R lie
  int8_t box_q[8];    // raw int8 box values: L xmin ymin xmax ymax, R xmin ymin xmax ymax (before sigmoid)
};

bool tn_init(size_t arena_bytes);           // tensor arena: internal RAM first, PSRAM if it does not fit
const char* tn_error();
uint32_t tn_preprocess(const float* t768);  // median subtraction + z-score + int8 -> input tensor (us)
uint32_t tn_invoke();                       // Invoke() time (us)
void tn_read_outputs(TnOutput* out);
size_t tn_arena_used();
void tn_info_json(char* buf, size_t len);

struct TnOpTime {
  const char* tag;  // operator name
  uint32_t us;      // time of this operator (us)
};
int tn_profile(TnOpTime* out, int max_ops);  // one Invoke() with per-operator timing; returns the op count
