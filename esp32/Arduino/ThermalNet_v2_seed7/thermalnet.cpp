// ThermalNet v2-DW INT8 inference with TensorFlow Lite Micro (bundled with the Arduino-ESP32 core 3.x,
// ESP-NN optimized kernels on the ESP32-S3). Generated model constants are in model_data.h.
#include "thermalnet.h"

#include <Arduino.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
constexpr int kPixels = 768;
const tflite::Model* g_model = nullptr;
tflite::MicroInterpreter* g_interp = nullptr;
uint8_t* g_arena = nullptr;
size_t g_arena_size = 0;
bool g_arena_psram = false;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_class = nullptr;
TfLiteTensor* g_box = nullptr;
char g_error[160] = "";
float g_sorted[kPixels];

// Per-operator timing (only while g_prof.on; otherwise BeginEvent/EndEvent return at once).
class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMax = 160;
  bool on = false;
  int n = 0;
  const char* tag[kMax];
  int64_t t0[kMax], t1[kMax];
  uint32_t BeginEvent(const char* t) override {
    if (!on || n >= kMax) return kMax;
    tag[n] = t;
    t0[n] = esp_timer_get_time();
    return n++;
  }
  void EndEvent(uint32_t h) override {
    if (h < kMax) t1[h] = esp_timer_get_time();
  }
};
OpProfiler g_prof;
}  // namespace

const char* tn_error() { return g_error; }

bool tn_init(size_t arena_bytes) {
  g_model = tflite::GetModel(g_model_data);
  if (g_model->version() != TFLITE_SCHEMA_VERSION) {
    snprintf(g_error, sizeof(g_error), "model schema %lu != %d", (unsigned long)g_model->version(),
             TFLITE_SCHEMA_VERSION);
    return false;
  }
  static tflite::MicroMutableOpResolver<TN_NUM_OPS> resolver;
  TN_REGISTER_OPS(resolver);  // exactly the ops listed in model_data.h

  // 1. With PSRAM: plan the model once in a large PSRAM arena to learn the exact arena size it needs.
  size_t want = arena_bytes;
  if (psramFound()) {
    const size_t probe_bytes = 2u * 1024u * 1024u;
    uint8_t* probe =
        static_cast<uint8_t*>(heap_caps_aligned_alloc(16, probe_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (probe != nullptr) {
      tflite::MicroInterpreter* p = new tflite::MicroInterpreter(g_model, resolver, probe, probe_bytes);
      if (p->AllocateTensors() == kTfLiteOk) want = (p->arena_used_bytes() + 1024 + 15) & ~static_cast<size_t>(15);
      delete p;
      heap_caps_free(probe);
    }
  }
  // 2. Real arena: internal RAM if it fits (fast), PSRAM otherwise. Grow in 4 KB steps if planning needs more.
  for (int attempt = 0; attempt < 16; ++attempt, want += 4096) {
    g_arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, want, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    g_arena_psram = false;
    if (g_arena == nullptr && psramFound()) {
      g_arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, want, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
      g_arena_psram = g_arena != nullptr;
    }
    if (g_arena == nullptr) {
      snprintf(g_error, sizeof(g_error), "cannot allocate %u byte arena (largest internal block %u, enable PSRAM)",
               (unsigned)want, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
      return false;
    }
    g_interp = new tflite::MicroInterpreter(g_model, resolver, g_arena, want, nullptr, &g_prof);
    if (g_interp->AllocateTensors() == kTfLiteOk) break;
    delete g_interp;
    g_interp = nullptr;
    heap_caps_free(g_arena);
    g_arena = nullptr;
  }
  if (g_interp == nullptr) {
    snprintf(g_error, sizeof(g_error), "AllocateTensors failed up to %u bytes", (unsigned)want);
    return false;
  }
  g_arena_size = want;
  g_input = g_interp->input(0);
  if (g_input->type != kTfLiteInt8 || g_input->bytes != kPixels * 3) {
    snprintf(g_error, sizeof(g_error), "unexpected input tensor (type %d, %u bytes)", g_input->type,
             (unsigned)g_input->bytes);
    return false;
  }
  if (g_interp->outputs_size() != 2) {
    snprintf(g_error, sizeof(g_error), "expected 2 output tensors, got %u", (unsigned)g_interp->outputs_size());
    return false;
  }
  g_class = g_interp->output(TN_CLASS_OUTPUT);
  g_box = g_interp->output(TN_BOX_OUTPUT);
  if (g_class->bytes != 8 || g_box->bytes != 8) {
    snprintf(g_error, sizeof(g_error), "output tensors are not 8 + 8 int8 values");
    return false;
  }
  return true;
}

uint32_t tn_preprocess(const float* t) {
  const int64_t start = esp_timer_get_time();
  memcpy(g_sorted, t, sizeof(float) * kPixels);
  std::nth_element(g_sorted, g_sorted + kPixels / 2 - 1, g_sorted + kPixels);
  const float med = g_sorted[kPixels / 2 - 1];  // lower middle value = torch.median of the training code
  int8_t* dst = g_input->data.int8;
  for (int i = 0; i < kPixels; ++i) {
    const float v = ((t[i] - med) - kTrainMean) / kTrainStd;
    long q = lroundf(v / kInputScale) + kInputZeroPoint;
    q = q < -128 ? -128 : (q > 127 ? 127 : q);
    dst[3 * i] = static_cast<int8_t>(q);
    dst[3 * i + 1] = g_coord_q[2 * i];
    dst[3 * i + 2] = g_coord_q[2 * i + 1];
  }
  return static_cast<uint32_t>(esp_timer_get_time() - start);
}

uint32_t tn_invoke() {
  const int64_t start = esp_timer_get_time();
  g_interp->Invoke();
  return static_cast<uint32_t>(esp_timer_get_time() - start);
}

void tn_read_outputs(TnOutput* out) {
  memcpy(out->class_q, g_class->data.int8, 8);
  memcpy(out->box_q, g_box->data.int8, 8);
}

size_t tn_arena_used() { return g_interp ? g_interp->arena_used_bytes() : 0; }

void tn_info_json(char* buf, size_t len) {
  char target[16];
  size_t n = 0;
  for (const char* p = ESP.getChipModel(); *p && n < sizeof(target) - 1; ++p)
    if (*p != '-') target[n++] = static_cast<char>(tolower(*p));
  target[n] = 0;
  snprintf(buf, len,
           "{\"target\":\"%s\",\"model\":\"%s\",\"seed\":%d,\"cores\":%d,\"chip_revision\":%d,"
           "\"cpu_mhz\":%d,\"flash_bytes\":%lu,\"psram_bytes\":%u,\"idf\":\"%s\",\"model_bytes\":%u,"
           "\"sketch_bytes\":%u,\"arena_bytes\":%u,\"arena_used_bytes\":%u,\"arena_in_psram\":%s,"
           "\"free_internal_heap\":%u,\"min_free_internal_heap\":%u,\"framework\":\"arduino-esp32 %s\"}",
           target, TN_MODEL_NAME, THERMALNET_SEED, (int)ESP.getChipCores(), (int)ESP.getChipRevision(),
           (int)ESP.getCpuFreqMHz(), (unsigned long)ESP.getFlashChipSize(), (unsigned)ESP.getPsramSize(),
           ESP.getSdkVersion(), kModelDataLen, (unsigned)ESP.getSketchSize(), (unsigned)g_arena_size,
           (unsigned)tn_arena_used(), g_arena_psram ? "true" : "false",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), ESP_ARDUINO_VERSION_STR);
}

int tn_profile(TnOpTime* out, int max_ops) {
  g_prof.n = 0;
  g_prof.on = true;
  g_interp->Invoke();
  g_prof.on = false;
  const int n = std::min(g_prof.n, max_ops);
  for (int i = 0; i < n; ++i) {
    out[i].tag = g_prof.tag[i];
    out[i].us = static_cast<uint32_t>(g_prof.t1[i] - g_prof.t0[i]);
  }
  return n;
}
