// ThermalNet v2-DW on the XIAO ESP32-S3: USB bench test.
// The laptop sends recorded thermal frames (deg C, from the dataset) over the USB cable. The board does the
// preprocessing, runs the INT8 model and sends back the raw outputs and timings. No sensor and no Wi-Fi needed.
// The model (seed) is in model_data.cpp/.h of this folder; all three seed folders use the same code.
//
// Arduino IDE (Tools menu):
//   Board: "XIAO_ESP32S3"   (ESP32 boards package by Espressif, version 3.x)
//   USB CDC On Boot: "Enabled"
//   PSRAM: "OPI PSRAM"
//   Partition Scheme: leave the default (sketch 0.78 MB of 3.3 MB; compiled with core 3.3.12)
//   CPU Frequency: "240MHz (WiFi)"
// Then on the laptop (close the Serial Monitor first):
//   python bench_esp32.py --port COM5 --seed 7 --set test
//
// Protocol:
//   host -> board: 0xA5 'I'                          -> "INFO,{json}"
//                  0xA5 'F' idx:u32 768*f32 xor:u8   -> "R,idx,pre_us,inf_us,c0..c7,b0..b7"
//                  0xA5 'L' reps:u16                 -> "L,reps,min,median,p90,max,mean" (us, Invoke only)
//                  0xA5 'P' secs:u16 / 'D' secs:u16  -> back-to-back inference / idle (for a USB power meter)
//                  0xA5 'Q'                          -> "Q,i,op,us" per operator of one Invoke, then "Q,end,n,total_us"
#include <Arduino.h>
#include <algorithm>
#include "esp_timer.h"
#include "model_data.h"
#include "thermalnet.h"

#define HostSerial Serial

static const int kPixels = 768;
static const int kMaxLatencyReps = 2000;
static char g_line[512];
static uint8_t g_payload[kPixels * 4];
static float g_frame[kPixels];
static uint32_t g_lat[kMaxLatencyReps];

static void send_text(const char* s) { HostSerial.write(reinterpret_cast<const uint8_t*>(s), strlen(s)); }

static bool io_read(uint8_t* buf, size_t n, uint32_t timeout_ms = 2000) {
  size_t got = 0;
  uint32_t last = millis();
  while (got < n) {
    const int avail = HostSerial.available();
    if (avail > 0) {
      got += HostSerial.readBytes(buf + got, std::min<size_t>(avail, n - got));
      last = millis();
    } else if (millis() - last > timeout_ms) {
      return false;
    } else {
      delay(0);
    }
  }
  return true;
}

static bool read_u16(uint16_t* v) {
  uint8_t b[2];
  if (!io_read(b, 2)) return false;
  *v = static_cast<uint16_t>(b[0] | (b[1] << 8));
  return true;
}

static bool read_u32(uint32_t* v) {
  uint8_t b[4];
  if (!io_read(b, 4)) return false;
  *v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) | (static_cast<uint32_t>(b[2]) << 16) |
       (static_cast<uint32_t>(b[3]) << 24);
  return true;
}

static void handle_frame() {
  uint32_t idx;
  uint8_t sum;
  if (!read_u32(&idx) || !io_read(g_payload, sizeof(g_payload)) || !io_read(&sum, 1)) {
    send_text("E,timeout\n");
    return;
  }
  uint8_t x = 0;
  for (size_t i = 0; i < sizeof(g_payload); ++i) x ^= g_payload[i];
  if (x != sum) {
    snprintf(g_line, sizeof(g_line), "E,%lu,checksum\n", (unsigned long)idx);
    send_text(g_line);
    return;
  }
  memcpy(g_frame, g_payload, sizeof(g_payload));
  const uint32_t pre = tn_preprocess(g_frame);
  const uint32_t inf = tn_invoke();
  TnOutput o;
  tn_read_outputs(&o);
  int n = snprintf(g_line, sizeof(g_line), "R,%lu,%lu,%lu", (unsigned long)idx, (unsigned long)pre,
                   (unsigned long)inf);
  for (int i = 0; i < 8; ++i) n += snprintf(g_line + n, sizeof(g_line) - n, ",%d", o.class_q[i]);
  for (int i = 0; i < 8; ++i) n += snprintf(g_line + n, sizeof(g_line) - n, ",%d", o.box_q[i]);
  snprintf(g_line + n, sizeof(g_line) - n, "\n");
  send_text(g_line);
}

static void handle_latency() {
  uint16_t reps;
  if (!read_u16(&reps)) return;
  reps = std::min<uint16_t>(std::max<uint16_t>(reps, 1), kMaxLatencyReps);
  uint64_t total = 0;
  for (int i = 0; i < reps; ++i) {
    g_lat[i] = tn_invoke();
    total += g_lat[i];
    delay(1);  // feeds the watchdog; not inside the timed region
  }
  std::sort(g_lat, g_lat + reps);
  snprintf(g_line, sizeof(g_line), "L,%u,%lu,%lu,%lu,%lu,%lu\n", reps, (unsigned long)g_lat[0],
           (unsigned long)g_lat[reps / 2], (unsigned long)g_lat[(reps * 9) / 10], (unsigned long)g_lat[reps - 1],
           (unsigned long)(total / reps));
  send_text(g_line);
}

static TnOpTime g_ops[160];

static void handle_profile() {
  const int n = tn_profile(g_ops, 160);
  uint32_t total = 0;
  for (int i = 0; i < n; ++i) {
    snprintf(g_line, sizeof(g_line), "Q,%d,%s,%lu\n", i, g_ops[i].tag ? g_ops[i].tag : "?", (unsigned long)g_ops[i].us);
    send_text(g_line);
    total += g_ops[i].us;
  }
  snprintf(g_line, sizeof(g_line), "Q,end,%d,%lu\n", n, (unsigned long)total);
  send_text(g_line);
}

static void handle_power(bool active) {
  uint16_t secs;
  if (!read_u16(&secs)) return;
  if (!active) {
    delay(1000UL * secs);
    snprintf(g_line, sizeof(g_line), "D,%u\n", secs);
    send_text(g_line);
    return;
  }
  const int64_t end = esp_timer_get_time() + 1000000LL * secs;
  uint32_t count = 0;
  uint64_t busy = 0;
  while (esp_timer_get_time() < end) {
    busy += tn_invoke();
    ++count;
    delay(1);
  }
  snprintf(g_line, sizeof(g_line), "P,%u,%lu,%llu\n", secs, (unsigned long)count, (unsigned long long)busy);
  send_text(g_line);
}

void setup() {
  HostSerial.setRxBufferSize(16384);
  HostSerial.begin(921600);
  delay(1500);  // native USB: give the host time to open the port
  if (!tn_init(static_cast<size_t>(TN_ARENA_KB) * 1024)) {
    while (true) {
      snprintf(g_line, sizeof(g_line), "ERR,%s\n", tn_error());
      send_text(g_line);
      delay(2000);
    }
  }
  memset(g_frame, 0, sizeof(g_frame));
  tn_preprocess(g_frame);
  tn_invoke();  // warm-up
  snprintf(g_line, sizeof(g_line), "READY,%s,%d\n", TN_MODEL_NAME, THERMALNET_SEED);
  send_text(g_line);
}

void loop() {
  uint8_t b;
  if (!io_read(&b, 1, 1000) || b != 0xA5) return;
  if (!io_read(&b, 1)) return;
  switch (b) {
    case 'I': {
      char info[600];
      tn_info_json(info, sizeof(info));
      snprintf(g_line, sizeof(g_line), "INFO,%s\n", info);
      send_text(g_line);
      break;
    }
    case 'F': handle_frame(); break;
    case 'L': handle_latency(); break;
    case 'P': handle_power(true); break;
    case 'D': handle_power(false); break;
    case 'Q': handle_profile(); break;
    default: send_text("E,unknown command\n");
  }
}
