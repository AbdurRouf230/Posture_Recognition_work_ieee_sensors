#!/bin/bash
# Upload and bench the given seeds one after another on the XIAO ESP32-S3, then build the table.
#   bash run_board_seeds.sh COM4 8 9
# Uses the Arduino IDE's bundled arduino-cli (close the IDE / Serial Monitor first) and python with numpy, torch, pyserial.
cd "$(dirname "$0")"
set -o pipefail
PORT=$1; shift
CLI="/c/Program Files/Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe"
FQBN="esp32:esp32:XIAO_ESP32S3:PSRAM=opi,CDCOnBoot=default,CPUFreq=240"
PY=${PY:-python}   # set PY to another interpreter if needed
for s in "$@"; do
  echo "=== seed $s: upload"
  "$CLI" compile --fqbn "$FQBN" --build-path "build/seed$s" "Arduino/ThermalNet_v2_seed$s" | tail -2 || exit 1
  "$CLI" upload -p "$PORT" --fqbn "$FQBN" --input-dir "build/seed$s" "Arduino/ThermalNet_v2_seed$s" | tail -1 || exit 1
  sleep 5
  echo "=== seed $s: test set"
  $PY bench_esp32.py --port "$PORT" --seed "$s" --set test --restart > "results/run_seed${s}_test.log" 2>&1
  grep -h "PARITY" "results/run_seed${s}_test.log" || { echo "seed $s test run failed"; exit 1; }
  echo "=== seed $s: inference set"
  $PY bench_esp32.py --port "$PORT" --seed "$s" --set inference --restart > "results/run_seed${s}_inference.log" 2>&1
  grep -h "PARITY" "results/run_seed${s}_inference.log" || { echo "seed $s inference run failed"; exit 1; }
  $PY bench_esp32.py --port "$PORT" --seed "$s" --profile > "results/run_seed${s}_profile.log" 2>&1
done
$PY make_device_table.py
