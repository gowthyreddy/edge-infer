#!/usr/bin/env bash
# Sweeps --detect-every / --classify-every on one video. For each setting: accuracy against the
# every-frame run (max speed, no drops), then throughput and CPU at max speed, then latency at 30 fps.
#   CPU_LIST=0,2 ./scripts/bench_skip.sh data/robot_camera.avi | tee skip.txt
set -euo pipefail
cd "$(dirname "$0")/.."
VIDEO=$1; CPU_LIST=${CPU_LIST:-0,2}; OUT=$(mktemp -d)
echo "# $VIDEO, $(uname -m), pinned to cpus $CPU_LIST, FP32, 1 preprocess thread, 2 emotion threads, 1 ORT thread"
run() {  # args to run_pipeline
  taskset -c "$CPU_LIST" ./build/run_pipeline "$VIDEO" --models models --threads 1 --emotion-threads 2 \
    --intra-threads 1 "$@"
}
run --block --fps 0 --print > "$OUT/ref.txt"
for cfg in "1 1" "2 1" "4 1" "8 1" "1 2" "1 4" "1 8" "1 16" "4 8" "8 16"; do
  set -- $cfg
  echo; echo "## detect-every $1, classify-every $2"
  args=(--detect-every "$1" --classify-every "$2")
  run "${args[@]}" --block --fps 0 --print > "$OUT/run.txt"
  python3 reference/compare_skip.py "$OUT/ref.txt" "$OUT/run.txt"
  grep -E '^throughput|^CPU' "$OUT/run.txt"
  run "${args[@]}" | grep -E 'processed:|latency|^CPU'
done
