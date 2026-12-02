#!/usr/bin/env bash
# Same sweep as bench_container.sh, but runs build/run_pipeline directly, pinned to CPUS cores.
#   CPU_LIST=0,2 ./scripts/bench_native.sh | tee bench.txt
# Env: CPU_LIST (default 0,2: two different physical cores on SMT machines), THREADS (default "1 2 4")
set -euo pipefail
cd "$(dirname "$0")/.."
CPU_LIST=${CPU_LIST:-0,2}
echo "# $(uname -m), pinned to cpus $CPU_LIST (native, no memory cap)"
run() {
  echo; echo "## $1"; shift
  taskset -c "$CPU_LIST" ./build/run_pipeline data/robot_camera.avi --models models "$@" |
    grep -E 'throughput|processed|latency|detect|emotion|peak|CPU'
}
for t in ${THREADS:-1 2 4}; do
  run "30 fps drop-oldest, emotion-threads $t" --emotion-threads "$t" --intra-threads 1
  run "max speed --block, emotion-threads $t" --emotion-threads "$t" --intra-threads 1 --fps 0 --block
done
