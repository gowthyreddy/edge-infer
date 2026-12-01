#!/usr/bin/env bash
# Benchmark the Docker image under a CPU/memory cap. Needs data/robot_camera.avi next to the repo.
#   docker build -t edge-infer . && ./scripts/bench_container.sh | tee bench.txt
# Env: CPUS (default 2), MEM (default 2g), THREADS (emotion-thread counts to sweep, default "1 2 4")
set -euo pipefail
cd "$(dirname "$0")/.."
CPUS=${CPUS:-2}; MEM=${MEM:-2g}
echo "# $(uname -m), $(nproc) cpus on host, capped at --cpus $CPUS --memory $MEM"
run() {  # label, run_pipeline args...
  echo; echo "## $1"; shift
  docker run --rm --cpus "$CPUS" --memory "$MEM" -v "$PWD/data:/data" --entrypoint ./run_pipeline \
    edge-infer /data/robot_camera.avi "$@" | grep -E 'throughput|processed|latency|detect|emotion|peak|CPU'
}
for t in ${THREADS:-1 2 4}; do
  run "30 fps drop-oldest, emotion-threads $t" --emotion-threads "$t" --intra-threads 1
  run "max speed --block, emotion-threads $t" --emotion-threads "$t" --intra-threads 1 --fps 0 --block
done
