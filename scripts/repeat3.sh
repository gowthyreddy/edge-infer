#!/usr/bin/env bash
# Runs bench_container.sh three times: rep1.txt rep2.txt rep3.txt, then touches reps.done
cd "$(dirname "$0")/.."
rm -f rep*.txt reps.done
for i in 1 2 3; do bash scripts/bench_container.sh > rep$i.txt 2>&1; done
touch reps.done
