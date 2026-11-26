#!/bin/bash
# Remaining speed runs for the new embedding models (MLDR en dev positives, 200 docs). Results append to benchmarks/results.csv.
cd /home/vincesz/clawmarc
source myenv/bin/activate
R=/home/vincesz/clawmarc/runs/bench-new-models
run() { echo "== $* $(date +%T)"; python -m mintkit bench mldr-200 --allow-remote-code --runs-dir $R "$@" 2>&1 | grep -iE "documents/s|error|Traceback|OutOfMemory" | tail -3; }
run --models qwen3 --precision fp32 --repeat 2
run --models qwen3 --precision fp16 --repeat 2
run --models jina-v3 --precision fp32 --repeat 2
run --models jina-v3 --precision fp16 --repeat 2
run --models jina-v4 --precision fp16 --repeat 1
echo "== done $(date +%T)"
# jina-v4 at the default 64 chunks per batch ran out of GPU memory; 8 fits.
