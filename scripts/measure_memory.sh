#!/usr/bin/env bash
# Snapshots memory and CPU of every container in the stack.
#   bash scripts/measure_memory.sh [label]   e.g. label = idle, after-ingest, under-load
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL="${1:-snapshot}"
mkdir -p experiments/results
OUT=experiments/results/memory.csv
[[ -f $OUT ]] || echo "timestamp,label,container,mem_usage,mem_percent,cpu_percent" > "$OUT"
docker stats --no-stream --format '{{.Name}},{{.MemUsage}},{{.MemPerc}},{{.CPUPerc}}' \
  $(docker compose ps -q) | while IFS=, read -r name mem memp cpu; do
    echo "$(date -Iseconds),$LABEL,$name,\"$mem\",$memp,$cpu" | tee -a "$OUT"
  done
