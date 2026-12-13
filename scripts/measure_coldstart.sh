#!/usr/bin/env bash
# Measures how long the stack takes to go from "nothing running" to a healthy API.
#   bash scripts/measure_coldstart.sh          # warm start (model + index already cached)
#   bash scripts/measure_coldstart.sh --cold   # true cold start (deletes cached volumes first)
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=warm
docker compose down >/dev/null 2>&1 || true
if [[ "${1:-}" == "--cold" ]]; then
  MODE=cold
  docker compose down -v >/dev/null 2>&1 || true
fi
docker compose build -q

START=$(date +%s.%N)
docker compose up -d >/dev/null
until curl -sf localhost:8000/health | grep -q '"ollama":"ok"'; do sleep 1; done
END=$(date +%s.%N)

SECS=$(python3 -c "print(round($END - $START, 1))")
IMAGE_MB=$(docker image inspect rag-docker-stack:latest --format '{{.Size}}' | python3 -c "import sys; print(round(int(sys.stdin.read())/1e6))")

mkdir -p experiments/results
OUT=experiments/results/coldstart.csv
[[ -f $OUT ]] || echo "timestamp,mode,seconds_to_healthy,api_image_mb" > "$OUT"
echo "$(date -Iseconds),$MODE,$SECS,$IMAGE_MB" >> "$OUT"
echo "$MODE start: ${SECS}s to healthy API. API image: ${IMAGE_MB} MB. Saved to $OUT"
