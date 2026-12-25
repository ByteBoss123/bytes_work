#!/usr/bin/env bash
# Reproduce every number in the README (CPU, ~75 minutes on 2 vCPUs).
set -euo pipefail
cd "$(dirname "$0")"
bash scripts/get_data.sh
python src/prep.py
python src/train_twotower.py transformer 3
python src/score_meanpool.py
python src/rerank.py
python src/latency.py
pytest -q tests
