#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m fin.v2 --data ../data/eth --start 2018-01 --end 2019-01 \
  --cache runs/text_cache --out runs/v2 --seeds 42 123 2024 2025 2026 \
  --protocols pair continual rolling "$@"
