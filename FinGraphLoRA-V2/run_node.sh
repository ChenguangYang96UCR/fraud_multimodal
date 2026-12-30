#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m fin.node --data ../data/eth --start 2018-01 --end 2019-01 \
  --cache runs/text_cache --out runs/node_13 --mode both "$@"
