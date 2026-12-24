#!/usr/bin/env bash
set -euo pipefail
# Measurement only: 22 joker pairs under 55dc, 14 minutes each (~5h20, job limit 355 min).
python -u scripts/pair_jokers.py --minutes 14 --workers 4
