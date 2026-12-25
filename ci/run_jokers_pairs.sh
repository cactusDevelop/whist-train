#!/usr/bin/env bash
set -euo pipefail
# Measurement only: 25 joker pairs under 1886, 12 minutes each (~5h, job limit 355 min).
python -u scripts/pair_jokers.py --minutes 12 --workers 4
