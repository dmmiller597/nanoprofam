#!/usr/bin/env bash
set -euo pipefail

# Compare compile/fp8/muon matrix plus scoring cache throughput.
uv run python scripts/perf_matrix.py --device cpu --steps 6 --batch-size 2 --seq-len 128

