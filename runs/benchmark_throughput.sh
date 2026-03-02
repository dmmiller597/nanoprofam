#!/usr/bin/env bash
set -euo pipefail

# Compare eager vs compile training-step throughput on a tiny synthetic workload.
python scripts/benchmark_throughput.py --device cpu --steps 10 --batch-size 2 --seq-len 128
python scripts/benchmark_throughput.py --device cpu --steps 10 --batch-size 2 --seq-len 128 --compile-model
python scripts/benchmark_throughput.py --device cpu --steps 10 --batch-size 2 --seq-len 128 --optimizer muon_adamw

