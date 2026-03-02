#!/usr/bin/env bash
set -euo pipefail

# Unified nanoprofam evaluation runner.
uv run python scripts/eval_profam.py "$@"

