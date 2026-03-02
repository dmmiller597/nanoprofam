#!/usr/bin/env bash
set -euo pipefail

# Full nanoprofam preset on ProFam-Atlas-style configuration.
uv run python scripts/train_nanoprofam.py experiment=train_nanoprofam_profam

