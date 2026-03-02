#!/usr/bin/env bash
set -euo pipefail

# Lightweight smoke run using bundled example data.
uv run python scripts/train_nanoprofam.py experiment=train_nanoprofam_example logger=null

