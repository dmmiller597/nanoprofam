#!/usr/bin/env bash
set -euo pipefail

# Full nanoprofam preset on ProFam-Atlas-style configuration.
python src/nanoprofam/train.py experiment=train_nanoprofam_profam

