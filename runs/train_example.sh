#!/usr/bin/env bash
set -euo pipefail

# Lightweight smoke run using bundled example data.
python src/nanoprofam/train.py experiment=train_profam_example \
  model._target_=src.nanoprofam.models.llama.NanoProFamLlamaLitModule \
  logger=null_logger

