#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

command -v uv >/dev/null || {
  echo "uv is required. Install: https://astral.sh/uv/" >&2
  exit 1
}

DATA_DIR="${NANO_PROFAM_DATA_DIR:-"$ROOT_DIR/../ProFam-atlas"}"
TOKENIZER_FILE="${TOKENIZER_FILE:-"$ROOT_DIR/data/profam_tokenizer.json"}"
RUN_ROOT="${RUN_ROOT:-"$ROOT_DIR/logs/scaling_laws/$(date +%Y-%m-%d_%H-%M-%S)"}"
CSV_PATH="${CSV_PATH:-"$RUN_ROOT/scaling_laws_results.csv"}"
BUDGET_HOURS_PER_RUN="${BUDGET_HOURS_PER_RUN:-2.0}"

mkdir -p "$RUN_ROOT"

# steps represent increasing compute budgets for a fixed architecture.
STEPS=(2000 5000 10000 20000)

for STEPS_VAL in "${STEPS[@]}"; do
  TAG="steps_${STEPS_VAL}"
  RUN_DIR="$RUN_ROOT/$TAG"
  mkdir -p "$RUN_DIR"

  echo "=== Scaling-law run: $TAG ==="
  uv run python scripts/train_nanoprofam.py \
    experiment=cram24h \
    hydra.run.dir="$RUN_DIR" \
    paths.data_dir="$DATA_DIR" \
    tokenizer.tokenizer_file="$TOKENIZER_FILE" \
    extra_callbacks.wall_clock_budget.max_hours="$BUDGET_HOURS_PER_RUN" \
    trainer.max_steps="$STEPS_VAL"

  RUNTIME_HOURS="$(uv run python -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime_hours"])' "$RUN_DIR/training_runtime.json")"

  uv run python scripts/eval_profam.py \
    --checkpoint-dir "$RUN_DIR" \
    --output-dir "$RUN_DIR/leaderboard" \
    --runtime-hours "$RUNTIME_HOURS"

  uv run python scripts/append_scorecard_csv.py \
    --scorecard "$RUN_DIR/leaderboard/scorecard.json" \
    --metrics "$RUN_DIR/leaderboard/metrics.json" \
    --config "$RUN_DIR/leaderboard/config_snapshot.yaml" \
    --output-csv "$CSV_PATH" \
    --run-tag "scaling_${TAG}"
done

echo "Scaling sweep complete: $CSV_PATH"
