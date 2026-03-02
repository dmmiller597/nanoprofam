#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

command -v uv >/dev/null || {
  echo "uv is required. Install: https://astral.sh/uv/" >&2
  exit 1
}

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found; this canonical track requires 1x A100." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
if [[ "$GPU_NAME" != *"A100"* ]]; then
  echo "Expected NVIDIA A100 for cram24h track, got: ${GPU_NAME:-unknown}" >&2
  exit 1
fi

DATA_DIR="${NANO_PROFAM_DATA_DIR:-"$ROOT_DIR/../ProFam-atlas"}"
TOKENIZER_FILE="${TOKENIZER_FILE:-"$ROOT_DIR/data/profam_tokenizer.json"}"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "Data directory not found: $DATA_DIR" >&2
  exit 1
fi
if [[ ! -f "$TOKENIZER_FILE" ]]; then
  echo "Tokenizer file not found: $TOKENIZER_FILE" >&2
  exit 1
fi

RUN_DIR="${RUN_DIR:-"$ROOT_DIR/logs/speedruns/$(date +%Y-%m-%d_%H-%M-%S)_cram24h"}"
mkdir -p "$RUN_DIR"

echo "Starting canonical protein speedrun"
echo "Run dir: $RUN_DIR"
echo "GPU: $GPU_NAME"
echo "Data dir: $DATA_DIR"

START_TS="$(date +%s)"

uv run python src/train.py \
  experiment=cram24h \
  hydra.run.dir="$RUN_DIR" \
  paths.data_dir="$DATA_DIR" \
  tokenizer.tokenizer_file="$TOKENIZER_FILE" \
  logger=null \
  "$@"

END_TS="$(date +%s)"
RUNTIME_SEC="$((END_TS - START_TS))"
RUNTIME_HOURS="$(awk -v s="$RUNTIME_SEC" 'BEGIN { printf "%.6f", s / 3600.0 }')"

cat > "$RUN_DIR/training_runtime.json" <<EOF
{
  "runtime_hours": ${RUNTIME_HOURS},
  "runtime_seconds": ${RUNTIME_SEC},
  "track": "24h_single_a100"
}
EOF

uv run python scripts/eval_profam.py \
  --checkpoint-dir "$RUN_DIR" \
  --output-dir "$RUN_DIR/leaderboard" \
  --runtime-hours "$RUNTIME_HOURS" \
  --max-runtime-hours 24.0 \
  --require-a100

ARTIFACTS=(
  "scorecard.json"
  "metrics.json"
  "hardware.json"
  "config_snapshot.yaml"
)
if [[ -f "$RUN_DIR/leaderboard/report.md" ]]; then
  ARTIFACTS+=("report.md")
fi

tar -czf "$RUN_DIR/leaderboard_submission.tar.gz" -C "$RUN_DIR/leaderboard" "${ARTIFACTS[@]}"

echo "Canonical speedrun completed."
echo "Runtime hours: $RUNTIME_HOURS"
echo "Scorecard: $RUN_DIR/leaderboard/scorecard.json"
echo "Submission bundle: $RUN_DIR/leaderboard_submission.tar.gz"
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

command -v uv >/dev/null || {
  echo "uv is required. Install: https://astral.sh/uv/" >&2
  exit 1
}

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found; this canonical track requires 1x A100." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
if [[ "$GPU_NAME" != *"A100"* ]]; then
  echo "Expected NVIDIA A100 for cram24h track, got: ${GPU_NAME:-unknown}" >&2
  exit 1
fi

DATA_DIR="${NANO_PROFAM_DATA_DIR:-"$ROOT_DIR/../ProFam-atlas"}"
TOKENIZER_FILE="${TOKENIZER_FILE:-"$ROOT_DIR/data/profam_tokenizer.json"}"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "Data directory not found: $DATA_DIR" >&2
  exit 1
fi
if [[ ! -f "$TOKENIZER_FILE" ]]; then
  echo "Tokenizer file not found: $TOKENIZER_FILE" >&2
  exit 1
fi

RUN_DIR="${RUN_DIR:-"$ROOT_DIR/logs/speedruns/$(date +%Y-%m-%d_%H-%M-%S)_cram24h"}"
mkdir -p "$RUN_DIR"

echo "Starting canonical protein speedrun"
echo "Run dir: $RUN_DIR"
echo "GPU: $GPU_NAME"
echo "Data dir: $DATA_DIR"

START_TS="$(date +%s)"

uv run python scripts/train_nanoprofam.py \
  experiment=cram24h \
  hydra.run.dir="$RUN_DIR" \
  paths.data_dir="$DATA_DIR" \
  tokenizer.tokenizer_file="$TOKENIZER_FILE" \
  "$@"

END_TS="$(date +%s)"
RUNTIME_SEC="$((END_TS - START_TS))"
RUNTIME_HOURS="$(awk -v s="$RUNTIME_SEC" 'BEGIN { printf "%.6f", s / 3600.0 }')"

cat > "$RUN_DIR/training_runtime.json" <<EOF
{
  "runtime_hours": ${RUNTIME_HOURS},
  "runtime_seconds": ${RUNTIME_SEC},
  "track": "24h_single_a100"
}
EOF

uv run python scripts/eval_profam.py \
  --checkpoint-dir "$RUN_DIR" \
  --output-dir "$RUN_DIR/leaderboard" \
  --runtime-hours "$RUNTIME_HOURS" \
  --max-runtime-hours 24.0 \
  --require-a100

ARTIFACTS=(
  "scorecard.json"
  "metrics.json"
  "hardware.json"
  "config_snapshot.yaml"
)
if [[ -f "$RUN_DIR/leaderboard/report.md" ]]; then
  ARTIFACTS+=("report.md")
fi

tar -czf "$RUN_DIR/leaderboard_submission.tar.gz" -C "$RUN_DIR/leaderboard" "${ARTIFACTS[@]}"

echo "Canonical speedrun completed."
echo "Runtime hours: $RUNTIME_HOURS"
echo "Scorecard: $RUN_DIR/leaderboard/scorecard.json"
echo "Submission bundle: $RUN_DIR/leaderboard_submission.tar.gz"
