#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

DATA_DIR="${DATA_DIR:-/root/autodl-tmp/EuroSAT_RGB}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/hw1_results}"
RUN_NAME="${RUN_NAME:-eurosat_mlp_autodl}"
ENVIRONMENT_OUT="$OUT_DIR/${RUN_NAME}_environment_snapshot.json"
PREFLIGHT_OUT="$OUT_DIR/${RUN_NAME}_preflight_summary.json"
GRADIENT_CHECK_OUT="$OUT_DIR/${RUN_NAME}_gradient_check_summary.json"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-25}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-25}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-25}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-25}"

python -m pip install -r requirements.txt
mkdir -p "$OUT_DIR"
python scripts/environment_snapshot.py \
  --output "$ENVIRONMENT_OUT"
python scripts/preflight.py \
  --data-dir "$DATA_DIR" \
  --project-dir "$PROJECT_DIR" \
  --output "$PREFLIGHT_OUT"
python scripts/gradient_check.py \
  --output "$GRADIENT_CHECK_OUT"
rm -rf "$OUT_DIR/$RUN_NAME"
python run_experiment.py \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_DIR" \
  --run-name "$RUN_NAME"

cp "$ENVIRONMENT_OUT" "$OUT_DIR/$RUN_NAME/environment_snapshot.json"
cp "$PREFLIGHT_OUT" "$OUT_DIR/$RUN_NAME/preflight_summary.json"
cp "$GRADIENT_CHECK_OUT" "$OUT_DIR/$RUN_NAME/gradient_check_summary.json"
tar -czf "$OUT_DIR/${RUN_NAME}_results.tar.gz" -C "$OUT_DIR" "$RUN_NAME"
echo "Results archive: $OUT_DIR/${RUN_NAME}_results.tar.gz"
