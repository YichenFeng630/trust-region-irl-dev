#!/bin/bash
# MTP on PushT with the learned AIRL / TRIRL / SPIRL rewards as its cost (run_mtp_transfer.py).
# Run from anywhere; the results go to OUTPUT_DIR (default experiments/mtp_transfer_results).

# Exit immediately if a command exits with a non-zero status
set -e

# Seeds of the start poses: one random T pose per seed, and that pose's MTP controller seed
SEEDS=("0" "1" "2" "3" "4" "5" "6" "7" "8" "9")
ALGORITHMS=("airl" "trirl" "spirl" "baseline")   # rewards used as the MTP cost; baseline: MTP's original cost
CHECKPOINT="latest"                    # "latest" | "best"
TRAINING_SEEDS=()                      # e.g. ("0" "1"): only these training runs; empty: every run found
SUCCESS_THRESHOLD=0.05
# "AND" (pos_err < thr and ort_err < thr) |
# "SUM" (pos_err + ort_err < thr).
SUCCESS_MODE="AND"
PARALLEL_MTP=true # true (the poses of a run in batched GPU calls) | false (one pose after the other)
HERE="$(cd "$(dirname "$0")" && pwd)"                    # experiments/mtp_transfer
RUNS_DIR="$HERE/../runs/RSS_abstract_experiment"          # pusht_<algo>/<algo>_pusht_s<k>/models/
OUTPUT_DIR="$HERE/../mtp_transfer_results"

cd "$HERE"
python run_mtp_transfer.py \
    --seeds "${SEEDS[@]}" \
    --algorithms "${ALGORITHMS[@]}" \
    --checkpoint "$CHECKPOINT" \
    ${TRAINING_SEEDS[@]:+--training-seeds "${TRAINING_SEEDS[@]}"} \
    --success-threshold "$SUCCESS_THRESHOLD" \
    --success-mode "$SUCCESS_MODE" \
    --parallel-mtp "$PARALLEL_MTP" \
    --runs-dir "$(realpath "$RUNS_DIR")" \
    --output-dir "$(realpath -m "$OUTPUT_DIR")"
