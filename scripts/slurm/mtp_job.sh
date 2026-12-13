#!/bin/bash
#SBATCH -p main
#SBATCH --exclude=cn[01-09],cn[11-12],cn14
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=16G
# MTP on PushT with the learned rewards of one algorithm's PushT training runs as its cost (experiments/mtp_transfer): every
# training seed's reward drives MTP from the same random T start poses, one pose per entry of POSE_SEEDS, all poses of a reward
# in one batched GPU planner call. The checkpoints missing on disk are downloaded from W&B (the PushT training runs ran in
# another account). One W&B run per reward: group pusht_mtp_<ALGO>, name <ALGO>_pusht_s<k>_mtp, with the summary, the episode
# table, one video per pose and the GPU metrics of the job. ALGO=baseline: MTP with its original hand-designed cost instead (no
# checkpoint; one W&B run, group pusht_mtp_baseline, name baseline_pusht_mtp). ROBOT=viperx: the same with the ViperX 300s (pusht_viperx
# scene, controller and start-pose sampler; group pusht_viperx_mtp_<ALGO>, name <ALGO>_pusht_s<k>_mtp_viperx, baseline baseline_pusht_mtp_viperx).
# RUN_SUFFIX (e.g. _k3): variant training runs pusht_<ALGO>_k3/<ALGO>_pusht_s<k>_k3, W&B group pusht_mtp_<ALGO>_k3, name <ALGO>_pusht_s<k>_k3_mtp.
# EXPERIMENT (e.g. single_position): the training runs are in RUNS_DIR/EXPERIMENT/ instead of RUNS_DIR/pusht_<ALGO><RUN_SUFFIX>/;
# WANDB_GROUP: the W&B group of the MTP runs instead of pusht_mtp_<ALGO><RUN_SUFFIX>.
# Submit from the repo root (launch_paper_mtp.sh / launch_viperx_mtp.sh / launch_spirl_k3_mtp.sh do).
#
#   ALGO=spirl POSE_SEEDS="0 1 2 3 4 5 6 7 8 9" TRAINING_SEEDS="0 1 2 3 4" PROJECT=RSS_abstract_experiment \
#   sbatch -t 04:00:00 --gres=gpu:rtx3090:1 scripts/slurm/mtp_job.sh
#
# Variables: ALGO (required: airl | trirl | spirl | baseline), POSE_SEEDS (space-separated, default 0-9), TRAINING_SEEDS (space-separated,
# default 0-4), CHECKPOINT (latest), SUCCESS_THRESHOLD (0.05), SUCCESS_MODE (AND), PROJECT (RSS_abstract_experiment),
# WANDB_ENTITY (RSS_TRIRL), SOURCE_PROJECT (W&B project of the training runs, default PROJECT), RUNS_DIR (where the checkpoints are
# kept / downloaded to, default experiments/runs/SOURCE_PROJECT), ROBOT (fr3 | viperx, default fr3), RUN_SUFFIX (default none),
# OUTPUT_DIR (experiments/mtp_transfer_results/pusht_mtp_<ALGO>, ROBOT=viperx: pusht_viperx_mtp_<ALGO>); see scripts/slurm/common.sh.
source "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"   # REPO (exported) lets jobs be submitted from anywhere
: "${ALGO:?set ALGO to airl, trirl, spirl or baseline}"
POSE_SEEDS=${POSE_SEEDS:-"0 1 2 3 4 5 6 7 8 9"}; TRAINING_SEEDS=${TRAINING_SEEDS:-"0 1 2 3 4"}; CHECKPOINT=${CHECKPOINT:-latest}
SUCCESS_THRESHOLD=${SUCCESS_THRESHOLD:-0.05}; SUCCESS_MODE=${SUCCESS_MODE:-AND}
PROJECT=${PROJECT:-RSS_abstract_experiment}; WANDB_ENTITY=${WANDB_ENTITY:-RSS_TRIRL}
SOURCE_PROJECT=${SOURCE_PROJECT:-$PROJECT}; RUNS_DIR=${RUNS_DIR:-$REPO/experiments/runs/$SOURCE_PROJECT}
ROBOT=${ROBOT:-fr3}; case $ROBOT in fr3) TASK=pusht ;; viperx) TASK=pusht_viperx ;; *) echo "unknown ROBOT $ROBOT (fr3 | viperx)"; exit 1 ;; esac
RUN_SUFFIX=${RUN_SUFFIX:-}; EXPERIMENT=${EXPERIMENT:-}; WANDB_GROUP=${WANDB_GROUP:-}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO/experiments/mtp_transfer_results/${TASK}_mtp_$ALGO$RUN_SUFFIX}
export MUJOCO_GL=egl   # headless rendering of the videos
LOG=$LOG_DIR/${SLURM_JOB_NAME:-${TASK}_mtp_$ALGO}_${SLURM_JOB_ID}.console
echo "$(describe) | robot $ROBOT | MTP with the $ALGO rewards of training seeds [$TRAINING_SEEDS] ($CHECKPOINT) | pose seeds [$POSE_SEEDS] | console $LOG"
GPU_CSV=${LOG%.console}.gpu.csv; gpu_monitor_start "$GPU_CSV"   # nvidia-smi every 5 s, to every W&B run of the job at the end (common.sh)
rm -f "$OUTPUT_DIR/wandb_runs.txt"
cd "$REPO/experiments/mtp_transfer"
python -u run_mtp_transfer.py --algorithms "$ALGO" --seeds $POSE_SEEDS --training-seeds $TRAINING_SEEDS --checkpoint "$CHECKPOINT" \
  --success-threshold "$SUCCESS_THRESHOLD" --success-mode "$SUCCESS_MODE" --parallel-mtp true --videos true --robot "$ROBOT" --run-suffix "$RUN_SUFFIX" --experiment "$EXPERIMENT" --wandb-group "$WANDB_GROUP" \
  --fetch-from-wandb true --wandb-project "$PROJECT" --wandb-entity "$WANDB_ENTITY" --source-wandb-project "$SOURCE_PROJECT" --runs-dir "$RUNS_DIR" \
  --output-dir "$OUTPUT_DIR" > "$LOG" 2>&1
RC=$?
grep "\[mtp\]\|MTP success" "$LOG"
[ $RC -ne 0 ] && { echo "run failed:"; tail -20 "$LOG"; }
# The GPU metrics cover the whole job (all rewards of ALGO); they go to every W&B run the job wrote (never fails the job)
gpu_monitor_stop
while read -r name id; do
  python -u "$REPO/experiments/evaluation/log_gpu.py" --csv "$GPU_CSV" --wandb-run-id "$id" --wandb-project "$PROJECT" \
    --wandb-entity "$WANDB_ENTITY" || echo "WARNING GPU metrics not logged to $name (job result unaffected; CSV in $GPU_CSV)"
done < <(cat "$OUTPUT_DIR/wandb_runs.txt" 2>/dev/null)
echo "exit code $RC"; exit $RC
