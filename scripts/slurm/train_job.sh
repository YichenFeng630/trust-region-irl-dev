#!/bin/bash
#SBATCH -p main
#SBATCH --exclude=cn[01-09],cn[11-12],cn14
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=16G
# Train an algorithm on an environment (default: TRIRL-SPR on PushT with the Warp backend). Submit from the repo root.
# A watchdog stops the run as soon as Warp reports a buffer overflow (dropped contacts or constraints).
#
#   ENV_NAME=balance_fr3_mjx SEED=0 RUN_NAME=balance_s0 PROJECT=balance EXP_NAME=spr \
#   ALGO_ARGS="--algorithm.total_timesteps=500e6 --algorithm.reward_type=byol-embodiment-free" \
#   ENV_ARGS="--environment.horizon=200" sbatch -t 24:00:00 scripts/slurm/train_job.sh
#
# NOTES: the W&B run notes (default placeholder). Variables: ALGO (spirl.flax_full_jit), ENV_NAME (pusht_mjx), IMPL (warp), SEED (0), NR_ENVS (4096), RUN_NAME,
# PROJECT, EXP_NAME, ALGO_ARGS, ENV_ARGS, WANDB (True), WANDB_ENTITY (trirl), SAVE (True); see scripts/slurm/common.sh.
source "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"   # REPO (exported) lets jobs be submitted from anywhere
ALGO=${ALGO:-spirl.flax_full_jit}; ENV_NAME=${ENV_NAME:-pusht_mjx}; IMPL=${IMPL:-warp}; SEED=${SEED:-0}; NR_ENVS=${NR_ENVS:-4096}
RUN_NAME=${RUN_NAME:-${ENV_NAME}_${IMPL}_s${SEED}}; PROJECT=${PROJECT:-$ENV_NAME}; EXP_NAME=${EXP_NAME:-${ALGO%%.*}}
WANDB=${WANDB:-True}; WANDB_ENTITY=${WANDB_ENTITY:-trirl}; SAVE=${SAVE:-True}
LOG=$LOG_DIR/${RUN_NAME}_${SLURM_JOB_ID}.console
echo "$(describe) | algo $ALGO | env $ENV_NAME ($IMPL) | seed $SEED | console $LOG"
GPU_CSV=${LOG%.console}.gpu.csv; gpu_monitor_start "$GPU_CSV"   # nvidia-smi every 5 s, to W&B at the end (common.sh)
cd "$REPO/experiments"
python -u experiment.py --algorithm.name=$ALGO ${ALGO_ARGS} \
  --environment.name=$ENV_NAME --environment.nr_envs=$NR_ENVS --environment.seed=$SEED --environment.impl=$IMPL ${ENV_ARGS} \
  --runner.mode=train --runner.track_tb=True --runner.track_console=True --runner.track_wandb=$WANDB --runner.save_model=$SAVE \
  --runner.wandb_entity=$WANDB_ENTITY --runner.project_name=$PROJECT --runner.exp_name=$EXP_NAME --runner.run_name=$RUN_NAME --runner.notes="${NOTES:-placeholder}" > "$LOG" 2>&1 &
PID=$!
watch_overflow $PID "$LOG" &
wait $PID; RC=$?
# W&B run id from the run URL wandb prints (wandb.ai, or forge.coreweave.com/wandb since the move)
WID=$(grep -ao "https://[^ ]*/runs/[a-z0-9]*" "$LOG" | head -1 | sed 's#.*/runs/##')
grep -q "overflow - please increase" "$LOG" && { gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"; echo "run stopped: buffer overflow"; exit 3; }
# RL-X logs exceptions (e.g. GPU out of memory) instead of raising them, so the process exits 0: fail the job explicitly
grep -q "Uncaught exception" "$LOG" && { gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"; echo "run failed:"; grep -m1 -B2 -A3 "RESOURCE_EXHAUSTED\|Uncaught exception" "$LOG" | head -8; exit 4; }
EVAL_RUN_DIR=$REPO/experiments/runs/$PROJECT/$EXP_NAME/$RUN_NAME
# Final evaluation in the same job, on best and latest (experiments/evaluation/final_eval.py: the run's env, Warp), added to this run's W&B entry
if [[ "$ENV_NAME" =~ ^(pusht_mjx|pizza_dr_mjx|balance_fr3_mjx)$ && $RC -eq 0 ]]; then
  python -u "$REPO/experiments/evaluation/final_eval.py" --run-dir "$EVAL_RUN_DIR" --env-name "$ENV_NAME" --env-args="$ENV_ARGS" --checkpoints best,latest \
    --wandb-run-id "$WID" --wandb-project "$PROJECT" --wandb-entity "$WANDB_ENTITY" > "${LOG%.console}.final_eval" 2>&1; ERC=$?
  grep "\[final_eval\]" "${LOG%.console}.final_eval"
  # a failed evaluation is reported but does not fail the job: the training and its checkpoint are fine, and the PushT retraining / transfer
  # jobs start only after a successful training job (afterok). Rerun the evaluation alone with experiments/evaluation/final_eval.py
  [ $ERC -ne 0 ] && { echo "WARNING final evaluation failed (training OK; rerun final_eval.py):"; tail -15 "${LOG%.console}.final_eval"; }
fi
gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"
echo "exit code $RC"; exit $RC
