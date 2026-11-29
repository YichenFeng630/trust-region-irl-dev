#!/bin/bash
# One Diffusion Policy paper run on the local machine (no Slurm): offline training on the task's paper demos, then the
# paper's final evaluation (experiments/evaluation/final_eval.py, best and latest), as scripts/slurm/train_job.sh does for
# AIRL / TRIRL / SPIRL. Demo file and env options come from scripts/paper/tasks.sh, so DP trains and is evaluated on exactly
# the data and envs of the other methods. Run with the Python environment already active, from anywhere:
#
#   bash scripts/dp/run_dp.sh TASK SEED          # TASK = pusht | pizza | balance
#
# Variables (defaults): STEPS (1000000 gradient steps), EVAL_EVERY (100000; best.model needs it), NR_ENVS (512 envs in
# the training-time evaluation), IMPL (warp), TA (per task: pusht 8, pizza 1, balance 8), WANDB (True), WANDB_ENTITY
# (RSS_TRIRL), PROJECT (RSS_abstract_experiment), FINAL_EVAL (1), RLX (RL-X checkout, default next to the repo),
# LOG_DIR (REPO/logs). The run is experiments/runs/$PROJECT/<task>_dp/dp_<task>_s<seed>.
set -o pipefail
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
TASK=${1:?usage: run_dp.sh TASK SEED}; SEED=${2:?usage: run_dp.sh TASK SEED}
source "$REPO/scripts/paper/tasks.sh"
ENV_NAME=$(task_env $TASK); [[ -n $ENV_NAME ]] || { echo "unknown task $TASK"; exit 1; }
DATA=$(task_args $TASK x | grep -o -- "--algorithm.data_path=[^ ]*")   # the paper demos of this task (tasks.sh, shared with the other methods)
ENV_ARGS=$(task_envargs $TASK)
case $TASK in pizza) TA_DEFAULT=1 ;; *) TA_DEFAULT=8 ;; esac   # n_action_steps chosen per task on the earlier data (baselines-dp-airl)
TA=${TA:-$TA_DEFAULT}; STEPS=${STEPS:-1000000}; EVAL_EVERY=${EVAL_EVERY:-100000}; NR_ENVS=${NR_ENVS:-512}; IMPL=${IMPL:-warp}
WANDB=${WANDB:-True}; WANDB_ENTITY=${WANDB_ENTITY:-RSS_TRIRL}; PROJECT=${PROJECT:-RSS_abstract_experiment}; FINAL_EVAL=${FINAL_EVAL:-1}
RUN_NAME=dp_${TASK}_s${SEED}; EXP_NAME=${TASK}_dp
RLX=${RLX:-$(dirname "$REPO")/RL-X}; LOG_DIR=${LOG_DIR:-$REPO/logs}; mkdir -p "$LOG_DIR"
export PYTHONPATH="$REPO:$RLX${PYTHONPATH:+:$PYTHONPATH}" XLA_PYTHON_CLIENT_PREALLOCATE=false
LOG=$LOG_DIR/${RUN_NAME}_$(date +%Y%m%d_%H%M%S).console

echo "$(git -C "$REPO" log --oneline -1 2>/dev/null || tail -1 "$REPO/GIT_COMMIT" 2>/dev/null) | $RUN_NAME | Ta $TA | $STEPS steps, eval every $EVAL_EVERY | $ENV_NAME ($IMPL) | gpu ${CUDA_VISIBLE_DEVICES:-all} $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) | console $LOG"
cd "$REPO/experiments"
python -u experiment.py --algorithm.name=diffusion_policy.flax_full_jit $DATA --algorithm.n_action_steps=$TA \
  --algorithm.total_gradient_steps=$STEPS --algorithm.evaluation_frequency=$EVAL_EVERY \
  --environment.name=$ENV_NAME --environment.nr_envs=$NR_ENVS --environment.seed=$SEED --environment.impl=$IMPL ${ENV_ARGS} \
  --runner.mode=train --runner.track_tb=True --runner.track_console=True --runner.track_wandb=$WANDB --runner.save_model=True \
  --runner.wandb_entity=$WANDB_ENTITY --runner.project_name=$PROJECT --runner.exp_name=$EXP_NAME --runner.run_name=$RUN_NAME > "$LOG" 2>&1 &
PID=$!
# the two failure checks of scripts/slurm/train_job.sh: Warp drops contacts silently except for an "overflow" warning, and
# RL-X logs exceptions instead of raising them (exit code 0)
( while kill -0 $PID 2>/dev/null; do
    if grep -q "overflow - please increase" "$LOG" 2>/dev/null; then echo "OVERFLOW DETECTED, stopping run"; kill $PID; break; fi; sleep 30
  done ) &
wait $PID; RC=$?
grep -q "overflow - please increase" "$LOG" && { echo "run stopped: buffer overflow"; exit 3; }
grep -q "Uncaught exception" "$LOG" && { echo "run failed:"; grep -m1 -B2 -A3 "RESOURCE_EXHAUSTED\|Uncaught exception" "$LOG" | head -8; exit 4; }
[[ $RC -eq 0 ]] || { echo "training exited with $RC"; tail -20 "$LOG"; exit $RC; }

RUN_DIR=$REPO/experiments/runs/$PROJECT/$EXP_NAME/$RUN_NAME
if [[ $FINAL_EVAL == 1 ]]; then
  WID=$(grep -ao "wandb.ai/[^ ]*/runs/[a-z0-9]*" "$LOG" | head -1 | sed 's#.*/runs/##')
  python -u "$REPO/experiments/evaluation/final_eval.py" --run-dir "$RUN_DIR" --env-name "$ENV_NAME" --env-args="$ENV_ARGS" --checkpoints best,latest \
    ${WID:+--wandb-run-id "$WID" --wandb-project "$PROJECT" --wandb-entity "$WANDB_ENTITY"} > "${LOG%.console}.final_eval" 2>&1; ERC=$?
  grep "\[final_eval\]" "${LOG%.console}.final_eval"
  # as in train_job.sh: a failed evaluation does not fail the run; rerun final_eval.py alone on $RUN_DIR
  [[ $ERC -ne 0 ]] && { echo "WARNING final evaluation failed (training OK; rerun final_eval.py):"; tail -15 "${LOG%.console}.final_eval"; }
fi
echo "$RUN_NAME done: $RUN_DIR"; exit 0
