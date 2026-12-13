#!/bin/bash
#SBATCH -p main
#SBATCH --exclude=cn[01-09],cn[11-12],cn14
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=16G
# PPO from scratch on a frozen learned reward (retraining mode) of an IRL checkpoint: SPIRL (SPR encoder + corrected reward theta) or AIRL (g(s) of the
# discriminator), always with the KL trust-region loss and absorbing-state handling (ppo_retraining: the reward stays fixed; CURRICULUM=1: ppo_retraining_curriculum, SPIRL only).
# The PPO settings are pinned (RETRAIN_PPO_ARGS, = SPIRL's PPO settings) so every reward is retrained the same way, whatever the source algorithm's config. The environment settings do not come from the checkpoint, so ENV_ARGS can change the dynamics (reward transfer).
# Keeps best.model (highest deterministic eval return, true task reward) and latest.model. Submit from the repo root.
#
#   SRC_CKPT=experiments/runs/<project>/<exp>/<run>/models/latest.model.zip ENV_NAME=balance_fr3_mjx SEED=0 RUN_NAME=ppo_rw_s0 \
#   ENV_ARGS="--environment.ball_mass_scale=4" sbatch -t 08:00:00 scripts/slurm/retrain_job.sh
#
# Variables: SRC_CKPT (required), ALGO (spirl.flax_full_jit | airl_ppo.flax_full_jit: the algorithm that produced SRC_CKPT), ENV_NAME (balance_fr3_mjx), IMPL (warp), SEED (0), NR_ENVS (4096), STEPS (400e6: paper protocol), RUN_NAME,
# PROJECT (reward_transfer), ETA (5: starting weight of the KL trust-region penalty in retraining, decaying linearly to 0; SPIRL training starts at 30), ALGO_ARGS,
# ENV_ARGS, WANDB_ENTITY (trirl), SRC_FETCH ("<algo> <seed>", e.g. "spirl 1": if SRC_CKPT is missing, download that PushT training run's
# latest checkpoint from W&B WANDB_ENTITY/SRC_PROJECT (default RSS_abstract_experiment) into experiments/runs/SRC_PROJECT/pusht_<algo>/
# <algo>_pusht_s<seed>/models/, for accounts that cannot read the training account's files), CURRICULUM (0; 1: theta curriculum, SPIRL only:
# the reward theta follows the training's thetas, each for as many PPO gradient steps as the training used it, then the last one to the
# end; ppo_retraining_curriculum), THETAS (CURRICULUM=1: the thetas file, default theta_matrix.npy next to SRC_CKPT). The run is saved as
# <RUN_NAME>_ppo_retraining.
source "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"   # REPO (exported) lets jobs be submitted from anywhere
: "${SRC_CKPT:?set SRC_CKPT to an IRL model archive}"
ENV_NAME=${ENV_NAME:-balance_fr3_mjx}; IMPL=${IMPL:-warp}; SEED=${SEED:-0}; NR_ENVS=${NR_ENVS:-4096}; STEPS=${STEPS:-400e6}; ETA=${ETA:-5}; ALGO=${ALGO:-spirl.flax_full_jit}; EXP_NAME=${EXP_NAME:-ppo_retrain}   # EXP_NAME: the W&B group and run folder
RETRAIN_PPO_ARGS="--algorithm.learning_rate=4e-4 --algorithm.anneal_learning_rate=True --algorithm.nr_steps=128 --algorithm.nr_epochs=10 --algorithm.minibatch_size=512 --algorithm.gamma=0.99 --algorithm.gae_lambda=0.95 --algorithm.clip_range=0.2 --algorithm.entropy_coef=0.001 --algorithm.critic_coef=1.0 --algorithm.max_grad_norm=5.0 --algorithm.std_dev=0.4 --algorithm.env_reward_frac=0.0 --algorithm.handle_absorbing_states=True --algorithm.const_eta=False --algorithm.evaluation_and_save_frequency=5242880"
RUN_NAME=${RUN_NAME:-ppo_on_reward_s${SEED}}; PROJECT=${PROJECT:-reward_transfer}; WANDB_ENTITY=${WANDB_ENTITY:-trirl}
LOG=$LOG_DIR/${RUN_NAME}_${SLURM_JOB_ID}.console
# SRC_FETCH: download the checkpoint from W&B if it is not on disk (experiments/mtp_transfer/fetch_checkpoints.py; only when missing)
if [[ -n $SRC_FETCH && ! -f "$REPO/$SRC_CKPT" && ! -f "$SRC_CKPT" ]]; then
  read -r F_ALGO F_SEED <<< "$SRC_FETCH"; SRC_PROJECT=${SRC_PROJECT:-RSS_abstract_experiment}
  python -u -c "import sys; sys.path.insert(0, '$REPO/experiments/mtp_transfer'); from fetch_checkpoints import fetch_checkpoints; fetch_checkpoints('$REPO/experiments/runs/$SRC_PROJECT', '$F_ALGO', ['$F_SEED'], 'latest', '$WANDB_ENTITY', '$SRC_PROJECT')" \
    || { echo "could not download the checkpoint of ${F_ALGO}_pusht_s${F_SEED} from W&B $WANDB_ENTITY/$SRC_PROJECT"; exit 6; }
fi
# loading unpacks the archive next to itself, so work on a private copy (parallel jobs on one checkpoint would collide)
# SRC_CKPT: a SPIRL / retraining *.model.zip or an AIRL / TRIRL *.model (both zip archives), relative to the repo or absolute
SRC=$([[ -f "$REPO/$SRC_CKPT" ]] && echo "$REPO/$SRC_CKPT" || echo "$SRC_CKPT")
[[ -f "$SRC" ]] || { echo "reward checkpoint not found: $SRC_CKPT (did its training run finish?)"; exit 6; }
CK=$LOG_DIR/ckpt_${RUN_NAME}_${SLURM_JOB_ID}; mkdir -p "$CK"; cp "$SRC" "$CK/reward.model.zip"
CURRICULUM_ARGS=""
if [[ ${CURRICULUM:-0} == 1 ]]; then   # the thetas go next to the private copy, where ppo_retraining_curriculum looks for them
  [[ $ALGO == spirl* ]] || { echo "CURRICULUM=1 needs a SPIRL checkpoint (ALGO $ALGO has no thetas)"; rm -rf "$CK"; exit 6; }
  TH=${THETAS:-$(dirname "$SRC")/theta_matrix.npy}; [[ $TH == /* || ! -f "$REPO/$TH" ]] || TH=$REPO/$TH
  [[ -f "$TH" ]] || { echo "theta curriculum: thetas file not found: $TH"; rm -rf "$CK"; exit 6; }
  cp "$TH" "$CK/theta_matrix.npy"; CURRICULUM_ARGS="--algorithm.retraining_curriculum=True"
fi
echo "$(describe) | $ALGO reward from $SRC_CKPT${CURRICULUM_ARGS:+ (theta curriculum: $TH)} | env $ENV_NAME ($IMPL) [$ENV_ARGS] | seed $SEED | steps $STEPS | console $LOG"
GPU_CSV=${LOG%.console}.gpu.csv; gpu_monitor_start "$GPU_CSV"   # nvidia-smi every 5 s, to W&B at the end (common.sh)
cd "$REPO/experiments"
python -u experiment.py --algorithm.name=$ALGO --algorithm.retraining=True --algorithm.init_eta=$ETA --algorithm.total_timesteps=$STEPS $RETRAIN_PPO_ARGS ${ALGO_ARGS} $CURRICULUM_ARGS \
  --environment.name=$ENV_NAME --environment.nr_envs=$NR_ENVS --environment.seed=$SEED --environment.impl=$IMPL ${ENV_ARGS} \
  --runner.mode=test --runner.load_model="$CK/reward.model.zip" --runner.track_tb=False --runner.track_console=False --runner.track_wandb=False \
  --runner.save_model=False --runner.wandb_entity=$WANDB_ENTITY --runner.project_name=$PROJECT --runner.exp_name=$EXP_NAME --runner.run_name=$RUN_NAME > "$LOG" 2>&1 &
PID=$!
watch_overflow $PID "$LOG" &
wait $PID; RC=$?; rm -rf "$CK"
WID=$(grep -ao "wandb.ai/[^ ]*/runs/[a-z0-9]*" "$LOG" | head -1 | sed 's#.*/runs/##')
grep -q "overflow - please increase" "$LOG" && { gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"; echo "run stopped: buffer overflow"; exit 3; }
grep -q "Uncaught exception" "$LOG" && { gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"; echo "run failed (RL-X test mode logs exceptions instead of raising):"; grep -A20 "Uncaught exception" "$LOG" | tail -20; exit 4; }
EVAL_RUN_DIR=$REPO/experiments/runs/$PROJECT/$EXP_NAME/${RUN_NAME}_ppo_retraining
# Final evaluation in the same job, on best and latest (experiments/evaluation/final_eval.py: the run's env, Warp), added to this run's W&B entry
if [[ "$ENV_NAME" =~ ^(pusht_mjx|pizza_dr_mjx|balance_fr3_mjx|pusht_viperx)$ && $RC -eq 0 ]]; then
  python -u "$REPO/experiments/evaluation/final_eval.py" --run-dir "$EVAL_RUN_DIR" --env-name "$ENV_NAME" --env-args="$ENV_ARGS" --checkpoints best,latest \
    --wandb-run-id "$WID" --wandb-project "$PROJECT" --wandb-entity "$WANDB_ENTITY" > "${LOG%.console}.final_eval" 2>&1; ERC=$?
  grep "\[final_eval\]" "${LOG%.console}.final_eval"; [ $ERC -ne 0 ] && { gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"; echo "final evaluation failed:"; tail -15 "${LOG%.console}.final_eval"; exit 5; }
fi
gpu_log_wandb "$GPU_CSV" "$WID" "$PROJECT" "$WANDB_ENTITY"
echo "exit code $RC"; exit $RC
