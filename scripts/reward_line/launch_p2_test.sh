#!/bin/bash
# P2 (roadmap 2026-12-05, reward line): acceptance test of the SPIRL reward history. One short SPIRL run on PushT with the paper settings
# (tasks.sh, disc_settings.json) but 2 SPR pretraining iterations and 4 TRIRL iterations in 2 eval/save blocks, with
# --algorithm.save_reward_history=True. Afterwards: python scripts/reward_line/reward_history.py check <run dir> (recomputes the rewards
# PPO trained on from the saved history and compares them, the theta matrix and latest.model.zip).
# W&B: Yichen-personal/reward-test-version, group P2_reward_history_test.
#
#   bash scripts/reward_line/launch_p2_test.sh [--dry-run]
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
REPO=$PWD
source scripts/paper/tasks.sh
export WANDB_ENTITY=Yichen-personal; PROJECT=reward-test-version
ALGO=spirl.flax_full_jit
ITER=$((4096 * 128))                  # env steps of one TRIRL iteration (4096 envs x 128 steps)
DRY=0; [[ $1 == --dry-run ]] && DRY=1
mkdir -p logs
DISC_ARGS=$(python3 -c "import json; d=json.load(open('scripts/paper/disc_settings.json'))['pusht']['spirl']; print(f\"--algorithm.nr_disc_steps={d['nr_disc_steps']} --algorithm.learning_rate_disc={d['learning_rate_disc']}\")")
NAME=p2_spirl_pusht_history_reload_test_s0
export NOTES="P2 acceptance test: 2 SPR pretraining iterations then 4 TRIRL iterations in 2 save blocks with save_reward_history=True; the rewards are recomputed from the saved history afterwards (scripts/reward_line/reward_history.py check)"
cmd=(sbatch --parsable -t 01:00:00 -J "$NAME" --gres="gpu:$(task_gpu pusht):1" --output="logs/%x_%j.out"
     --export="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY,ALGO=$ALGO,ENV_NAME=$(task_env pusht),SEED=0,RUN_NAME=$NAME,PROJECT=$PROJECT,EXP_NAME=P2_reward_history_test,ALGO_ARGS=$(task_args pusht $ALGO) $DISC_ARGS --algorithm.pretrain_env_steps=$((2 * ITER)) --algorithm.total_timesteps=$((4 * ITER)) --algorithm.evaluation_and_save_frequency=$((2 * ITER)) --algorithm.save_reward_history=True --algorithm.reward_history_probe_size=1024,ENV_ARGS="
     scripts/slurm/train_job.sh)
if [[ $DRY == 1 ]]; then echo "${cmd[*]}"; else id=$("${cmd[@]}"); echo "P2 test $NAME: job $id (run dir experiments/runs/$PROJECT/P2_reward_history_test/$NAME)"; fi
