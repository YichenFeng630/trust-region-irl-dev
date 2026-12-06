#!/bin/bash
# R2 (roadmap 2026-12-05, reward line): does retraining success follow the reward, and how far does the success-termination payout
# alone get? 14 retrainings on PushT (FR3), each exactly as the paper's retraining (retrain_job.sh: KL PPO from scratch, 400M steps,
# absorbing states, final eval on best + latest), with new PPO seeds 100 and 101:
#    10  the 5 paper SPIRL rewards (RSS_abstract_experiment pusht_spirl s0-s4, latest.model.zip) x 2 seeds
#     2  zero reward: retrain_learned_reward_scale=0 (PPO only sees the absorbing-state entropy term paid at success termination)
#     2  hand-designed reward: env_reward_frac=1 (the env reward, -(MTP expert cost); the same switch R5 uses)
# The controls load spirl_pusht_s0's checkpoint only to build the networks; its reward is switched off.
# First two short smoke tests (zero and hand-designed, 20 iterations each); the 14 runs wait for both (afterok). The student QOS runs
# at most 3 GPU jobs at a time. W&B: Yichen-personal/reward-test-version, groups R2_smoke and R2_retrain_controls. Job ids: logs/jobs_r2_<date>.tsv.
#
#   bash scripts/reward_line/launch_r2.sh --dry-run     # print the sbatch commands
#   bash scripts/reward_line/launch_r2.sh               # submit
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
REPO=$PWD
source scripts/paper/tasks.sh
export WANDB_ENTITY=Yichen-personal; PROJECT=reward-test-version
ALGO=spirl.flax_full_jit; GPU=$(task_gpu pusht); ENV=$(task_env pusht)
SEEDS="100 101"
STEPS=400e6; T_RETRAIN=16:00:00            # as the paper's retraining (launch_paper_runs.sh; it took 1.4 h)
TEST_STEPS=$((20 * 4096 * 128)); T_TEST=01:00:00
SRC=experiments/runs/RSS_abstract_experiment/pusht_spirl
CTRL_CKPT=$SRC/spirl_pusht_s0/models/latest.model.zip
ZERO_ARGS="--algorithm.retrain_learned_reward_scale=0.0"
HAND_ARGS="--algorithm.env_reward_frac=1.0"
DRY=0; [[ $1 == --dry-run ]] && DRY=1
for k in 0 1 2 3 4; do [[ -f $SRC/spirl_pusht_s$k/models/latest.model.zip ]] || { echo "missing $SRC/spirl_pusht_s$k/models/latest.model.zip"; exit 1; }; done
mkdir -p logs
TSV=logs/jobs_r2_$(date +%Y%m%d_%H%M).tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\treward\tseed\n" > "$TSV"

submit() {   # submit NAME TIME DEPENDENCY EXP STEPS SEED CKPT REWARD ALGO_ARGS NOTES  (prints the job id; NOTES must not hold commas)
    local name=$1 time=$2 dep=$3 exp=$4 steps=$5 seed=$6 ckpt=$7 reward=$8 args=$9 notes=${10}
    export NOTES="$notes"
    local cmd=(sbatch --parsable -t "$time" -J "$name" --gres="gpu:$GPU:1" --output="logs/%x_%j.out"
               --export="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY,SRC_CKPT=$ckpt,ALGO=$ALGO,ENV_NAME=$ENV,SEED=$seed,STEPS=$steps,RUN_NAME=$name,PROJECT=$PROJECT,EXP_NAME=$exp,ALGO_ARGS=$args,ENV_ARGS="
               ${dep:+--dependency=afterok:$dep} scripts/slurm/retrain_job.sh)
    if [[ $DRY == 1 ]]; then echo "${cmd[*]}   # NOTES: $notes" >&2; echo "DRY_$name"; return; fi
    local id; id=$("${cmd[@]}")
    printf "%s\t%s\t%s\t%s\t%s\n" "${name}_ppo_retraining" "$id" "${dep:--}" "$reward" "$seed" >> "$TSV"
    echo "$id"
}

T1=$(submit r2smoke_zero_reward_ppo_seed100 $T_TEST "" R2_smoke $TEST_STEPS 100 $CTRL_CKPT zero "$ZERO_ARGS" \
     "R2 smoke test of the zero-reward control (retrain_learned_reward_scale=0): 20 iterations; reward/learnt_mean must be 0")
T2=$(submit r2smoke_mtp_cost_reward_ppo_seed100 $T_TEST "" R2_smoke $TEST_STEPS 100 $CTRL_CKPT mtp_cost "$HAND_ARGS" \
     "R2 smoke test of the hand-designed reward control (env_reward_frac=1: the env reward -(MTP cost)): 20 iterations")
echo "smoke tests: $T1 $T2"
for seed in $SEEDS; do
    for k in 0 1 2 3 4; do
        id=$(submit r2_spirl_s${k}_reward_ppo_seed$seed $T_RETRAIN "$T1:$T2" R2_retrain_controls $STEPS $seed $SRC/spirl_pusht_s$k/models/latest.model.zip spirl_s$k "" \
             "R2: paper SPIRL reward s$k (RSS_abstract_experiment spirl_pusht_s$k latest.model) retrained as the paper's retraining with the new PPO seed $seed; the paper's retraining used seed $k")
        echo "spirl_s$k seed $seed: $id"
    done
    id=$(submit r2_zero_reward_ppo_seed$seed $T_RETRAIN "$T1:$T2" R2_retrain_controls $STEPS $seed $CTRL_CKPT zero "$ZERO_ARGS" \
         "R2 control: zero learned reward (retrain_learned_reward_scale=0); PPO only gets the absorbing-state entropy payout at success termination; seed $seed")
    echo "zero seed $seed: $id"
    id=$(submit r2_mtp_cost_reward_ppo_seed$seed $T_RETRAIN "$T1:$T2" R2_retrain_controls $STEPS $seed $CTRL_CKPT mtp_cost "$HAND_ARGS" \
         "R2 control: hand-designed reward (env_reward_frac=1: env reward -(MTP expert cost)) with the same PPO and absorbing states; seed $seed")
    echo "mtp_cost seed $seed: $id"
done
[[ $DRY == 1 ]] || echo "jobs written to $TSV"
