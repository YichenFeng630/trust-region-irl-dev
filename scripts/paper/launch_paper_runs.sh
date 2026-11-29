#!/bin/bash
# Launch the 75 paper runs (docs/paper_experiments.md, section 3) with Slurm dependencies:
#   45 IRL training runs   AIRL / TRIRL / SPIRL x PushT / pizza / balance x seeds 0-4, 400M steps (SPIRL: + its own 200M pretraining)
#   15 PushT retraining    KL PPO from scratch on the reward of PushT training seed k (retraining seed k), same env
#   15 PushT transfer      the same with block-table friction 0.05
# Each retraining / transfer job waits for its training job (--dependency=afterok) and loads that run's latest.model (the reward
# at the end of training, 398.5M steps). Every job ends with the final evaluation (best + latest) in its own W&B entry.
# GPU model per task (tasks.sh: PushT incl. retraining / transfer on RTX 3090, pizza and balance on RTX A5000); W&B: team RSS_TRIRL,
# project RSS_abstract_experiment, groups <task>_<algo> and pusht_<retrain|transfer>_<algo>.
# Discriminator settings per task and algorithm come from scripts/paper/disc_settings.json (paper: the same for all, SPIRL's
# long-standing defaults: 10,240 steps per iteration, LR 1e-4; no sweep, user 2026-11-29):
#   {"pusht": {"airl": {"nr_disc_steps": 128, "learning_rate_disc": 1e-4}, "trirl": {...}, "spirl": {...}}, "pizza": {...}, "balance": {...}}
#
#   bash scripts/paper/launch_paper_runs.sh [--dry-run] [--smoke]
#     --dry-run  print every sbatch command, submit nothing
#     --account N  submit only the runs scripts/paper/assignment.json assigns to account N (team split; W&B entity from $WANDB_ENTITY)
#     --only A,B submit only these run names (e.g. to resubmit a failed chain: --only airl_pusht_s0,airl_pusht_s0_retrain,airl_pusht_s0_transfer)
#     --smoke    chain test: PushT seed 0, AIRL, TRIRL and SPIRL, 10M-step training (SPIRL 2M pretraining) + 10M retraining and transfer,
#                code-default discriminator settings, W&B project paper_smoke
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root, wherever it is called from
REPO=$PWD
source scripts/paper/tasks.sh
DRY=0; SMOKE=0; ONLY=""; ACCOUNT=""
while [[ $# -gt 0 ]]; do case $1 in
    --dry-run) DRY=1 ;; --smoke) SMOKE=1 ;;
    --only) ONLY=",$2,"; shift ;;
    --account) ACCOUNT=$2; shift ;;   # submit only the runs scripts/paper/assignment.json gives this account (team split; chains stay in one account)   # comma-separated run names: submit just these (a retraining / transfer whose training is not resubmitted runs without dependency, on the existing checkpoint)
    *) echo "unknown option $1"; exit 1 ;;
esac; shift; done
ASSIGNMENT=${ASSIGNMENT:-scripts/paper/assignment.json}
MINE=""
if [[ -n $ACCOUNT ]]; then
    [[ -f $ASSIGNMENT ]] || { echo "missing $ASSIGNMENT (python scripts/paper/assign.py)"; exit 1; }
    MINE=",$(python3 -c "import json; print(','.join(json.load(open('$ASSIGNMENT'))['accounts']['$ACCOUNT']['runs']))"),"
    echo "account $ACCOUNT: $(echo "$MINE" | tr ',' '\n' | grep -c .) runs from $ASSIGNMENT; W&B entity ${WANDB_ENTITY:-trirl}"
fi
wanted() { [[ (-z $ONLY || $ONLY == *",$1,"*) && (-z $MINE || $MINE == *",$1,"*) ]]; }

SETTINGS=${DISC_SETTINGS:-scripts/paper/disc_settings.json}   # DISC_SETTINGS overrides it (e.g. a test file for --dry-run)
if [[ $SMOKE == 1 ]]; then
    TASKS="pusht"; SEEDS="0"; RUN_ALGOS=$ALGOS; PREFIX=paper_smoke; W_PROJECT=""
    TRAIN_STEPS="--algorithm.total_timesteps=10485760"; RETRAIN_STEPS=10485760
    T_TRAIN=02:00:00; T_RETRAIN=01:30:00
else
    [[ -f $SETTINGS ]] || { echo "missing $SETTINGS (nr_disc_steps / learning_rate_disc per task and algorithm)"; exit 1; }
    TASKS="pusht pizza balance"; SEEDS="0 1 2 3 4"; RUN_ALGOS=$ALGOS; PREFIX=paper
    export WANDB_ENTITY=${WANDB_ENTITY:-RSS_TRIRL}; W_PROJECT=${W_PROJECT:-RSS_abstract_experiment}   # the team's W&B (all four accounts)
    TRAIN_STEPS=""; RETRAIN_STEPS=400e6   # 400M: the code default of every algorithm
    T_TRAIN=1-12:00:00; T_RETRAIN=16:00:00
fi

extra_args() {   # extra_args ALGO -> smoke-mode shortenings that only exist for some algorithms (SPIRL's pretraining)
    [[ $SMOKE == 1 && $1 == spirl* ]] && echo "--algorithm.pretrain_env_steps=2097152" || true
}

disc_args() {   # disc_args TASK ALGO -> the discriminator settings from disc_settings.json (none in smoke mode: code defaults)
    [[ $SMOKE == 1 ]] && return
    python3 -c "import json,sys; d=json.load(open('$SETTINGS'))['$1']['$(algo_short $2)']; print(f\"--algorithm.nr_disc_steps={d['nr_disc_steps']} --algorithm.learning_rate_disc={d['learning_rate_disc']}\")"
}

SUFFIX=""; [[ $SMOKE == 1 ]] && SUFFIX=_smoke
TSV=scripts/paper/jobs_$(date +%Y%m%d_%H%M)$SUFFIX.tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\tkind\tcheckpoint\n" > "$TSV"
submit() {   # submit KIND RUN_NAME TIME DEPENDENCY SCRIPT VAR=VALUE...  (prints the job id)
    local kind=$1 name=$2 time=$3 dep=$4 script=$5; shift 5
    local exports="ALL,REPO=$REPO,WANDB_ENTITY=${WANDB_ENTITY:-trirl}"
    for kv in "$@"; do exports+=",$kv"; done
    local cmd=(sbatch --parsable -t "$time" -J "$name" --gres="gpu:$GPU:1" --output="logs/%x_%j.out" --export="$exports" ${dep:+--dependency=afterok:$dep} "$script")
    if [[ $DRY == 1 ]]; then
        echo "${cmd[*]}" >&2; echo "DRY_${name}"
    else
        local id; id=$("${cmd[@]}")
        printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "${dep:--}" "$kind" "${CKPT:--}" >> "$TSV"
        echo "$id"
    fi
}

declare -A TRAIN_JOB
for t in $TASKS; do   # PushT first, so its retraining can start earliest
    for algo in $RUN_ALGOS; do
        for k in $SEEDS; do
            name=$(algo_short $algo)_${t}_s$k
            wanted "$name" || continue
            GPU=$(task_gpu $t) CKPT="" TRAIN_JOB[$t/$algo/$k]=$(submit train "$name" "$T_TRAIN" "" scripts/slurm/train_job.sh \
                ALGO=$algo ENV_NAME=$(task_env $t) SEED=$k RUN_NAME=$name PROJECT=${W_PROJECT:-${PREFIX}_$t} EXP_NAME=${t}_$(algo_short $algo) \
                "ALGO_ARGS=$(task_args $t $algo) $(disc_args $t $algo) $TRAIN_STEPS $(extra_args $algo)" "ENV_ARGS=$(task_envargs $t)")
            echo "train   $name ${TRAIN_JOB[$t/$algo/$k]}"
        done
    done
done

if [[ " $TASKS " == *" pusht "* ]]; then
    for algo in $RUN_ALGOS; do
        ext=$([[ $algo == spirl* ]] && echo ".model.zip" || echo ".model")   # SPIRL saves *.model.zip, AIRL / TRIRL *.model
        for k in $SEEDS; do
            src=experiments/runs/${W_PROJECT:-${PREFIX}_pusht}/pusht_$(algo_short $algo)/$(algo_short $algo)_pusht_s$k/models/latest$ext
            for kind in retrain transfer; do
                envargs=$([[ $kind == transfer ]] && echo "--environment.friction=0.05" || echo "")
                name=$(algo_short $algo)_pusht_s${k}_$kind
                wanted "$name" || continue
                id=$(GPU=$(task_gpu pusht) CKPT=$src submit $kind "$name" "$T_RETRAIN" "${TRAIN_JOB[pusht/$algo/$k]}" scripts/slurm/retrain_job.sh \
                    SRC_CKPT=$src ALGO=$algo ENV_NAME=pusht_mjx SEED=$k STEPS=$RETRAIN_STEPS RUN_NAME=$name PROJECT=${W_PROJECT:-${PREFIX}_pusht_$kind} \
                    EXP_NAME=pusht_${kind}_$(algo_short $algo) "ENV_ARGS=$envargs")
                echo "$kind $name $id (after ${TRAIN_JOB[pusht/$algo/$k]})"
            done
        done
    done
fi
[[ $DRY == 1 ]] || echo "jobs written to $TSV"
