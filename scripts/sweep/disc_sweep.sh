#!/bin/bash
# Discriminator sweep (2026-11-29): discriminator gradient steps per iteration x discriminator learning rate for AIRL, TRIRL (PPO) and SPIRL,
# on PushT, pizza and ball balancing; everything else at the shared defaults (SPIRL's PPO settings), Warp backend, 100M steps per run.
# Equal tuning budget per method (scripts/sweep/grid.json): 4 step counts x 3 learning rates = 12 settings per method and task, seed 0
# (stage 1, 108 runs); then the top 2 settings per method and task again with seeds 1 and 2 (stage 2, confirmation, 36 runs); the
# winner is the best mean eval/task_score (from 75M steps on) over seeds 0-2 (scripts/sweep/score_sweep.py). SPIRL's 200M encoder
# pretraining runs once per task (seed 0) and all SPIRL sweep runs of that task load it (pretrain_load_path). Run from anywhere:
#   bash scripts/sweep/disc_sweep.sh smoke                      # one short run per algorithm and task, incl. pretrain save / load
#   bash scripts/sweep/disc_sweep.sh account NAME [--dry-run]   # stage 1: the pretraining + runs sweep_assignment.json gives account NAME
#   bash scripts/sweep/disc_sweep.sh confirm NAME [--dry-run]   # stage 2: the confirmation runs (scripts/sweep/confirm.json, written by
#                                                               #   score_sweep.py after stage 1) sweep_assignment.json gives account NAME
# Used by scripts/sweep/sweep_<name>.sh. TASKS="pizza balance" restricts to tasks; ONLY=a,b resubmits just these runs of the account.
# W&B: team RSS_TRIRL (WANDB_ENTITY), project disc_sweep; score_sweep.py scores the runs of all accounts from there.
# Test hooks (smoke test of the whole two-stage flow): SWEEP_GRID=<file> replaces grid.json (also read by assign_sweep.py and
# score_sweep.py); SWEEP_SMOKE=1 runs 10M steps (SPIRL pretraining 2M), W&B project disc_sweep_smoke, and keeps the assignment,
# confirm.json and encoders in sweeps/smoke/ (SWEEP_STATE), away from the real sweep's files.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # run from the repo root wherever it is called from (sbatch needs it as the submit dir)
STAGE=${1:?usage: bash scripts/sweep/disc_sweep.sh smoke | account NAME [--dry-run] | confirm NAME [--dry-run]}
export WANDB_ENTITY=${WANDB_ENTITY:-RSS_TRIRL}
export SWEEP_GRID=${SWEEP_GRID:-scripts/sweep/grid.json}
if [[ ${SWEEP_SMOKE:-0} == 1 ]]; then   # test hook: the full flow with short runs, separate state and W&B project
    OUT=sweeps/smoke; PROJECT=disc_sweep_smoke; STATE=${SWEEP_STATE:-sweeps/smoke}
    COMMON="--algorithm.total_timesteps=10485760 --algorithm.save_every_env_steps=0"; PRE_ARGS="--algorithm.pretrain_env_steps=2097152"; T_RUN=01:00:00
else
    OUT=sweeps/disc_2026-11-29; PROJECT=disc_sweep; STATE=${SWEEP_STATE:-scripts/sweep}
    COMMON="--algorithm.total_timesteps=100e6 --algorithm.save_every_env_steps=0"; PRE_ARGS=""; T_RUN=08:00:00   # sweep runs keep latest and best only
fi
mkdir -p "$OUT" logs
TASKS=${TASKS:-pusht pizza balance}

source scripts/paper/tasks.sh   # task_env / task_args / task_envargs / task_gpu, shared with the paper launcher

MINE=""; DRY=0   # account mode: the run names to submit (others skipped); DRY prints instead of submitting
submit() {   # submit NAME ALGO TASK TIME SEED ALGO_ARGS [DEPENDENCY]  (prints the job id; nothing for a skipped run)
    [[ -z $MINE || $MINE == *",$1,"* ]] || return 0
    if [[ $DRY == 1 ]]; then echo "DRY_$1"; echo "  sbatch $1 seed $5 on $(task_gpu $3) ${7:+after $7 }: $(task_args $3 $2) $6" >&2; return 0; fi
    local dep=${7:+--dependency=afterok:$7}
    ALGO=$2 ENV_NAME=$(task_env $3) SEED=$5 RUN_NAME=$1 PROJECT=$PROJECT EXP_NAME=$3 ALGO_ARGS="$(task_args $3 $2) $6" ENV_ARGS="$(task_envargs $3)" \
        sbatch --parsable -t $4 -J $1 $dep --gres=gpu:$(task_gpu $3):1 ${HOLD:+-H} --nice=${NICE:-0} --output=logs/%x_%j.out scripts/slurm/train_job.sh   # the task's GPU model; HOLD=1 submits held, NICE lowers priority
}
say() { [[ -z $2 ]] || echo "$1 $2"; }   # print only submitted (or dry) runs
module() { case $1 in airl) echo airl_ppo.flax_full_jit ;; trirl) echo trirl_ppo.flax_full_jit ;; spirl) echo spirl.flax_full_jit ;; esac; }
encoder() { echo "$PWD/$OUT/${1}_encoder_200M_s0.msgpack"; }

run() {   # run TASK ALGO K LR SEED [PRETRAIN_JOB] -> submits sw_<task>_<algo>_k<K>_lr<LR>[_s<SEED>] (seed 0: no suffix)
    local t=$1 a=$2 k=$3 lr=$4 s=$5 dep=$6 name=sw_$1_$2_k$3_lr$4
    [[ $s == 0 ]] || name+=_s$s
    local extra=""; [[ $a == spirl ]] && extra="--algorithm.pretrain_load_path=$(encoder $t)"
    say "$t $a k$k lr$lr seed $s" "$(submit $name $(module $a) $t $T_RUN $s "$COMMON --algorithm.nr_disc_steps=$k --algorithm.learning_rate_disc=$lr $extra" $([[ $a == spirl ]] && echo "$dep"))"
}

mine() {   # mine NAME KEY -> ",run,run,..," from scripts/sweep/sweep_assignment.json (KEY runs | confirm_runs); ONLY overrides
    if [[ -n ${ONLY:-} ]]; then echo ",$ONLY,"; return; fi
    echo ",$(python3 -c "import json; print(','.join(json.load(open('$STATE/sweep_assignment.json'))['accounts']['$1'].get('$2', [])))"),"
}

check_encoder() {   # SPIRL runs here but no pretraining submitted here and no encoder file -> stop
    if [[ -z $2 && $MINE == *",sw_${1}_spirl_"* && ! -f $(encoder $1) ]]; then
        echo "ERROR: $1 SPIRL runs assigned here but neither its pretraining nor $(encoder $1)"; exit 1
    fi
}

case $STAGE in
smoke)
    PROJECT=disc_sweep_smoke   # smoke runs stay out of the scored project
    for t in $TASKS; do
        echo "$t airl  $(submit smoke_${t}_airl  airl_ppo.flax_full_jit  $t 01:00:00 0 "--algorithm.total_timesteps=10485760 --algorithm.nr_disc_steps=128")"
        echo "$t trirl $(submit smoke_${t}_trirl trirl_ppo.flax_full_jit $t 01:00:00 0 "--algorithm.total_timesteps=10485760 --algorithm.nr_disc_steps=512")"
        p=$(submit smoke_${t}_spirl_pre spirl.flax_full_jit $t 01:00:00 0 "--algorithm.total_timesteps=5242880 --algorithm.pretrain_env_steps=2097152 --algorithm.pretrain_save_path=$PWD/$OUT/smoke_${t}_encoder.msgpack")
        echo "$t spirl-pretrain $p"
        echo "$t spirl-load $(submit smoke_${t}_spirl_load spirl.flax_full_jit $t 01:00:00 0 "--algorithm.total_timesteps=10485760 --algorithm.nr_disc_steps=1024 --algorithm.pretrain_load_path=$PWD/$OUT/smoke_${t}_encoder.msgpack" $p)"
    done ;;
account)   # stage 1: 12 settings per method and task, seed 0
    NAME=${2:?usage: disc_sweep.sh account NAME [--dry-run]}; [[ ${3:-} == --dry-run ]] && DRY=1
    MINE=$(mine $NAME runs)
    echo "stage 1, account $NAME: $(echo "$MINE" | tr ',' '\n' | grep -c . || true) jobs, W&B $WANDB_ENTITY/$PROJECT$([[ $DRY == 1 ]] && echo ', dry run' || true)"
    for t in $TASKS; do
        p=$(submit pre_${t}_spirl spirl.flax_full_jit $t 06:00:00 0 "--algorithm.total_timesteps=5242880 $PRE_ARGS --algorithm.pretrain_save_path=$(encoder $t)")
        say "$t pretrain" "$p"; check_encoder $t "$p"
        for a in airl trirl spirl; do
            for lr in $(python3 -c "import json; print(' '.join(json.load(open('$SWEEP_GRID'))['learning_rate_disc']))"); do
                for k in $(python3 -c "import json; print(' '.join(map(str, json.load(open('$SWEEP_GRID'))['nr_disc_steps']['$a'])))"); do
                    run $t $a $k $lr 0 "$p"
                done
            done
        done
    done ;;
confirm)   # stage 2: the top settings of stage 1 (scripts/sweep/confirm.json) with seeds 1 and 2
    NAME=${2:?usage: disc_sweep.sh confirm NAME [--dry-run]}; [[ ${3:-} == --dry-run ]] && DRY=1
    [[ -f $STATE/confirm.json ]] || { echo "missing $STATE/confirm.json: run python scripts/sweep/score_sweep.py after stage 1 (and pull)"; exit 1; }
    MINE=$(mine $NAME confirm_runs)
    echo "stage 2 (confirmation), account $NAME: $(echo "$MINE" | tr ',' '\n' | grep -c . || true) jobs, W&B $WANDB_ENTITY/$PROJECT$([[ $DRY == 1 ]] && echo ', dry run' || true)"
    for t in $TASKS; do
        check_encoder $t ""
        python3 -c "
import json
c = json.load(open('$STATE/confirm.json')); g = json.load(open('$SWEEP_GRID'))
for a, settings in c.get('$t', {}).items():
    for s in settings:
        for seed in g['confirm_seeds']:
            print(a, s['nr_disc_steps'], s['learning_rate_disc'], seed)" | while read a k lr s; do run $t $a $k $lr $s ""; done
    done ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
