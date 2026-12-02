#!/bin/bash
# SPIRL with 3 SPR prediction steps (k=3; the paper runs: 5) on PushT, part 1 of 2 (15 jobs; part 2: launch_spirl_k3_mtp.sh, the MTP tests):
#    5 training runs           spirl_pusht_s<k>_k3, seeds 0-4: the paper's SPIRL PushT training (launch_paper_runs.sh: 200M SPR pretraining +
#                              400M steps, the PushT demos and absorbing states, disc_settings.json) with --algorithm.prediction_steps=3
#    5 retraining runs         spirl_pusht_s<k>_k3_retrain: KL PPO from scratch on the reward of training seed k, pusht_mjx (as the paper's)
#    5 ViperX retraining runs  spirl_pusht_s<k>_k3_viperx: the same on pusht_viperx (as launch_viperx_runs.sh)
# Each retraining job waits for its training job (--dependency=afterok) and loads that run's latest checkpoint. Every job ends with the final
# evaluation (best + latest) in its own W&B entry. GPU: PushT's (tasks.sh: RTX 3090). W&B: team RSS_TRIRL, project RSS_abstract_experiment,
# groups pusht_spirl_k3, pusht_retrain_spirl_k3, pusht_viperx_spirl_k3 (the retraining job scripts append _ppo_retraining to the run names).
# The job ids go to scripts/paper/jobs_spirl_k3_<date>.tsv, which part 2 reads to make the MTP tests wait for the training runs.
#
#   bash scripts/paper/launch_spirl_k3.sh --dry-run                       # print the 15 sbatch commands
#   bash scripts/paper/launch_spirl_k3.sh                                 # submit
#   bash scripts/paper/launch_spirl_k3.sh --only spirl_pusht_s2_k3_retrain   # (re)submit some (comma-separated run names; a retraining whose
#                                                                           # training is not resubmitted runs without dependency, on its checkpoint)
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root, wherever it is called from
REPO=$PWD
source scripts/paper/tasks.sh

K=3                                  # SPR prediction steps (the paper runs: 5, the code default)
SUFFIX=_k$K                          # added after the seed in every run name and to every group
SEEDS="0 1 2 3 4"
ALGO=spirl.flax_full_jit
export WANDB_ENTITY=RSS_TRIRL; PROJECT=RSS_abstract_experiment
T_TRAIN=1-12:00:00; T_RETRAIN=16:00:00   # as launch_paper_runs.sh (the paper's SPIRL PushT jobs took 5.4 h / 1.4 h)
RETRAIN_STEPS=400e6                      # as the paper's retraining
GPU=$(task_gpu pusht)

DRY=0; ONLY=""
while [[ $# -gt 0 ]]; do case $1 in
    --dry-run) DRY=1 ;;
    --only) ONLY=",$2,"; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
esac; shift; done
wanted() { [[ -z $ONLY || $ONLY == *",$1,"* ]]; }

[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
[[ -d trust_region_irl/environments/pusht_viperx ]] || { echo "trust_region_irl/environments/pusht_viperx missing (pull the latest rss_abs)"; exit 1; }
[[ -f scripts/paper/disc_settings.json ]] || { echo "missing scripts/paper/disc_settings.json"; exit 1; }
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
mkdir -p logs

DISC_ARGS=$(python3 -c "import json; d=json.load(open('scripts/paper/disc_settings.json'))['pusht']['spirl']; print(f\"--algorithm.nr_disc_steps={d['nr_disc_steps']} --algorithm.learning_rate_disc={d['learning_rate_disc']}\")")
TSV=scripts/paper/jobs_spirl${SUFFIX}_$(date +%Y%m%d_%H%M).tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\tkind\tcheckpoint\n" > "$TSV"
submit() {   # submit KIND RUN_NAME TIME DEPENDENCY SCRIPT VAR=VALUE...  (prints the job id)
    local kind=$1 name=$2 time=$3 dep=$4 script=$5; shift 5
    local exports="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY"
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
for k in $SEEDS; do   # the 5 training runs first, so Slurm starts them before any retraining
    name=spirl_pusht_s${k}${SUFFIX}
    wanted "$name" || continue
    TRAIN_JOB[$k]=$(CKPT="" submit train "$name" "$T_TRAIN" "" scripts/slurm/train_job.sh \
        ALGO=$ALGO ENV_NAME=$(task_env pusht) SEED=$k RUN_NAME=$name PROJECT=$PROJECT EXP_NAME=pusht_spirl$SUFFIX \
        "ALGO_ARGS=$(task_args pusht $ALGO) $DISC_ARGS --algorithm.prediction_steps=$K" "ENV_ARGS=$(task_envargs pusht)")
    echo "train    $name ${TRAIN_JOB[$k]}"
done

for k in $SEEDS; do
    src=experiments/runs/$PROJECT/pusht_spirl$SUFFIX/spirl_pusht_s${k}${SUFFIX}/models/latest.model.zip   # the training run's reward
    for kind in retrain viperx; do
        name=spirl_pusht_s${k}${SUFFIX}_$kind
        wanted "$name" || continue
        env=$([[ $kind == viperx ]] && task_env pusht_viperx || task_env pusht)
        id=$(CKPT=$src submit $kind "$name" "$T_RETRAIN" "${TRAIN_JOB[$k]}" scripts/slurm/retrain_job.sh \
            SRC_CKPT=$src ALGO=$ALGO ENV_NAME=$env SEED=$k STEPS=$RETRAIN_STEPS RUN_NAME=$name PROJECT=$PROJECT \
            EXP_NAME=pusht_${kind}_spirl$SUFFIX "ENV_ARGS=")
        echo "$kind $(printf '%*s' $((7 - ${#kind})) '')$name $id (after ${TRAIN_JOB[$k]:-nothing: its training is not submitted now})"
    done
done
[[ $DRY == 1 ]] || echo "jobs written to $TSV (part 2, the MTP tests: bash scripts/paper/launch_spirl_k3_mtp.sh)"
