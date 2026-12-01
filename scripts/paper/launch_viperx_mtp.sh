#!/bin/bash
# MTP with the learned PushT rewards on the ViperX 300s (experiments/mtp_transfer, --robot viperx): launch_paper_mtp.sh with the robot
# replaced. One GPU job per algorithm (AIRL, TRIRL, SPIRL), plus the baseline. Each algorithm's job rolls MTP out on pusht_viperx (its
# scene, controller and start-pose sampler) with the reward of every PushT training seed (TRAINING_SEEDS, <algo>_pusht_s<k>, latest
# checkpoint as the retraining uses; the rewards were learned with the FR3) as its cost, from the same random T start poses (one per
# entry of POSE_SEEDS); the baseline job rolls MTP out with its original hand-designed cost from the same poses (scripts/slurm/mtp_job.sh,
# ROBOT=viperx). The checkpoints come from W&B when they are not on disk. GPU: PushT's (tasks.sh: RTX 3090).
# W&B: team RSS_TRIRL, project RSS_abstract_experiment, group pusht_viperx_mtp_<algo>, run <algo>_pusht_s<k>_mtp_viperx; baseline: group
# pusht_viperx_mtp_baseline, run baseline_pusht_mtp_viperx (summary mtp/*, the episode table, one video per pose, the job's GPU metrics).
# Local results: experiments/mtp_transfer_results/pusht_viperx_mtp_<algo>/.
#
#   bash scripts/paper/launch_viperx_mtp.sh --dry-run        # print the sbatch commands
#   bash scripts/paper/launch_viperx_mtp.sh                  # submit
#   bash scripts/paper/launch_viperx_mtp.sh --only baseline  # (re)submit some of them (comma-separated: --only airl,trirl)
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root, wherever it is called from
REPO=$PWD
source scripts/paper/tasks.sh

# Seeds, as lists of strings: one random T start pose per pose seed; one reward per training seed
POSE_SEEDS=("0" "1" "2" "3" "4" "5" "6" "7" "8" "9")
TRAINING_SEEDS=("0" "1" "2" "3" "4")
ALGORITHMS=("airl" "trirl" "spirl" "baseline")   # baseline: MTP with its original cost (one run, no checkpoint)
CHECKPOINT=latest          # latest (end of training, as the retraining) | best
SUCCESS_THRESHOLD=0.05     # PushT's success rule (AND: pos_err < thr m and orient_err < thr rad)
SUCCESS_MODE=AND
T_JOB=04:00:00             # per job; estimated ~1 h (5 rewards x 10 poses x <= 250 planning steps; baseline ~15 min)
ROBOT=viperx
export WANDB_ENTITY=RSS_TRIRL; PROJECT=RSS_abstract_experiment

DRY=0; ONLY=""
while [[ $# -gt 0 ]]; do case $1 in
    --dry-run) DRY=1 ;;
    --only) ONLY=",$2,"; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
esac; shift; done

[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
[[ -d trust_region_irl/environments/pusht_viperx ]] || { echo "trust_region_irl/environments/pusht_viperx missing (pull the latest rss_abs)"; exit 1; }
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
mkdir -p logs

GPU=$(task_gpu pusht_viperx)
TSV=scripts/paper/jobs_viperx_mtp_$(date +%Y%m%d_%H%M).tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\tkind\tcheckpoint\n" > "$TSV"
for algo in "${ALGORITHMS[@]}"; do
    [[ -z $ONLY || $ONLY == *",$algo,"* ]] || continue
    name=pusht_viperx_mtp_$algo
    exports="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY,PROJECT=$PROJECT,ALGO=$algo,ROBOT=$ROBOT,POSE_SEEDS=${POSE_SEEDS[*]},TRAINING_SEEDS=${TRAINING_SEEDS[*]}"
    exports+=",CHECKPOINT=$CHECKPOINT,SUCCESS_THRESHOLD=$SUCCESS_THRESHOLD,SUCCESS_MODE=$SUCCESS_MODE"
    cmd=(sbatch --parsable -t "$T_JOB" -J "$name" --gres="gpu:$GPU:1" --output="logs/%x_%j.out" --export="$exports" scripts/slurm/mtp_job.sh)
    if [[ $DRY == 1 ]]; then
        echo "${cmd[*]}"
    else
        id=$("${cmd[@]}")
        if [[ $algo == baseline ]]; then source_runs="MTP original cost"; wandb_runs="baseline_pusht_mtp_viperx"
        else source_runs="$CHECKPOINT of ${algo}_pusht_s{${TRAINING_SEEDS[*]}}"; wandb_runs=$(printf "${algo}_pusht_s%s_mtp_viperx " "${TRAINING_SEEDS[@]}"); fi
        printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "-" mtp_viperx "$source_runs" >> "$TSV"
        echo "mtp     $name $id  (W&B group $name: $wandb_runs)"
    fi
done
[[ $DRY == 1 ]] || echo "jobs written to $TSV"
