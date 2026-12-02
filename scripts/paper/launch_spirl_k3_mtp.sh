#!/bin/bash
# SPIRL with 3 SPR prediction steps (k=3) on PushT, part 2 of 2 (5 jobs; part 1: launch_spirl_k3.sh, training + retraining): MTP with the
# reward of each k=3 training run as its cost, one job per training seed, as launch_paper_mtp.sh does for the paper runs (FR3, the same
# 10 start poses, latest checkpoint, success threshold 0.05, scripts/slurm/mtp_job.sh with RUN_SUFFIX=_k3).
# Each job waits for its training job: the job ids come from part 1's scripts/paper/jobs_spirl_k3_<date>.tsv (the newest, or --jobs FILE).
# A training job no longer in the queue must have finished: its checkpoint is then read from disk (or downloaded from W&B), no dependency.
# W&B: team RSS_TRIRL, project RSS_abstract_experiment, group pusht_mtp_spirl_k3, run spirl_pusht_s<k>_k3_mtp (summary mtp/*, the episode
# table, one video per pose, the job's GPU metrics). Local results: experiments/mtp_transfer_results/pusht_mtp_spirl_k3/s<k>/.
#
#   bash scripts/paper/launch_spirl_k3_mtp.sh --dry-run          # print the 5 sbatch commands
#   bash scripts/paper/launch_spirl_k3_mtp.sh                    # submit (after part 1)
#   bash scripts/paper/launch_spirl_k3_mtp.sh --only 2,4         # (re)submit some training seeds
#   bash scripts/paper/launch_spirl_k3_mtp.sh --jobs scripts/paper/jobs_spirl_k3_20261202_1200.tsv   # part 1's job list to wait for
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root, wherever it is called from
REPO=$PWD
source scripts/paper/tasks.sh

SUFFIX=_k3
TRAINING_SEEDS="0 1 2 3 4"
POSE_SEEDS="0 1 2 3 4 5 6 7 8 9"   # as launch_paper_mtp.sh
CHECKPOINT=latest; SUCCESS_THRESHOLD=0.05; SUCCESS_MODE=AND
T_JOB=02:00:00                     # per job (one reward, 10 poses; the paper's 5 rewards took 40 min in one job)
export WANDB_ENTITY=RSS_TRIRL; PROJECT=RSS_abstract_experiment
GPU=$(task_gpu pusht)

DRY=0; ONLY=""; JOBS=""
while [[ $# -gt 0 ]]; do case $1 in
    --dry-run) DRY=1 ;;
    --only) ONLY=",$2,"; shift ;;
    --jobs) JOBS=$2; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
esac; shift; done

[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
JOBS=${JOBS:-$(ls -t scripts/paper/jobs_spirl${SUFFIX}_2*.tsv 2>/dev/null | head -1 || true)}   # part 1's newest list (not part 2's _mtp_ lists)
[[ -n $JOBS && -f $JOBS ]] && echo "training job ids from $JOBS" || echo "no part-1 job list (scripts/paper/jobs_spirl${SUFFIX}_*.tsv): the training runs must be finished"
mkdir -p logs

TSV=scripts/paper/jobs_spirl${SUFFIX}_mtp_$(date +%Y%m%d_%H%M).tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\tkind\tcheckpoint\n" > "$TSV"
for k in $TRAINING_SEEDS; do
    [[ -z $ONLY || $ONLY == *",$k,"* ]] || continue
    train=spirl_pusht_s${k}${SUFFIX}; name=${train}_mtp
    ckpt=experiments/runs/$PROJECT/pusht_spirl$SUFFIX/$train/models/$CHECKPOINT.model.zip
    dep=""
    tid=""; [[ -n $JOBS && -f $JOBS ]] && tid=$(awk -F'\t' -v n="$train" '$1 == n {id = $2} END {print id}' "$JOBS")
    if [[ -n $tid && $(squeue -h -j "$tid" -o %i 2>/dev/null) ]]; then
        dep=$tid                                   # still pending / running: wait for it
    elif [[ ! -f $ckpt ]]; then
        echo "note: $train is not in the queue and $ckpt is missing: the job downloads it from W&B (it fails if the training did not finish)"
    fi
    exports="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY,PROJECT=$PROJECT,ALGO=spirl,ROBOT=fr3,RUN_SUFFIX=$SUFFIX,POSE_SEEDS=$POSE_SEEDS,TRAINING_SEEDS=$k"
    exports+=",CHECKPOINT=$CHECKPOINT,SUCCESS_THRESHOLD=$SUCCESS_THRESHOLD,SUCCESS_MODE=$SUCCESS_MODE,OUTPUT_DIR=$REPO/experiments/mtp_transfer_results/pusht_mtp_spirl$SUFFIX/s$k"
    cmd=(sbatch --parsable -t "$T_JOB" -J "$name" --gres="gpu:$GPU:1" --output="logs/%x_%j.out" --export="$exports" ${dep:+--dependency=afterok:$dep} scripts/slurm/mtp_job.sh)
    if [[ $DRY == 1 ]]; then
        echo "${cmd[*]}"
    else
        id=$("${cmd[@]}")
        printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "${dep:--}" mtp "$ckpt" >> "$TSV"
        echo "mtp      $name $id (after ${dep:-nothing: $train is done}; W&B group pusht_mtp_spirl$SUFFIX)"
    fi
done
[[ $DRY == 1 ]] || echo "jobs written to $TSV"
