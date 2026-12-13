#!/bin/bash
# SPIRL with 3 SPR prediction steps (k=3) on PushT, part 2 of 2 (5 jobs; part 1: launch_spirl_k3.sh, training + retraining): MTP with the
# reward of each k=3 training run as its cost, one job per training seed, as launch_paper_mtp.sh does for the paper runs (FR3, the same
# 10 start poses, latest checkpoint, success threshold 0.05, scripts/slurm/mtp_job.sh with RUN_SUFFIX=_k3).
# Run it once the 5 training runs have finished (part 1 may run in another account): the jobs start right away, without Slurm dependencies,
# and each downloads its training run's latest checkpoint from W&B (RSS_TRIRL/RSS_abstract_experiment, run spirl_pusht_s<k>_k3) unless it is
# on disk already; a job fails if its training run is not finished on W&B.
# W&B: team RSS_TRIRL, project RSS_abstract_experiment, group pusht_mtp_spirl_k3, run spirl_pusht_s<k>_k3_mtp (summary mtp/*, the episode
# table, one video per pose, the job's GPU metrics). Local results: experiments/mtp_transfer_results/pusht_mtp_spirl_k3/s<k>/.
#
#   bash scripts/paper/launch_spirl_k3_mtp.sh --dry-run          # print the 5 sbatch commands
#   bash scripts/paper/launch_spirl_k3_mtp.sh                    # submit (after the training runs have finished)
#   bash scripts/paper/launch_spirl_k3_mtp.sh --only 2,4         # (re)submit some training seeds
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

DRY=0; ONLY=""
while [[ $# -gt 0 ]]; do case $1 in
    --dry-run) DRY=1 ;;
    --only) ONLY=",$2,"; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
esac; shift; done

[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
mkdir -p logs

TSV=scripts/paper/jobs_spirl${SUFFIX}_mtp_$(date +%Y%m%d_%H%M).tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\tkind\tcheckpoint\n" > "$TSV"
for k in $TRAINING_SEEDS; do
    [[ -z $ONLY || $ONLY == *",$k,"* ]] || continue
    train=spirl_pusht_s${k}${SUFFIX}; name=${train}_mtp
    ckpt=experiments/runs/$PROJECT/pusht_spirl$SUFFIX/$train/models/$CHECKPOINT.model.zip
    exports="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY,PROJECT=$PROJECT,ALGO=spirl,ROBOT=fr3,RUN_SUFFIX=$SUFFIX,POSE_SEEDS=$POSE_SEEDS,TRAINING_SEEDS=$k"
    exports+=",CHECKPOINT=$CHECKPOINT,SUCCESS_THRESHOLD=$SUCCESS_THRESHOLD,SUCCESS_MODE=$SUCCESS_MODE,OUTPUT_DIR=$REPO/experiments/mtp_transfer_results/pusht_mtp_spirl$SUFFIX/s$k"
    cmd=(sbatch --parsable -t "$T_JOB" -J "$name" --gres="gpu:$GPU:1" --output="logs/%x_%j.out" --export="$exports" scripts/slurm/mtp_job.sh)
    if [[ $DRY == 1 ]]; then
        echo "${cmd[*]}"
    else
        id=$("${cmd[@]}")
        printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "-" mtp "$ckpt" >> "$TSV"
        echo "mtp      $name $id (reward of $train, from disk or W&B; W&B group pusht_mtp_spirl$SUFFIX)"
    fi
done
[[ $DRY == 1 ]] || echo "jobs written to $TSV"
