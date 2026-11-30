#!/bin/bash
# PushT rewards retrained on the ViperX 300s (pusht_viperx): PPO with the KL trust region from scratch on the frozen reward of a PushT
# training run (its latest checkpoint, as the paper's retraining), in the pusht_viperx env, with the paper's retraining settings
# (scripts/slurm/retrain_job.sh, 400M steps, PushT's GPU model: RTX 3090). Called by launch_<name>_viperx.sh with that person's runs.
# A run's checkpoint is used from disk if there (the account that trained it) or else downloaded from W&B RSS_TRIRL/RSS_abstract_experiment.
# Every job ends with its final evaluation (best + latest) on pusht_viperx. W&B: team RSS_TRIRL, project RSS_abstract_experiment, group
# pusht_viperx_<algo>, run <algo>_pusht_s<k>_viperx (the paper's naming: <algo>_pusht_s<k>_<kind>, group pusht_<kind>_<algo>; kind = viperx).
#
#   bash scripts/paper/launch_viperx_runs.sh --runs "airl:0 airl:1 spirl:0" [--dry-run] [--only spirl_pusht_s0_viperx,...]
#     --runs     <algo>:<seed> pairs (algo: airl | trirl | spirl): the PushT training runs <algo>_pusht_s<seed> whose rewards are retrained
#     --dry-run  print every sbatch command, submit nothing
#     --only A,B submit only these run names (to resubmit a failed run)
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root, wherever it is called from
REPO=$PWD
source scripts/paper/tasks.sh
DRY=0; ONLY=""; RUNS=""
while [[ $# -gt 0 ]]; do case $1 in
    --dry-run) DRY=1 ;;
    --only) ONLY=",$2,"; shift ;;
    --runs) RUNS=$2; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
esac; shift; done
[[ -n $RUNS ]] || { echo "no runs given (--runs \"<algo>:<seed> ...\")"; exit 1; }

export WANDB_ENTITY=${WANDB_ENTITY:-RSS_TRIRL}
PROJECT=RSS_abstract_experiment   # where the PushT training runs are, and where these runs go
STEPS=400e6                       # as the paper's retraining (launch_paper_runs.sh: RETRAIN_STEPS)
T_RETRAIN=16:00:00                # as the paper's retraining jobs
ENV_NAME=$(task_env pusht_viperx); GPU=$(task_gpu pusht_viperx)
full_algo() { case $1 in airl) echo airl_ppo.flax_full_jit ;; trirl) echo trirl_ppo.flax_full_jit ;; spirl) echo spirl.flax_full_jit ;; *) echo "unknown algorithm $1" >&2; exit 1 ;; esac; }
mkdir -p logs

TSV=scripts/paper/jobs_viperx_$(date +%Y%m%d_%H%M).tsv
[[ $DRY == 1 ]] || printf "run_name\tjob_id\tdepends_on\tkind\tcheckpoint\n" > "$TSV"
for r in $RUNS; do
    algo=${r%%:*}; k=${r##*:}
    name=${algo}_pusht_s${k}_viperx
    [[ -z $ONLY || $ONLY == *",$name,"* ]] || continue
    ext=$([[ $algo == spirl ]] && echo ".model.zip" || echo ".model")   # SPIRL saves *.model.zip, AIRL / TRIRL *.model
    src=experiments/runs/$PROJECT/pusht_$algo/${algo}_pusht_s$k/models/latest$ext
    exports="ALL,REPO=$REPO,WANDB_ENTITY=$WANDB_ENTITY,SRC_CKPT=$src,SRC_FETCH=$algo $k,SRC_PROJECT=$PROJECT,ALGO=$(full_algo "$algo"),ENV_NAME=$ENV_NAME"
    exports+=",SEED=$k,STEPS=$STEPS,RUN_NAME=$name,PROJECT=$PROJECT,EXP_NAME=pusht_viperx_$algo,ENV_ARGS="
    cmd=(sbatch --parsable -t "$T_RETRAIN" -J "$name" --gres="gpu:$GPU:1" --output="logs/%x_%j.out" --export="$exports" scripts/slurm/retrain_job.sh)
    if [[ $DRY == 1 ]]; then
        echo "${cmd[*]}"
    else
        id=$("${cmd[@]}")
        printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "-" viperx "$src" >> "$TSV"
        echo "viperx  $name $id  (reward of ${algo}_pusht_s$k; W&B group pusht_viperx_$algo)"
    fi
done
[[ $DRY == 1 ]] || echo "jobs written to $TSV"
