#!/bin/bash
# Diffusion Policy in the PushT transfer MDP (block-table friction 0.05, docs/paper_experiments.md 3.2). DP has no reward to
# retrain on, so its trained policy (dp_pusht_s<seed>, scripts/dp/run_dp.sh) is rolled out zero-shot, with the same final
# evaluation as the team's transfer runs (scripts/slurm/retrain_job.sh: final_eval.py on best and latest with
# --env-args="--environment.friction=0.05"; 512 start poses, Warp). Evaluation code unchanged; results go to a new W&B run.
# Run with the Python environment already active:
#
#   bash scripts/dp/transfer_dp.sh SEED
#
# Variables (defaults): FRICTION (0.05; empty = the training env, for reproduction checks), CHECKPOINTS (best,latest),
# WANDB_ENTITY (RSS_TRIRL), PROJECT (RSS_abstract_experiment), GROUP (pusht_transfer_dp), SUFFIX (transfer),
# SRC_ENTITY / SRC_PROJECT (RSS_TRIRL / RSS_abstract_experiment: the trained run), RLX, LOG_DIR (REPO/logs).
# The run is experiments/runs/$PROJECT/$GROUP/dp_pusht_s<seed>_$SUFFIX, its models/ link to the trained run's models.
set -o pipefail
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
SEED=${1:?usage: transfer_dp.sh SEED}
FRICTION=${FRICTION-0.05}; CHECKPOINTS=${CHECKPOINTS:-best,latest}
WANDB_ENTITY=${WANDB_ENTITY:-RSS_TRIRL}; PROJECT=${PROJECT:-RSS_abstract_experiment}; GROUP=${GROUP:-pusht_transfer_dp}
SUFFIX=${SUFFIX:-transfer}; SRC_PROJECT=${SRC_PROJECT:-RSS_abstract_experiment}; SRC_ENTITY=${SRC_ENTITY:-RSS_TRIRL}
SRC_NAME=dp_pusht_s${SEED}; SRC_DIR=$REPO/experiments/runs/$SRC_PROJECT/pusht_dp/$SRC_NAME
RUN_NAME=${SRC_NAME}_$SUFFIX; RUN_DIR=$REPO/experiments/runs/$PROJECT/$GROUP/$RUN_NAME
ENV_ARGS=""; [[ -n $FRICTION ]] && ENV_ARGS="--environment.friction=$FRICTION"   # the same string as the team's transfer jobs
RLX=${RLX:-$(dirname "$REPO")/RL-X}; LOG_DIR=${LOG_DIR:-$REPO/logs}; mkdir -p "$LOG_DIR"
export PYTHONPATH="$REPO:$RLX${PYTHONPATH:+:$PYTHONPATH}" XLA_PYTHON_CLIENT_PREALLOCATE=false
LOG=$LOG_DIR/${RUN_NAME}_$(date +%Y%m%d_%H%M%S).final_eval

mkdir -p "$RUN_DIR/models"
for ck in ${CHECKPOINTS//,/ }; do
  [[ -f $SRC_DIR/models/$ck.model ]] || { echo "missing $SRC_DIR/models/$ck.model"; exit 1; }
  ln -sfn "$SRC_DIR/models/$ck.model" "$RUN_DIR/models/$ck.model"
done
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "$(tail -1 "$REPO/GIT_COMMIT" 2>/dev/null | cut -c1-30) | $RUN_NAME from $SRC_NAME | env args [$ENV_ARGS] | $CHECKPOINTS | $GPU | log $LOG"

# a new W&B run for the evaluation (final_eval.py resumes it by id and adds its results)
WID=$(SRC_DIR=$SRC_DIR SRC_NAME=$SRC_NAME RUN_NAME=$RUN_NAME GROUP=$GROUP PROJECT=$PROJECT SRC_PROJECT=$SRC_PROJECT \
  WANDB_ENTITY=$WANDB_ENTITY SRC_ENTITY=$SRC_ENTITY FRICTION=$FRICTION CHECKPOINTS=$CHECKPOINTS GPU="$GPU" GIT_COMMIT_FILE="$REPO/GIT_COMMIT" python - <<'EOF'
import hashlib, os, wandb
e = os.environ
src = wandb.Api().runs(f"{e['SRC_ENTITY']}/{e['SRC_PROJECT']}", filters={"display_name": e["SRC_NAME"]})
src_id = src[0].id if len(src) else ""
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()
config = {"source_run": e["SRC_NAME"], "source_run_id": src_id, "transfer_mode": "zero_shot_rollout",
          "friction": float(e["FRICTION"]) if e["FRICTION"] else 0.0, "dp_eval_seed": int(e.get("DP_EVAL_SEED", "0")),
          "gpu": e["GPU"], "code": open(e["GIT_COMMIT_FILE"]).read().split()[0] if os.path.exists(e["GIT_COMMIT_FILE"]) else "",
          **{f"checkpoint_md5/{ck}": md5(os.path.join(e["SRC_DIR"], "models", f"{ck}.model")) for ck in e["CHECKPOINTS"].split(",")}}
run = wandb.init(entity=e["WANDB_ENTITY"], project=e["PROJECT"], name=e["RUN_NAME"], group=e["GROUP"], job_type="eval", config=config)
rid = run.id
run.finish()
print(rid)
EOF
)
WID=$(echo "$WID" | tail -1)
[[ $WID =~ ^[a-z0-9]{8}$ ]] || { echo "could not create the W&B run: $WID"; exit 2; }

cd "$REPO/experiments"
python -u "$REPO/experiments/evaluation/final_eval.py" --run-dir "$RUN_DIR" --env-name pusht_mjx --env-args="$ENV_ARGS" \
  --checkpoints "$CHECKPOINTS" --wandb-run-id "$WID" --wandb-project "$PROJECT" --wandb-entity "$WANDB_ENTITY" > "$LOG" 2>&1; RC=$?
grep "\[final_eval\]" "$LOG"
grep -q "overflow - please increase" "$LOG" && { echo "Warp buffer overflow"; exit 3; }
grep -q "Traceback\|Uncaught exception" "$LOG" && { echo "evaluation failed:"; tail -15 "$LOG"; exit 4; }
[[ $RC -eq 0 ]] || { echo "final_eval exited with $RC"; tail -15 "$LOG"; exit $RC; }
# the evaluated env must be the intended one
for ck in ${CHECKPOINTS//,/ }; do
  python - "$RUN_DIR/final_eval/$ck/summary.json" "${FRICTION:-0}" <<'EOF' || exit 5
import json, sys
s = json.load(open(sys.argv[1]))
ok = abs(s["friction"] - float(sys.argv[2])) < 1e-9 and s["n_episodes"] == 512
print(f"[check] {sys.argv[1]}: friction {s['friction']}, {s['n_episodes']} episodes -> {'OK' if ok else 'WRONG'}")
sys.exit(0 if ok else 1)
EOF
done
echo "$RUN_NAME done: $RUN_DIR (W&B $WANDB_ENTITY/$PROJECT/$WID)"
