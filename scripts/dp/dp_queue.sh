#!/bin/bash
# Run several DP paper runs on the GPUs of one machine: run i goes to GPU (i mod #GPUs), and each GPU runs its share one
# after the other (DP keeps a GPU at ~100%, so two runs on one GPU are not faster). With the Python environment active:
#
#   GPUS="0 1 2" RUNS="pusht:0 pizza:0 balance:0 pusht:1 pizza:1 balance:1" bash scripts/dp/dp_queue.sh
#
# Other variables are passed on to scripts/dp/run_dp.sh (STEPS, EVAL_EVERY, WANDB_ENTITY, PROJECT, ...). The summary of
# each run is in logs/dp_queue_<time>_gpu<g>.log; detach with setsid nohup ... & on a remote machine.
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
read -ra G <<< "${GPUS:?set GPUS, e.g. GPUS=\"0 1 2\"}"; read -ra R <<< "${RUNS:?set RUNS, e.g. RUNS=\"pusht:0 pizza:0\"}"
STAMP=$(date +%Y%m%d_%H%M%S); mkdir -p "$REPO/logs"
for g in "${!G[@]}"; do
  ( for i in "${!R[@]}"; do
      (( i % ${#G[@]} == g )) || continue
      task=${R[$i]%%:*}; seed=${R[$i]##*:}
      CUDA_VISIBLE_DEVICES=${G[$g]} bash "$REPO/scripts/dp/run_dp.sh" "$task" "$seed"; echo "dp_${task}_s${seed} exit $?"
    done ) > "$REPO/logs/dp_queue_${STAMP}_gpu${G[$g]}.log" 2>&1 &
done
echo "started ${#R[@]} runs on GPUs ${G[*]}; logs/dp_queue_${STAMP}_gpu*.log"
wait
