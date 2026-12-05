#!/bin/bash
# Several DP paper runs on one machine of your own, all started together, several per GPU under CUDA MPS. This is how the
# paper runs were launched (2026-11-29, RTX 5090). Measured on one RTX 5090, training only: 1 run 96, 2 runs 125, 3 runs
# 133 gradient steps/s in total; without MPS, 2 runs reach only 89 (hence dp_queue.sh, which runs them one after the other).
# Run i goes to GPU G[i mod #GPUs], so with RUNS ordered task by task each GPU gets one PushT, one pizza and one balance run.
# Every run is scripts/dp/run_dp.sh with its defaults; pizza evaluates with 64 envs during training (the fixed pizza is
# deterministic, only DP's samples differ), PushT and balance with 512. Starts the MPS daemon if it is not running and stops
# it at the end. With the Python environment active (detach with setsid nohup ... & on a remote machine):
#
#   GPUS="0 1 2" RUNS="pusht:0 pizza:0 balance:0 pizza:1 balance:1 pusht:1 balance:2 pusht:2 pizza:2" bash scripts/dp/launch_mps.sh
#
# One log per run in logs/dp_mps_<time>/dp_<task>_s<seed>.out.
set -u
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
read -ra G <<< "${GPUS:?set GPUS, e.g. GPUS=\"0 1 2\"}"; read -ra R <<< "${RUNS:?set RUNS, e.g. RUNS=\"pusht:0 pizza:0\"}"
STAMP=$(date +%Y%m%d_%H%M); OUT=$REPO/logs/dp_mps_$STAMP; mkdir -p "$OUT"
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps} CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
pgrep -x nvidia-cuda-mps >/dev/null || nvidia-cuda-mps-control -d
echo "$(date '+%F %T') MPS daemon $(pgrep -x nvidia-cuda-mps >/dev/null && echo running || echo FAILED); $(git -C "$REPO" log --oneline -1 2>/dev/null)"
for i in "${!R[@]}"; do
  t=${R[$i]%%:*}; s=${R[$i]##*:}; g=${G[$((i % ${#G[@]}))]}
  n=512; [[ $t == pizza ]] && n=64
  ( CUDA_VISIBLE_DEVICES=$g NR_ENVS=$n bash "$REPO/scripts/dp/run_dp.sh" "$t" "$s"; echo "$(date '+%F %T') dp_${t}_s${s} exit $?" ) > "$OUT/dp_${t}_s${s}.out" 2>&1 &
  echo "$(date '+%F %T') started dp_${t}_s${s} on GPU $g (eval envs $n)"
  sleep 30   # stagger the compilations
done
wait
echo "$(date '+%F %T') all runs finished:"; grep -h " exit " "$OUT"/*.out
echo quit | nvidia-cuda-mps-control
echo "ALL DONE"
