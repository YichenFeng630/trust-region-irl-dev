# Shared setup for the Slurm jobs in this folder; sourced by them, not run on its own.
# Submit the jobs from the repository root (sbatch scripts/slurm/<job>.sh): the repo is found via SLURM_SUBMIT_DIR.
# Overridable: REPO (this repository), RLX (RL-X checkout, default: next to the repo, as install.sh puts it),
# CONDA_ENV (default trirl_warp36, made by install.sh), CONDA_BASE (conda install), LOG_DIR (default REPO/logs).
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
RLX=${RLX:-$(dirname "$REPO")/RL-X}
CONDA_ENV=${CONDA_ENV:-trirl_warp36}
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
LOG_DIR=${LOG_DIR:-$REPO/logs}
mkdir -p "$LOG_DIR"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTHONPATH="$REPO:$RLX${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # several jobs may share a GPU's memory with other processes
# Warp kernel cache: a private, node-local copy per job, started from the shared cache (~/.cache/warp/<version>), which jobs then
# only read. Jobs compiling the same new kernels into the one shared cache at once (the home folder, shared by all nodes) collided:
# "CUDA kernel build failed with error code 6" (2026-11-30, the first pusht_viperx jobs). Kernels a job compiles stay in its copy,
# which is removed when the job ends. WARP_SHARED_CACHE=1 keeps the shared cache (e.g. to fill it once after a scene or Warp change).
if [[ ${WARP_SHARED_CACHE:-0} != 1 ]]; then
    _warp_version=$(python -c "import warp.config as c; print(c.version)" 2>/dev/null)
    export WARP_CACHE_PATH=${TMPDIR:-/tmp}/warp_cache_${USER}_${SLURM_JOB_ID:-$$}
    mkdir -p "$WARP_CACHE_PATH"
    if [[ -n $_warp_version && -d $HOME/.cache/warp/$_warp_version ]]; then
        cp -r "$HOME/.cache/warp/$_warp_version/." "$WARP_CACHE_PATH/" 2>/dev/null || true
    fi
    trap 'rm -rf "$WARP_CACHE_PATH"' EXIT
fi
# Warp prints a line per compiled kernel module; hide those (and headless-display warnings) from the job output
quiet() { grep -v --line-buffered "^Warp \|^   \|Module \|Kernel cache\|GLFW\|DISPLAY\|abstract_arrays\|return np.asarray"; }
describe() { echo "$(git -C "$REPO" log --oneline -1) | branch $(git -C "$REPO" branch --show-current) | env $CONDA_ENV | mujoco $(python -c 'import mujoco; print(mujoco.__version__)') | gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"; }
# Warp drops contacts or constraints silently except for an "overflow - please increase ..." warning: stop the run on it
watch_overflow() {   # watch_overflow PID LOG
    while kill -0 "$1" 2>/dev/null; do
        if grep -q "overflow - please increase" "$2" 2>/dev/null; then
            echo "OVERFLOW DETECTED, stopping run:"; grep -m3 "overflow - please increase" "$2"; kill "$1"; break
        fi; sleep 30
    done
}
# GPU metrics from nvidia-smi, sampled every GPU_SAMPLE_S (default 5) s for the whole job (training + final evaluation); at the end
# experiments/evaluation/log_gpu.py adds them to the run's W&B entry (summary gpu/*, a memory-over-time plot, the CSV). The job
# only sees its own GPU (Slurm), which log_gpu.py checks (gpu/count) and records (gpu/name, gpu/uuid).
gpu_monitor_start() {   # gpu_monitor_start CSV  (sets GPU_MON_PID)
    echo "timestamp,index,uuid,name,memory_used_MiB,memory_total_MiB,utilization_pct,power_W,temperature_C" > "$1"
    ( while true; do
        nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu \
            --format=csv,noheader,nounits >> "$1" 2>/dev/null
        sleep "${GPU_SAMPLE_S:-5}"
    done ) &
    GPU_MON_PID=$!
}
gpu_monitor_stop() { [[ -n $GPU_MON_PID ]] && { kill "$GPU_MON_PID" 2>/dev/null; wait "$GPU_MON_PID" 2>/dev/null; }; return 0; }
gpu_log_wandb() {   # gpu_log_wandb CSV WANDB_RUN_ID PROJECT ENTITY  (never fails the job)
    gpu_monitor_stop
    [[ -n $2 ]] || { echo "GPU metrics: no W&B run, kept in $1"; return 0; }
    python -u "$REPO/experiments/evaluation/log_gpu.py" --csv "$1" --wandb-run-id "$2" --wandb-project "$3" --wandb-entity "$4" \
        || echo "WARNING GPU metrics not logged to W&B (job result unaffected; CSV in $1)"
    return 0
}
