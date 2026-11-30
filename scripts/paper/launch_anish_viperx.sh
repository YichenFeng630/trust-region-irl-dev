#!/bin/bash
# Anish's share of the PushT rewards retrained on the ViperX 300s (pusht_viperx): the rewards of AIRL s0-s4 and TRIRL s0-s4 (10 jobs; the checkpoints are on this account).
# SPIRL s0 (spirl_pusht_s0_viperx) is done (2026-11-30) and no longer submitted here; SPIRL s1-s4 are in launch_mohammed_viperx.sh.
# Run from anywhere in a clone of the paper branch rss_abs, with the three demo files in trirl_dataset/rl_expert/ (docs/team_launch.md):
#   bash scripts/paper/launch_anish_viperx.sh --dry-run    # print the sbatch commands
#   bash scripts/paper/launch_anish_viperx.sh              # submit
# PPO with the KL trust region from scratch on each frozen reward (latest checkpoint), the paper's retraining settings, 400M steps, RTX 3090;
# W&B RSS_TRIRL/RSS_abstract_experiment, group pusht_viperx_<algo>, run <algo>_pusht_s<k>_viperx; each job ends with its final evaluation
# (best + latest) on pusht_viperx. Resubmit failed runs: bash scripts/paper/launch_anish_viperx.sh --only <run_name>[,<run_name>]
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
md5sum --quiet -c scripts/paper/data_md5.txt || { echo "demo data missing or different: the three demo files come with the repository in trirl_dataset/rl_expert/: git fetch && git reset --hard origin/rss_abs (docs/team_launch.md, step 1.3)"; exit 1; }
[[ -d trust_region_irl/environments/pusht_viperx ]] || { echo "trust_region_irl/environments/pusht_viperx missing (pull the latest rss_abs)"; exit 1; }
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
export WANDB_ENTITY=RSS_TRIRL
exec bash scripts/paper/launch_viperx_runs.sh --runs "airl:0 airl:1 airl:2 airl:3 airl:4 trirl:0 trirl:1 trirl:2 trirl:3 trirl:4" "$@"
