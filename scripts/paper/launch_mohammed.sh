#!/bin/bash
# Mohammed's share of the paper runs (3 GPUs; scripts/paper/assignment.json, account "mohammed"). Run from anywhere in a clone of the
# paper branch rss_abs, with the three demo files in trirl_dataset/rl_expert/ (docs/team_launch.md):
#   bash scripts/paper/launch_mohammed.sh --dry-run    # print the sbatch commands
#   bash scripts/paper/launch_mohammed.sh              # submit
# Every job runs on its task's GPU model (PushT: RTX 3090, pizza / balance: RTX A5000), logs to W&B RSS_TRIRL/RSS_abstract_experiment
# and ends with its final evaluation (best + latest). Resubmit failed runs: bash scripts/paper/launch_mohammed.sh --only <run_name>[,<run_name>]
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
md5sum --quiet -c scripts/paper/data_md5.txt || { echo "demo data missing or different: the three demo files come with the repository in trirl_dataset/rl_expert/: git fetch && git reset --hard origin/rss_abs (docs/team_launch.md, step 1.3)"; exit 1; }
[[ -f scripts/paper/disc_settings.json ]] || { echo "scripts/paper/disc_settings.json missing (pull the latest rss_abs)"; exit 1; }
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
export WANDB_ENTITY=RSS_TRIRL
exec bash scripts/paper/launch_paper_runs.sh --account mohammed "$@"
