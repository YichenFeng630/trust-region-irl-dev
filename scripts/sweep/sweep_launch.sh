#!/bin/bash
# Shared preflight + submit for the per-person sweep scripts (sweep_<name>.sh): checks the branch, the demo data of the swept tasks
# (md5, scripts/paper/data_md5.txt) and the W&B login, then submits the account's share (scripts/sweep/sweep_assignment.json).
#   bash scripts/sweep/sweep_launch.sh NAME [confirm] [--dry-run]   stage 1, or with "confirm" stage 2 (confirmation runs)
#   TASKS="pizza balance" restricts to tasks; ONLY=a,b resubmits runs
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
NAME=${1:?usage: sweep_launch.sh NAME [confirm] [--dry-run]}; shift
STAGE=account; [[ ${1:-} == confirm ]] && { STAGE=confirm; shift; }
[[ $(git branch --show-current) == rss_abs ]] || { echo "not on the paper branch rss_abs"; exit 1; }
TASKS=${TASKS:-pusht pizza balance}
MD5=${SWEEP_MD5:-scripts/paper/data_md5.txt}   # SWEEP_MD5: test hook (smoke test with another PushT file)
declare -A FILE=([pusht]=pusht_mtp_random_200_episodes [pizza]=pizza_dr_demos_100_fixed_centre [balance]=balance_fr3_varied30s_300_hist)
for t in $TASKS; do
    line=$(grep "${FILE[$t]}" "$MD5") || { echo "no md5 for the $t demos in $MD5"; exit 1; }
    echo "$line" | md5sum --quiet -c - || { echo "$t demo data missing or different (docs/team_launch.md, step 3)"; exit 1; }
done
grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || { echo "not logged in to W&B: run 'wandb login' (a member of the RSS_TRIRL team)"; exit 1; }
export WANDB_ENTITY=RSS_TRIRL TASKS
exec bash scripts/sweep/disc_sweep.sh $STAGE "$NAME" "${1:-}"
