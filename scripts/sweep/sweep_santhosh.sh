#!/bin/bash
# Santhosh's share of the discriminator sweep (scripts/sweep/sweep_assignment.json, account "santhosh"; docs/team_launch.md, "Discriminator sweep").
# Run from anywhere in a clone of rss_abs, with the demo files in trirl_dataset/rl_expert/:
#   bash scripts/sweep/sweep_santhosh.sh --dry-run    # print the jobs
#   bash scripts/sweep/sweep_santhosh.sh              # stage 1: submit (W&B RSS_TRIRL/disc_sweep; each job on its task's GPU model)
#   bash scripts/sweep/sweep_santhosh.sh confirm      # stage 2, when Santhosh says so (after git pull): the confirmation runs (seeds 1, 2)
#   TASKS="pizza balance" bash scripts/sweep/sweep_santhosh.sh   # only these tasks (e.g. PushT later, when its demos are in)
#   ONLY=sw_pizza_airl_k38_lr1e-4 bash scripts/sweep/sweep_santhosh.sh   # resubmit failed runs
exec bash "$(dirname "$(readlink -f "$0")")/sweep_launch.sh" santhosh "$@"
