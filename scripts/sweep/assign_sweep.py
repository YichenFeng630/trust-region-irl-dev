"""Split the discriminator sweep (scripts/sweep/disc_sweep.sh, grid in scripts/sweep/grid.json) over the team's accounts so that it
finishes as early as possible. Same event simulation and longest-first assignment as scripts/paper/assign.py.

Stage 1 units: per task one SPIRL block (the task's 200M encoder pretraining + its 12 SPIRL runs, which load the encoder file, so they
stay in one account: the accounts cannot read each other's files) and the 24 AIRL / TRIRL runs (independent).
Stage 2 (--confirm, after score_sweep.py wrote scripts/sweep/confirm.json): the confirmation runs (top settings x seeds 1, 2); SPIRL
ones go to the account that holds the task's encoder, AIRL / TRIRL ones anywhere. Adds "confirm_runs" to the existing assignment.

    python scripts/sweep/assign_sweep.py            # stage 1 -> scripts/sweep/sweep_assignment.json
    python scripts/sweep/assign_sweep.py --confirm  # stage 2 -> adds confirm_runs to it
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "paper"))
from assign import makespan   # noqa: E402

GRID = json.load(open(os.environ.get("SWEEP_GRID") or os.path.join(HERE, "grid.json")))   # SWEEP_GRID: test hook (disc_sweep.sh)
# rough hours for 100M steps incl. the final evaluation (more discriminator steps per iteration = slower); SPIRL pretraining 200M
PRETRAIN_H = 1.6


def run_hours(k):
    return 2.0 if k >= 10240 else 1.5 if k >= 4096 else 1.2


def name(t, a, k, lr, seed=0):
    return f"sw_{t}_{a}_k{k}_lr{lr}" + (f"_s{seed}" if seed else "")


def stage1_units(tasks):
    out = []
    for t in tasks:
        spirl = [(k, lr) for lr in GRID["learning_rate_disc"] for k in GRID["nr_disc_steps"]["spirl"]]
        out.append({"id": f"spirl_block:{t}", "runs": [f"pre_{t}_spirl"] + [name(t, "spirl", k, lr) for k, lr in spirl],
                    "train_h": PRETRAIN_H, "follow_h": [run_hours(k) for k, _ in spirl]})
        for a in ("airl", "trirl"):
            for lr in GRID["learning_rate_disc"]:
                for k in GRID["nr_disc_steps"][a]:
                    out.append({"id": f"run:{name(t, a, k, lr)}", "runs": [name(t, a, k, lr)], "train_h": run_hours(k), "follow_h": []})
    return out


def place(gpus, plan, units, fixed=None):
    """Longest first, each unit to the account where that account then finishes earliest (fixed: unit id -> forced account)."""
    for u in sorted(units, key=lambda u: -(u["train_h"] + sum(u["follow_h"]))):
        best = (fixed or {}).get(u["id"]) or min(gpus, key=lambda n: (makespan(gpus[n], plan[n] + [u]), -gpus[n]))
        plan[best].append(u)
    return {n: (makespan(gpus[n], plan[n]) if plan[n] else 0.0) for n in gpus}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--accounts", default="scripts/paper/accounts.json")
    p.add_argument("--tasks", default="pusht pizza balance")
    p.add_argument("--out", default="scripts/sweep/sweep_assignment.json")
    p.add_argument("--confirm", action="store_true", help="stage 2: split the runs of --confirm-file")
    p.add_argument("--confirm-file", default="scripts/sweep/confirm.json")
    args = p.parse_args()
    gpus = {a["name"]: int(a["gpus"]) for a in json.load(open(args.accounts))}
    plan = {n: [] for n in gpus}

    if not args.confirm:
        us = stage1_units(args.tasks.split())
        finish = place(gpus, plan, us)
        out = {"tasks": args.tasks.split(), "accounts": {}}
        for n in gpus:
            out["accounts"][n] = {"gpus": gpus[n], "estimated_finish_h": round(finish[n], 1), "runs": [r for u in plan[n] for r in u["runs"]]}
        key = "runs"
    else:
        out = json.load(open(args.out))
        confirm = json.load(open(args.confirm_file))
        owner = {t: n for n, a in out["accounts"].items() for t in out["tasks"] if f"pre_{t}_spirl" in a["runs"]}
        us, fixed = [], {}
        for t, algos in confirm.items():
            for a, settings in algos.items():
                for s in settings:
                    for seed in GRID["confirm_seeds"]:
                        r = name(t, a, s["nr_disc_steps"], s["learning_rate_disc"], seed)
                        us.append({"id": f"run:{r}", "runs": [r], "train_h": run_hours(int(s["nr_disc_steps"])), "follow_h": []})
                        if a == "spirl":
                            fixed[f"run:{r}"] = owner[t]   # needs the encoder file of that account
        finish = place(gpus, plan, us, fixed)
        for n in gpus:
            out["accounts"][n]["confirm_runs"] = [r for u in plan[n] for r in u["runs"]]
            out["accounts"][n]["confirm_estimated_finish_h"] = round(finish[n], 1)
        key = "confirm_runs"

    runs_all = [r for n in gpus for r in out["accounts"][n][key]]
    assert len(runs_all) == len(set(runs_all)) == sum(len(u["runs"]) for u in us), "every run exactly once"
    for n in gpus:
        print(f"{n:9s} {gpus[n]:2d} GPUs  {len(out['accounts'][n][key]):3d} jobs  finish ~{finish[n]:4.1f} h")
    total = sum(u["train_h"] + sum(u["follow_h"]) for u in us)
    print(f"{len(runs_all)} jobs; lower bound {total / sum(gpus.values()):.1f} h; wrote {args.out} ({key})")
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
