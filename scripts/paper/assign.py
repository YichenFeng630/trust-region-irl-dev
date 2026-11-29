"""Split the 75 paper runs over the team's cluster accounts so that they all finish as early as possible.

Units: 15 PushT chains (a PushT training run + its retraining + its transfer run: kept in one account, because the
retraining needs the training run's checkpoint file and Slurm dependencies only work inside one account) and 30 pizza /
balance training runs (no dependants). Each account runs as many jobs at once as it has GPUs. Longest-processing-time
list scheduling: units in order of decreasing length, each to the account where it would finish earliest (simulated per
GPU slot; a chain's two follow-up jobs start when its training job ends, on the account's next free slots).

Durations (hours) per algorithm and task: --durations JSON {"<task>/<algo>": h, ..., "retrain": h}; without it, rough
defaults (to refine from measured run times).

    python scripts/paper/assign.py --accounts scripts/paper/accounts.json [--durations d.json] [--out scripts/paper/assignment.json]
accounts.json: [{"name": "stud_sitamma", "gpus": 3}, {"name": "...", "gpus": 10}, ...]
"""
import argparse
import heapq
import json

TASKS = ("pusht", "pizza", "balance")
ALGOS = ("airl", "trirl", "spirl")
SEEDS = range(5)
DEFAULT = {**{f"{t}/{a}": 4.5 for t in TASKS for a in ALGOS}, **{f"{t}/spirl": 5.5 for t in TASKS}, "retrain": 1.5}


def units(dur):
    out = []
    for a in ALGOS:
        for k in SEEDS:
            out.append({"id": f"chain:{a}_pusht_s{k}", "runs": [f"{a}_pusht_s{k}", f"{a}_pusht_s{k}_retrain", f"{a}_pusht_s{k}_transfer"],
                        "train_h": dur[f"pusht/{a}"], "follow_h": [dur["retrain"], dur["retrain"]]})
    for t in ("pizza", "balance"):
        for a in ALGOS:
            for k in SEEDS:
                out.append({"id": f"run:{a}_{t}_s{k}", "runs": [f"{a}_{t}_s{k}"], "train_h": dur[f"{t}/{a}"], "follow_h": []})
    return out


def makespan(gpus, us):
    """Event simulation of one account: `gpus` jobs at a time; trainings are ready at 0 (longest first), a chain's follow-ups
    become ready when its training ends; a free GPU takes a ready follow-up first, else the next training (as Slurm fills
    free GPUs with any eligible job). Returns the time the last job ends."""
    trainings = sorted(range(len(us)), key=lambda i: -us[i]["train_h"])
    free = [0.0] * gpus
    heapq.heapify(free)
    follow = []   # (ready time, duration)
    end = 0.0
    while trainings or follow:
        t = heapq.heappop(free)
        ready = [f for f in follow if f[0] <= t]
        if ready:
            f = min(ready); follow.remove(f); finish = t + f[1]
        elif trainings:
            u = us[trainings.pop(0)]; finish = t + u["train_h"]
            follow += [(finish, h) for h in u["follow_h"]]
        else:   # only follow-ups left, none ready yet: wait for the earliest
            f = min(follow); follow.remove(f); finish = f[0] + f[1]
        end = max(end, finish)
        heapq.heappush(free, finish)
    return end


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--accounts", default="scripts/paper/accounts.json")
    p.add_argument("--durations", default="")
    p.add_argument("--out", default="scripts/paper/assignment.json")
    args = p.parse_args()
    accounts = json.load(open(args.accounts))
    dur = dict(DEFAULT)
    if args.durations:
        dur.update(json.load(open(args.durations)))

    def schedule(chains_to_biggest):
        gpus = {a["name"]: int(a["gpus"]) for a in accounts}
        plan = {a["name"]: [] for a in accounts}
        todo = sorted(units(dur), key=lambda u: -(u["train_h"] + sum(u["follow_h"])))
        if chains_to_biggest:   # all PushT chains on the account with the most GPUs (their short follow-ups use its many slots)
            big = max(gpus, key=lambda n: gpus[n])
            plan[big] += [u for u in todo if u["follow_h"]]
            todo = [u for u in todo if not u["follow_h"]]
        for u in todo:   # longest first, each unit to the account where the account then finishes earliest
            best = min(gpus, key=lambda n: (makespan(gpus[n], plan[n] + [u]), -gpus[n]))
            plan[best].append(u)
        finish = {n: makespan(gpus[n], plan[n]) for n in gpus}
        return max(finish.values()), finish, plan

    options = [schedule(False), schedule(True)]
    total, finish, plan = min(options, key=lambda o: o[0])
    print(f"estimated finish: greedy {options[0][0]:.1f} h, chains on the biggest account {options[1][0]:.1f} h -> using {total:.1f} h"
          f" (lower bound {sum(u['train_h'] + sum(u['follow_h']) for u in units(dur)) / sum(int(a['gpus']) for a in accounts):.1f} h)")

    out = {"durations_h": dur, "accounts": {}}
    all_runs = []
    for name, us in plan.items():
        runs = [r for u in us for r in u["runs"]]
        all_runs += runs
        g = next(int(a["gpus"]) for a in accounts if a["name"] == name)
        out["accounts"][name] = {"gpus": g, "estimated_finish_h": round(finish[name], 1), "units": [u["id"] for u in us], "runs": runs}
        print(f"{name:20s} {g:2d} GPUs  {len(us):2d} units  {len(runs):2d} runs  finish ~{finish[name]:5.1f} h  "
              f"chains {sum(u['id'].startswith('chain') for u in us)}  pizza {sum('_pizza_' in u['id'] for u in us)}  balance {sum('_balance_' in u['id'] for u in us)}")
    assert len(all_runs) == 75 and len(set(all_runs)) == 75, "every run exactly once"
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
