"""Score the discriminator sweep (scripts/sweep/disc_sweep.sh, grid in scripts/sweep/grid.json) in its two stages.

Score of a run = mean eval/task_score over the evaluations from FROM_STEPS env steps on (default 75M of 100M), as Yichen Feng scored
his AIRL sweep. The sweep is split over four accounts, so by default the runs are read from the team W&B (RSS_TRIRL/disc_sweep);
--logs DIR reads one account's console logs instead.

Stage 1 (seed 0, 12 settings per method and task): once every setting of a method and task has a score, its top `confirm_top` settings
go to scripts/sweep/confirm.json (written when all method / task pairs are complete), for the confirmation runs (seeds 1, 2).
Stage 2: per method and task, the confirmed setting with the best mean score over seeds 0-2 wins (ties within --tie go to fewer
discriminator steps, the cheaper one); written to scripts/paper/disc_settings.json once all confirmation runs have scores.

    python scripts/sweep/score_sweep.py [--wandb RSS_TRIRL/disc_sweep | --logs logs] [--from-steps 75e6] [--dry]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = json.load(open(os.environ.get("SWEEP_GRID") or os.path.join(HERE, "grid.json")))   # SWEEP_GRID: test hook (disc_sweep.sh)
TASKS, ALGOS = ("pusht", "pizza", "balance"), ("airl", "trirl", "spirl")
RUN = re.compile(r"^sw_(pusht|pizza|balance)_(airl|trirl|spirl)_k(\d+)_lr([0-9.e+-]+?)(?:_s(\d+))?$")
CONSOLE = re.compile(r"^(sw_.+)_(\d+)\.console$")   # <run name>_<job id>.console
ROW = re.compile(r"│ (\S+)\s+│ (\S+)\s+│")


def parse(run_name):
    """-> (task, algo, k, lr string, seed) or None."""
    m = RUN.match(run_name or "")
    return (m.group(1), m.group(2), int(m.group(3)), m.group(4), int(m.group(5) or 0)) if m else None


def console_scores(path):
    """[(env step, eval/task_score)] in the order logged."""
    out, step = [], None
    for line in open(path, errors="ignore"):
        m = ROW.search(line)
        if not m:
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        if m.group(1) == "steps/nr_env_steps":
            step = v
        elif m.group(1) == "eval/task_score" and step is not None:
            out.append((step, v))
    return out


def console_runs(logs):
    """(task, algo, k, lr, seed) -> (source, [(step, score)]); per run the newest console (a rerun replaces a failed attempt)."""
    newest = {}
    for path in glob.glob(os.path.join(logs, "sw_*.console")):
        m = CONSOLE.match(os.path.basename(path))
        key = parse(m.group(1)) if m else None
        if key and (key not in newest or int(m.group(2)) > newest[key][0]):
            newest[key] = (int(m.group(2)), path)
    return {k: (p, console_scores(p)) for k, (_, p) in newest.items()}


def wandb_runs(path):
    """The same from W&B (entity/project); per run name the attempt with the most evaluations."""
    import wandb
    out = {}
    for r in wandb.Api(timeout=60).runs(path):
        key = parse(r.name)
        if not key:
            continue
        try:   # full scan without keys: scan_history(keys=...) fails on some finished runs ("Step column '_step' not found", 2026-11-29)
            ev = [(float(h["global_step"]), float(h["eval/task_score"])) for h in r.scan_history()
                  if h.get("eval/task_score") is not None and h.get("global_step") is not None]
        except Exception as e:   # a run with no logged history yet (starting, or a crashed attempt): no evaluations
            print(f"  (no history for {r.name} {r.id}: {type(e).__name__})")
            ev = []
        if key not in out or len(ev) > len(out[key][1]):
            out[key] = (r.url, ev)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wandb", default="RSS_TRIRL/disc_sweep", help="entity/project of the sweep runs")
    p.add_argument("--logs", default="", help="read the console logs in this folder instead of W&B")
    p.add_argument("--from-steps", type=float, default=75e6)
    p.add_argument("--tie", type=float, default=0.0)
    p.add_argument("--confirm-out", default=os.path.join(HERE, "confirm.json"))
    p.add_argument("--out", default=os.path.join(HERE, "..", "paper", "disc_settings.json"))
    p.add_argument("--dry", action="store_true", help="print only, write nothing")
    args = p.parse_args()

    runs = console_runs(args.logs) if args.logs else wandb_runs(args.wandb)
    score = {}   # (task, algo, k, lr, seed) -> (mean late score or None, n late evals, last step)
    for key, (_, ev) in runs.items():
        late = [v for s, v in ev if s >= args.from_steps]
        score[key] = (sum(late) / len(late) if late else None, len(late), ev[-1][0] if ev else 0.0)

    # stage 1: seed 0 over the full grid
    print(f"## Stage 1 (seed 0): mean eval/task_score from {args.from_steps / 1e6:.0f}M\n")
    print("| task | algo | disc steps | disc LR | score | evals | last step |")
    print("|---|---|---|---|---|---|---|")
    confirm, incomplete = defaultdict(dict), []
    for t in TASKS:
        for a in ALGOS:
            rows = []
            for lr in GRID["learning_rate_disc"]:
                for k in GRID["nr_disc_steps"][a]:
                    sc, n, last = score.get((t, a, k, lr, 0), (None, 0, 0.0))
                    rows.append((k, lr, sc, n, last))
            done = [r for r in rows if r[2] is not None]
            top = sorted(done, key=lambda r: (-r[2], r[0]))[:GRID["confirm_top"]]
            if len(done) == len(rows):
                confirm[t][a] = [{"nr_disc_steps": k, "learning_rate_disc": lr, "score_seed0": round(sc, 5)} for k, lr, sc, _, _ in top]
            else:
                incomplete.append(f"{t}/{a} ({len(done)}/{len(rows)})")
            for k, lr, sc, n, last in rows:
                mark = " **(top)**" if any(r[0] == k and r[1] == lr for r in top) else ""
                print(f"| {t} | {a} | {k} | {lr} | {'-' if sc is None else f'{sc:.4f}'}{mark} | {n} | {last / 1e6:.0f}M |")
    if incomplete:
        print(f"\nstage 1 not complete for: {', '.join(incomplete)}")
    elif not args.dry:
        json.dump(confirm, open(args.confirm_out, "w"), indent=1)
        print(f"\nwrote {args.confirm_out}: next python scripts/sweep/assign_sweep.py --confirm, then sweep_<name>.sh confirm")

    # stage 2: the confirmed settings, mean over seeds 0 + confirm_seeds
    if not os.path.exists(args.confirm_out):
        return
    chosen = json.load(open(args.confirm_out))
    seeds = [0] + GRID["confirm_seeds"]
    print(f"\n## Stage 2 (confirmation): mean over seeds {seeds}\n")
    print("| task | algo | disc steps | disc LR | " + " | ".join(f"seed {s}" for s in seeds) + " | mean |")
    print("|---|---|---|---|" + "---|" * (len(seeds) + 1))
    final, missing = defaultdict(dict), []
    for t in TASKS:
        for a in ALGOS:
            cand = []
            for s in chosen.get(t, {}).get(a, []):
                k, lr = int(s["nr_disc_steps"]), s["learning_rate_disc"]
                per = [score.get((t, a, k, lr, sd), (None,))[0] for sd in seeds]
                mean = sum(per) / len(per) if all(v is not None for v in per) else None
                cand.append((k, lr, per, mean))
            if cand and all(c[3] is not None for c in cand):
                top = max(c[3] for c in cand)
                k, lr, _, mean = min((c for c in cand if c[3] >= top - args.tie), key=lambda c: c[0])
                final[t][a] = {"nr_disc_steps": k, "learning_rate_disc": float(lr), "score": round(mean, 5)}
            else:
                missing.append(f"{t}/{a}")
            for k, lr, per, mean in cand:
                mark = " **(chosen)**" if final[t].get(a, {}).get("nr_disc_steps") == k and final[t][a]["learning_rate_disc"] == float(lr) else ""
                cells = " | ".join("-" if v is None else f"{v:.4f}" for v in per)
                print(f"| {t} | {a} | {k} | {lr} | {cells} | {'-' if mean is None else f'{mean:.4f}'}{mark} |")
    if missing:
        print(f"\nstage 2 not complete for: {', '.join(missing)}")
    elif not args.dry:
        json.dump(final, open(args.out, "w"), indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
