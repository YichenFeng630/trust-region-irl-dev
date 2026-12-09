"""Feature table in SPIRL (reward_type byol-visual): short PushT runs of the same tiny configuration, compared leaf by leaf.

  old_state       the code before the change (--old-repo: e.g. `git archive HEAD`), reward_type byol-embodiment-free
  new_state       this code, byol-embodiment-free                 -> must equal old_state bit for bit (switch off = unchanged)
  visual_identity this code, byol-visual with the identity featurizer (the observation; the discriminator keeps the state
                  version's input indices) -> must equal new_state bit for bit: the feature table (next states at episode
                  ends, the last step), the expert features and every discriminator input site carry the same numbers
  visual_pool     this code, byol-visual with a rendered window and the 8x8 average-pool test backbone, camera on: a smoke
                  test (runs, finite losses, the visual/* metrics logged, checkpoint written)

Each run: pretraining and IRL iterations as set by the arguments (default 2 + 4, evaluation and save every 2), seed 0, no
W&B. Compared: every array of models/latest.model.zip (policy, critic, discriminator, corrected reward) and theta_matrix.npy.

  python scripts/visual/spirl_visual_check.py --out results/visual/spirl_visual_check --old-repo /tmp/trirl_old
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "evaluation"))


def run(name, repo, out, args, algo_args, env_args):
    rlx = Path(os.environ.get("RLX", REPO.parent / "RL-X"))
    batch = args.nr_envs * args.nr_steps
    cmd = [sys.executable, "-u", "experiment.py", "--algorithm.name=spirl.flax_full_jit",
           "--algorithm.data_path=../trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz",
           f"--algorithm.nr_steps={args.nr_steps}", f"--algorithm.total_timesteps={args.iterations * batch}",
           f"--algorithm.evaluation_and_save_frequency={2 * batch}", f"--algorithm.pretrain_env_steps={args.pretrain * batch}",
           "--environment.name=pusht_mjx", f"--environment.nr_envs={args.nr_envs}", "--environment.seed=0", "--environment.impl=warp",
           "--runner.mode=train", "--runner.track_console=True", "--runner.track_tb=False", "--runner.track_wandb=False",
           "--runner.save_model=True", f"--runner.project_name={out.name}", "--runner.exp_name=check", f"--runner.run_name={name}"] \
        + algo_args + env_args
    env = {**os.environ, "PYTHONPATH": f"{repo}:{rlx}", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    log = out / f"{name}.console"
    print(f"[run] {name}: {' '.join(algo_args + env_args)}", flush=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=repo / "experiments", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    failed = rc != 0 or "Uncaught exception" in text or "Traceback" in text
    run_dir = repo / "experiments" / "runs" / out.name / "check" / name
    print(f"[run] {name}: exit {rc}{', FAILED (see ' + str(log) + ')' if failed else ''}", flush=True)
    return run_dir, failed, text


def leaves(tree, prefix=""):
    if isinstance(tree, dict):
        out = {}
        for k, v in tree.items():
            out.update(leaves(v, f"{prefix}/{k}"))
        return out
    return {prefix: np.asarray(tree)} if hasattr(tree, "shape") else {}


def compare(a_dir, b_dir):
    from plot_rewards import load_checkpoint
    a, _ = load_checkpoint(a_dir / "models" / "latest.model.zip")
    b, _ = load_checkpoint(b_dir / "models" / "latest.model.zip")
    la, lb = leaves(a), leaves(b)
    common = sorted(set(la) & set(lb))
    diffs = {k: float(np.max(np.abs(la[k].astype(np.float64) - lb[k].astype(np.float64)))) if la[k].shape == lb[k].shape else float("inf")
             for k in common}
    ta, tb = np.load(a_dir / "models" / "theta_matrix.npy"), np.load(b_dir / "models" / "theta_matrix.npy")
    return {"arrays": len(common), "only_in_a": sorted(set(la) - set(lb)), "only_in_b": sorted(set(lb) - set(la)),
            "identical_arrays": sum(1 for k in common if np.array_equal(la[k], lb[k])),
            "max_abs_diff": max(diffs.values()) if diffs else None,
            "largest": sorted(diffs.items(), key=lambda kv: -kv[1])[:5],
            "theta_matrix_identical": bool(ta.shape == tb.shape and np.array_equal(ta, tb))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--old-repo", type=Path, default=None, help="the code before the change (skip old_state if not given)")
    p.add_argument("--runs", default="old_state,new_state,visual_identity,visual_pool")
    p.add_argument("--nr-envs", type=int, default=512)
    p.add_argument("--nr-steps", type=int, default=16)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--pretrain", type=int, default=2)
    p.add_argument("--window", default="224,112")
    p.add_argument("--extra", default="", help="extra arguments for the visual runs, e.g. --algorithm.visual_feature_dtype=bfloat16")
    p.add_argument("--reuse", default="", help="runs to take from an earlier invocation (same --out) instead of running again")
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    chunk = min(1024, args.nr_envs)
    state = ["--algorithm.reward_type=byol-embodiment-free"]
    configs = {
        "old_state": (args.old_repo, state, []),
        "new_state": (REPO, state, []),
        "visual_identity": (REPO, ["--algorithm.reward_type=byol-visual", "--algorithm.visual_backbone=identity",
                                   f"--algorithm.visual_chunk={chunk}", f"--algorithm.visual_next_capacity={4 * chunk}"], []),
        "visual_pool": (REPO, ["--algorithm.reward_type=byol-visual", "--algorithm.visual_backbone=pool",
                               f"--algorithm.visual_chunk={chunk}", f"--algorithm.visual_next_capacity={4 * chunk}"],
                        ["--environment.camera=True", f"--environment.window_res={args.window}"]),
    }
    report, dirs = {"args": {k: str(v) for k, v in vars(args).items()}}, {}
    reuse = [r for r in args.reuse.split(",") if r]
    for name in reuse:
        repo = configs[name][0]
        dirs[name] = Path(repo).resolve() / "experiments" / "runs" / args.out.name / "check" / name
        report[name] = {"failed": not (dirs[name] / "models" / "latest.model.zip").exists(), "run_dir": str(dirs[name]), "reused": True}
        print(f"[run] {name}: reused {dirs[name]}")
    for name in [r for r in args.runs.split(",") if r and r not in reuse]:
        repo, algo_args, env_args = configs[name]
        if name.startswith("visual") and args.extra:
            algo_args = algo_args + args.extra.split()
        if repo is None:
            print(f"[run] {name}: skipped (no --old-repo)")
            continue
        run_dir, failed, text = run(name, Path(repo).resolve(), args.out, args, algo_args, env_args)
        dirs[name] = run_dir
        report[name] = {"failed": failed, "run_dir": str(run_dir),
                        "visual_lines": [l for l in text.splitlines() if "visual/" in l or "Visual reward" in l][:6],
                        "nan_in_console": bool(re.search(r"\bnan\b", text, re.IGNORECASE))}
    for a, b in (("old_state", "new_state"), ("new_state", "visual_identity")):
        if a in dirs and b in dirs and not report[a]["failed"] and not report[b]["failed"]:
            report[f"{a}_vs_{b}"] = r = compare(dirs[a], dirs[b])
            print(f"[compare] {a} vs {b}: {r['identical_arrays']}/{r['arrays']} arrays identical, max diff {r['max_abs_diff']:.3e}, "
                  f"theta matrix identical {r['theta_matrix_identical']}" + (f", largest {r['largest'][:3]}" if r["max_abs_diff"] else ""), flush=True)
    if "visual_pool" in report:
        print(f"[smoke] visual_pool: failed {report['visual_pool']['failed']}, NaN in console {report['visual_pool']['nan_in_console']}; "
              + " | ".join(report["visual_pool"]["visual_lines"][:3]), flush=True)
    (args.out / "spirl_visual_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
