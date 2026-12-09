"""Visual SPIRL export package and frozen retraining (GPU): train a tiny visual run, then reload its checkpoint.

  train      a short SPIRL run, reward_type byol-visual with a file-backed backbone (--backbone, default dinov2_cls), camera on
  package    models/latest.model.zip holds visual/ (backbone copy, visual.json: backbone, width, camera, sha256 = the source's)
  reward     the reward of the reloaded checkpoint on a fixed probe set (the first --n-probe expert states), computed in two
             fresh processes: from the package's copy of the backbone and from the original file. Must be bit-identical (the
             reward after reloading is the reward the run trained with: same parameters, same backbone bytes, same code)
  retrain    a short frozen PPO retraining from the checkpoint (mode test, retraining): runs, logs visual/* metrics, and its
             backbone path points at the package's copy (run folder visual_package/)
  mismatch   the same retraining with another window size must stop with an error (the package's camera check)

  python scripts/visual/visual_export_check.py --out results/visual/visual_export_check \
      --backbone-path results/visual/dinov2/dinov2_vits14_224x112.npz
"""
import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def experiment(args, name, extra, mode="train"):
    rlx = Path(os.environ.get("RLX", REPO.parent / "RL-X"))
    batch = args.nr_envs * args.nr_steps
    cmd = [sys.executable, "-u", "experiment.py", "--algorithm.name=spirl.flax_full_jit",
           "--algorithm.data_path=../trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz",
           f"--algorithm.nr_steps={args.nr_steps}", f"--algorithm.total_timesteps={args.iterations * batch}",
           f"--algorithm.evaluation_and_save_frequency={args.iterations * batch}", "--algorithm.pretrain_env_steps=0",
           "--environment.name=pusht_mjx", f"--environment.nr_envs={args.nr_envs}", "--environment.seed=0", "--environment.impl=warp",
           f"--runner.mode={mode}", "--runner.track_console=True", "--runner.track_tb=False", "--runner.track_wandb=False",
           f"--runner.save_model={mode == 'train'}", f"--runner.project_name={args.out.name}", "--runner.exp_name=check", f"--runner.run_name={name}"] + extra
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{rlx}", "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "WANDB_MODE": "disabled"}
    log = args.out / f"{name}.console"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=REPO / "experiments", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    ok = rc == 0 and "Uncaught exception" not in text and "Traceback" not in text
    print(f"[{name}] exit {rc}, {'ok' if ok else 'FAILED'} ({log})", flush=True)
    return ok, text


PROBE = r'''
import json, sys
import numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, "{repo}/experiments/evaluation")
from ml_collections import config_dict
from plot_rewards import load_checkpoint
from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.environment import PushT
from trust_region_irl.algorithms.spirl.flax_full_jit.byol import BYOL
from trust_region_irl.algorithms.spirl.flax_full_jit.data_utils import prepare_expert_data
from trust_region_irl.visual import featurizers, feature_table
ckpt, cfg = load_checkpoint("{zip}")
algo = config_dict.ConfigDict(cfg)
algo.visual_backbone_path = "{backbone}"
jax.config.update("jax_default_matmul_precision", "bfloat16")   # as RL-X sets it for training
env = PushT(render=False, impl="warp", nr_envs={chunk}, camera={{**cam.DEFAULTS, "window_res": ({w}, {h})}})
fz = featurizers.make(algo, env)
disc = BYOL(input_indices=fz.input_indices)
data = prepare_expert_data("{repo}/trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz")
obs, act = jnp.asarray(data["states"][:{n}]), jnp.asarray(data["actions"][:{n}])
f = jax.jit(lambda o: feature_table.featurize_all(fz.fn, fz.chunk, o))(obs)
variables = jax.tree_util.tree_map(jnp.asarray, ckpt["corrected_reward"]["params"])
r = np.asarray(jax.jit(lambda v, x, a: disc.apply(v, x, a, method=disc._reward))(variables, f, act))
np.save("{out}", r)
print(json.dumps({{"n": int(r.size), "mean": float(r.mean()), "std": float(r.std()), "finite": bool(np.isfinite(r).all())}}))
'''


def probe(args, zip_path, backbone, out_npy):
    rlx = Path(os.environ.get("RLX", REPO.parent / "RL-X"))
    W, H = (int(v) for v in args.window.split(","))
    code = PROBE.format(repo=REPO, zip=zip_path, backbone=backbone, chunk=min(1024, args.nr_envs), w=W, h=H, n=args.n_probe, out=out_npy)
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{rlx}", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    line = [l for l in res.stdout.splitlines() if l.startswith("{")]
    if res.returncode or not line:
        print(res.stdout[-2000:], res.stderr[-3000:])
        raise SystemExit("probe failed")
    return json.loads(line[-1]), np.load(out_npy)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", default="dinov2_cls")
    p.add_argument("--backbone-path", type=Path, required=True)
    p.add_argument("--window", default="224,112")
    p.add_argument("--other-window", default="196,98")
    p.add_argument("--nr-envs", type=int, default=512)
    p.add_argument("--nr-steps", type=int, default=16)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--n-probe", type=int, default=2048)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    chunk = min(1024, args.nr_envs)
    visual = ["--algorithm.reward_type=byol-visual", f"--algorithm.visual_backbone={args.backbone}",
              f"--algorithm.visual_backbone_path={args.backbone_path.resolve()}", f"--algorithm.visual_chunk={chunk}",
              f"--algorithm.visual_next_capacity={4 * chunk}"]
    camera = ["--environment.camera=True", f"--environment.window_res={args.window}"]
    report = {}

    ok, _ = experiment(args, "train", visual + camera)
    run_dir = REPO / "experiments" / "runs" / args.out.name / "check" / "train"
    zip_path = run_dir / "models" / "latest.model.zip"
    report["train"] = ok
    if not ok:
        (args.out / "visual_export_check.json").write_text(json.dumps(report, indent=2))
        raise SystemExit("training failed")

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        meta = json.loads(z.read("visual/visual.json"))
    import hashlib
    src_sha = hashlib.sha256(args.backbone_path.read_bytes()).hexdigest()
    report["package"] = {"files": [n for n in names if n.startswith("visual/")], "meta": meta,
                         "sha256_matches_source": meta["files"]["visual_backbone_path"]["sha256"] == src_sha}
    print(f"[package] {report['package']['files']} | sha256 matches the source: {report['package']['sha256_matches_source']}")

    # reward from the package's copy vs from the original file, each in a fresh process
    unpack = args.out / "unpacked"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(unpack)
    s_pkg, r_pkg = probe(args, zip_path, unpack / "visual" / meta["files"]["visual_backbone_path"]["file"], args.out / "reward_package.npy")
    s_src, r_src = probe(args, zip_path, args.backbone_path.resolve(), args.out / "reward_source.npy")
    report["reward"] = {"package": s_pkg, "source": s_src, "bit_identical": bool(np.array_equal(r_pkg, r_src))}
    print(f"[reward] package {s_pkg} | source {s_src} | bit-identical {report['reward']['bit_identical']}")

    retrain = ["--algorithm.retraining=True", f"--runner.load_model={zip_path}"]
    ok, text = experiment(args, "retrain", retrain + camera, mode="test")
    kept = REPO / "experiments" / "runs" / args.out.name / "check" / "retrain" / "visual_package"
    used = [l for l in text.splitlines() if "Visual reward" in l or "visual/" in l][:4]
    report["retrain"] = {"ok": ok, "visual_lines": used, "package_copied": kept.exists() and any(kept.iterdir())}
    print(f"[retrain] ok {ok} | package copied to the run {report['retrain']['package_copied']} | {used[:2]}")

    ok, text = experiment(args, "mismatch", retrain + ["--environment.camera=True", f"--environment.window_res={args.other_window}"], mode="test")
    stopped = (not ok) and ("visual package" in text or "patch grid" in text)
    report["mismatch"] = {"stopped_with_error": stopped,
                          "message": next((l.strip() for l in text.splitlines() if "visual package" in l or "patch grid" in l), "")[:300]}
    print(f"[mismatch] stopped with the package error: {stopped} | {report['mismatch']['message'][:160]}")

    report["pass"] = bool(report["train"] and report["package"]["sha256_matches_source"] and report["reward"]["bit_identical"]
                          and report["reward"]["package"]["finite"] and report["retrain"]["ok"] and report["retrain"]["package_copied"]
                          and report["mismatch"]["stopped_with_error"])
    (args.out / "visual_export_check.json").write_text(json.dumps(report, indent=2))
    print(f"[done] {'PASS' if report['pass'] else 'CHECK'}")


if __name__ == "__main__":
    main()
