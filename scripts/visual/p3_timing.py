"""P3 whole-iteration timing (GPU): visual SPIRL and visual frozen retraining at the paper's scale, per backbone, against the
state version on the same GPU; the measured price per 1e8 env steps replaces the plan's estimates.

For each --configs entry (state, or a visual backbone), one SPIRL run of --pretrain pretraining + --iterations IRL iterations
(4096 envs x 128 steps each), then a frozen PPO retraining of --iterations iterations from its checkpoint. From the console:
time/sps of every iteration (the first two dropped: compilation, warm-up), the median per phase (pretraining, IRL, retraining);
peak GPU memory from nvidia-smi every 2 s; hours per 1e8 env steps; the protocol's bill (200M pretraining + 400M IRL; 400M
retraining) per run. No W&B (WANDB_MODE disabled).

  configs: state | <backbone>:<backbone file>[:<pca file>], e.g. dinov2_pool:results/visual/dinov2/dinov2_vits14_224x112.npz
  sbatch --qos=debug --gres=gpu:rtx3090:1 -c 4 --mem=40G -t 04:00:00 scripts/slurm/run_job.sh scripts/visual/p3_timing.py \
      --out results/visual/p3_timing --configs state,ae_cnn:results/visual/backbone_screen/backbones_224x112/ae_cnn.msgpack
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = {"pretrain": 200e6, "irl": 400e6, "retrain": 400e6}


class GpuPeak:
    def __init__(self):
        self.peak, self.stop = 0, False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            if out.returncode == 0:
                self.peak = max(self.peak, int(out.stdout.split()[0]))
            time.sleep(2)


def run(args, name, extra, mode, log):
    rlx = Path(os.environ.get("RLX", REPO.parent / "RL-X"))
    batch = args.nr_envs * args.nr_steps
    cmd = [sys.executable, "-u", "experiment.py", "--algorithm.name=spirl.flax_full_jit",
           "--algorithm.data_path=../trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz",
           f"--algorithm.nr_steps={args.nr_steps}", f"--algorithm.total_timesteps={args.iterations * batch}",
           f"--algorithm.evaluation_and_save_frequency={args.iterations * batch}",
           "--environment.name=pusht_mjx", f"--environment.nr_envs={args.nr_envs}", "--environment.seed=0", "--environment.impl=warp",
           f"--runner.mode={mode}", "--runner.track_console=True", "--runner.track_tb=False", "--runner.track_wandb=False",
           f"--runner.save_model={mode == 'train'}", f"--runner.project_name={args.out.name}", "--runner.exp_name=p3",
           f"--runner.run_name={name}"] + extra
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{rlx}", "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "WANDB_MODE": "disabled"}
    gpu = GpuPeak()
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=REPO / "experiments", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    gpu.stop = True
    text = log.read_text(errors="replace")
    ok = rc == 0 and "Uncaught exception" not in text and "Traceback" not in text
    return ok, text, time.time() - t0, gpu.peak


def sps_series(text):
    """time/sps of every logged iteration in order, with its phase: one console table per iteration (ends with a "└" line);
    pretraining tables carry steps/nr_pretrain_env_steps."""
    out, block = [], []
    for line in text.splitlines():
        block.append(line)
        if "└" in line:
            joined = "\n".join(block)
            m = re.search(r"time/sps\s*│\s*([0-9.e+]+)", joined)
            if m:
                out.append(("pretrain" if "steps/nr_pretrain_env_steps" in joined else "irl", float(m.group(1))))
            block = []
    return out


def summary(series, phase):
    v = [s for p, s in series if p == phase][2:]   # the first two: compilation and warm-up
    return {"n": len(v), "median_sps": float(np.median(v)) if v else None,
            "hours_per_1e8": 1e8 / float(np.median(v)) / 3600 if v else None}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--window", default="224,112")
    p.add_argument("--nr-envs", type=int, default=4096)
    p.add_argument("--nr-steps", type=int, default=128)
    p.add_argument("--pretrain", type=int, default=6)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--retrain", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extra", default="", help="extra arguments for the visual runs, e.g. --algorithm.visual_feature_dtype=bfloat16")
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.nr_envs * args.nr_steps
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    report = {"gpu": gpu, "args": {k: str(v) for k, v in vars(args).items()}, "configs": {}}
    for spec in args.configs.split(","):
        parts = spec.split(":")
        name = parts[0]
        if name == "state":
            extra, env_extra = ["--algorithm.reward_type=byol-embodiment-free"], []
        else:
            extra = ["--algorithm.reward_type=byol-visual", f"--algorithm.visual_backbone={name}"]
            if len(parts) > 1:
                extra.append(f"--algorithm.visual_backbone_path={(REPO / parts[1]).resolve() if not os.path.isabs(parts[1]) else parts[1]}")
            if len(parts) > 2:
                extra.append(f"--algorithm.visual_pca_path={(REPO / parts[2]).resolve() if not os.path.isabs(parts[2]) else parts[2]}")
            env_extra = ["--environment.camera=True", f"--environment.window_res={args.window}"]
            extra += args.extra.split()
        r = {}
        ok, text, wall, peak = run(args, f"spirl_{name}", extra + [f"--algorithm.pretrain_env_steps={args.pretrain * batch}"] + env_extra,
                                   "train", args.out / f"spirl_{name}.console")
        series = sps_series(text)
        r["spirl"] = {"ok": ok, "wall_s": wall, "gpu_peak_MiB": peak, "pretrain": summary(series, "pretrain"), "irl": summary(series, "irl")}
        print(f"[{name}] SPIRL ok {ok} | pretrain {r['spirl']['pretrain']} | IRL {r['spirl']['irl']} | peak {peak} MiB | wall {wall / 60:.1f} min", flush=True)
        if ok and args.retrain:
            ckpt = REPO / "experiments" / "runs" / args.out.name / "p3" / f"spirl_{name}" / "models" / "latest.model.zip"
            ok2, text2, wall2, peak2 = run(args, f"retrain_{name}", ["--algorithm.retraining=True", f"--runner.load_model={ckpt}"] + env_extra,
                                           "test", args.out / f"retrain_{name}.console")
            r["retrain"] = {"ok": ok2, "wall_s": wall2, "gpu_peak_MiB": peak2, **summary(sps_series(text2), "irl")}
            print(f"[{name}] retrain ok {ok2} | {r['retrain']} ", flush=True)
        h = lambda d: d.get("hours_per_1e8") if d else None
        if h(r["spirl"]["irl"]) and h(r["spirl"]["pretrain"]):
            r["bill_hours"] = {"spirl_run": (PROTOCOL["pretrain"] * h(r["spirl"]["pretrain"]) + PROTOCOL["irl"] * h(r["spirl"]["irl"])) / 1e8}
            if "retrain" in r and h(r["retrain"]):
                r["bill_hours"]["retrain_run"] = PROTOCOL["retrain"] * h(r["retrain"]) / 1e8
        report["configs"][name] = r
        (args.out / "p3_timing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v.get("bill_hours") for k, v in report["configs"].items()}), flush=True)


if __name__ == "__main__":
    main()
