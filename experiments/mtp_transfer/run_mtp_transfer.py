"""MTP on PushT with the learned rewards of AIRL, TRIRL and SPIRL as its cost (mtp_runner.py, rewards.py), and the baseline:
MTP with its original hand-designed cost (30 |pos err| + 3 |orient err| + 0.005 ee-T distance, terminal x10), from the same poses.

The training runs are read from RUNS_DIR (the layout of the paper runs; --fetch-from-wandb downloads missing ones):
    RUNS_DIR/pusht_<algo>/<algo>_pusht_s<k>/models/<checkpoint>.model[.zip]     algo = airl | trirl | spirl
Every training run is rolled out from the same start poses, one pose per entry of --seeds (pose i is drawn from, and its
controller seeded with, seeds[i]; see poses.py).

Outputs in OUTPUT_DIR:
    evaluation_info.json                         the settings of this evaluation
    initial_poses.csv, t_config.npy              the start poses
    <algo>/<run>/mtp_results.csv                 per pose: final errors, IoU, success, status, steps
    <algo>/<run>/videos/pose_<k>.mp4             per pose: the MTP rollout (--videos true)
    summary.csv                                  per run: success rate, mean final errors, mean IoU
    summary_by_algorithm.csv                     per algorithm: mean and std of the per-run success rates
    wandb_runs.txt                               <run name> <W&B run id> of every W&B run written (--wandb-project)

--run-suffix S (e.g. _k3, a variant of the paper runs): the runs RUNS_DIR/pusht_<algo>S/<algo>_pusht_s<k>S/ instead, W&B group
pusht_mtp_<algo>S, name <algo>_pusht_s<k>S_mtp.
--experiment E (e.g. single_position): the runs are in RUNS_DIR/E/<algo>_pusht_s<k>S/ instead of RUNS_DIR/pusht_<algo>S/.
--wandb-group G: the W&B group of the MTP runs instead of pusht_mtp_<algo>S.

W&B (--wandb-project): one run per reward, entity --wandb-entity, group pusht_mtp_<algo>, name <algo>_pusht_s<k>_mtp (the
paper's convention: <algo>_pusht_s<k> trained the reward, as <algo>_pusht_s<k>_retrain / _transfer); the baseline is one run,
group pusht_mtp_baseline, name baseline_pusht_mtp (results in OUTPUT_DIR/baseline/baseline_pusht/). Each run: summary
mtp/<metric>, a table of the episodes (mtp/episodes), one video per pose (mtp/video_pose_<k>) and mtp_results.csv.

    python run_mtp_transfer.py --seeds 0 1 2 3 4 5 6 7 8 9 --success-threshold 0.05 [--algorithms airl trirl spirl baseline]
        [--checkpoint latest] [--training-seeds 0 1 2 3 4] [--parallel-mtp true] [--success-mode AND] [--videos true]
        [--fetch-from-wandb true --wandb-project RSS_abstract_experiment --wandb-entity RSS_TRIRL]
"""
import os

# GLFW renders offscreen through the desktop session; EGL is for headless machines (the cluster). Set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") else "egl")

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import mtp_runner
from fetch_checkpoints import experiment_folder, fetch_checkpoints
from poses import poses_from_seeds
from mtp_runner import run_mtp
from rewards import ALGORITHMS, load_reward
from success import SUCCESS_MODES, describe

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = EXPERIMENTS_DIR / "runs" / "RSS_abstract_experiment"
DEFAULT_OUTPUT_DIR = EXPERIMENTS_DIR / "mtp_transfer_results"
BASELINE = "baseline"                 # MTP with its original cost: no checkpoint, one run
BASELINE_RUN = "baseline_pusht"       # its run name (W&B: baseline_pusht_mtp, group pusht_mtp_baseline)
BASELINE_COST = "MTP original cost: 30 |pos err| + 3 |orient err| + 0.005 ee-T distance (terminal x10)"
CHOICES = ALGORITHMS + (BASELINE,)
MTP_SETTINGS = ("NUM_SAMPLES", "NUM_RANDOMIZATIONS", "PLANNING_FREQUENCY", "PLANNING_HORIZON", "SIM_STEPS_PER_CONTROL_STEP",
                "MAX_SPEED", "SIGMA", "ALPHA", "TEMPERATURE", "NUM_ELITES", "KEEP_ELITES", "BETA", "MAX_STEP", "EE_GOAL_POS")


def wandb_group(algorithm, robot="fr3", suffix=""):
    return f"{'pusht' if robot == 'fr3' else 'pusht_viperx'}_mtp_{algorithm}{suffix}"


def wandb_run_name(run_name, robot="fr3"):
    return f"{run_name}_mtp" if robot == "fr3" else f"{run_name}_mtp_viperx"


def find_runs(runs_dir, algorithm, checkpoint, training_seeds=None, suffix="", experiment=""):
    """[(run_name, checkpoint_path)] of the PushT training runs of an algorithm, sorted by training seed
    (suffix: the runs pusht_<algo><suffix>/<algo>_pusht_s<k><suffix>, e.g. _k3; experiment: their folder, if not pusht_<algo><suffix>)."""
    experiment_dir = Path(runs_dir) / experiment_folder(algorithm, suffix, experiment)
    runs = []
    for run_dir in sorted(experiment_dir.glob(f"{algorithm}_pusht_s*")) if experiment_dir.is_dir() else []:
        match = re.fullmatch(rf"{algorithm}_pusht_s(\d+){re.escape(suffix)}", run_dir.name)
        if not match or (training_seeds is not None and match.group(1) not in training_seeds):
            continue
        for name in (f"{checkpoint}.model.zip", f"{checkpoint}.model"):   # SPIRL: *.model.zip, AIRL / TRIRL: *.model
            if (run_dir / "models" / name).is_file():
                runs.append((int(match.group(1)), run_dir.name, run_dir / "models" / name))
                break
        else:
            print(f"WARNING: {run_dir.name} has no models/{checkpoint}.model[.zip], skipped")
    return [(name, path) for _, name, path in sorted(runs)]


def summarise(results):
    return {"poses": len(results),
            "success_rate": float(np.mean([r["success"] for r in results])),
            "mean_pos_err": float(np.mean([r["pos_err"] for r in results])),
            "mean_orient_err": float(np.mean([r["orient_err"] for r in results])),
            "mean_iou": float(np.mean([r["iou"] for r in results])),
            "mean_steps_success": float(np.mean([r["steps"] for r in results if r["success"]])) if any(r["success"] for r in results) else float("nan")}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def log_to_wandb(run, results, summary, run_dir):
    """Summary mtp/<metric>, the episode table, one video per pose and mtp_results.csv, into the W&B run."""
    import wandb
    for key, value in summary.items():
        run.summary[f"mtp/{key}"] = value
    columns = [c for c in results[0] if c != "video"]
    media = {"mtp/episodes": wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in results])}
    for r in results:
        if r.get("video") and Path(r["video"]).is_file():
            media[f"mtp/video_pose_{r['pose']}"] = wandb.Video(r["video"], format="mp4")
    run.log(media)
    run.save(str(run_dir / "mtp_results.csv"), base_path=str(run_dir), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=str, nargs="+", required=True,
                        help="Seeds of the start poses, one pose per seed (e.g. --seeds 0 1 2); pose i's MTP controller uses seeds[i]")
    parser.add_argument("--success-threshold", type=float, required=True, help="Success threshold (see --success-mode)")
    parser.add_argument("--success-mode", type=str, default="AND", choices=list(SUCCESS_MODES),
                        help="AND: pos_err < thr and ort_err < thr; SUM: pos_err + ort_err < thr (the IoU is only recorded)")
    parser.add_argument("--algorithms", type=str, nargs="+", default=list(CHOICES), choices=list(CHOICES),
                        help="Algorithms whose rewards are used as the MTP cost; baseline: MTP's original cost")
    parser.add_argument("--checkpoint", type=str, default="latest", help="Checkpoint of each run: latest | best")
    parser.add_argument("--training-seeds", type=str, nargs="+", default=None,
                        help="Only these training runs (<algo>_pusht_s<k>, k as given); default: every run found")
    parser.add_argument("--run-suffix", type=str, default="",
                        help="Variant runs: pusht_<algo>SUFFIX/<algo>_pusht_s<k>SUFFIX (e.g. _k3); W&B group pusht_mtp_<algo>SUFFIX")
    parser.add_argument("--experiment", type=str, default="",
                        help="Folder of the training runs under --runs-dir (default pusht_<algo>SUFFIX), e.g. single_position")
    parser.add_argument("--wandb-group", type=str, default="", help="W&B group of the MTP runs (default pusht_mtp_<algo>SUFFIX)")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="Folder holding pusht_<algo>/<algo>_pusht_s<k>/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Path to the output directory")
    parser.add_argument("--parallel-mtp", type=str, default="true", choices=["true", "false"],
                        help="Roll the poses of a run out in parallel (batched planner calls) instead of one by one")
    parser.add_argument("--batch-size", type=int, default=10, help="Poses per batched planner call with --parallel-mtp true")
    parser.add_argument("--videos", type=str, default="true", choices=["true", "false"], help="One video per MTP rollout")
    parser.add_argument("--robot", type=str, default="fr3", choices=["fr3", "viperx"],
                        help="fr3: PushT (pusht_mjx) | viperx: pusht_viperx (ViperX 300s; its own start-pose sampler)")
    parser.add_argument("--fetch-from-wandb", type=str, default="false", choices=["true", "false"],
                        help="Download the checkpoints of --training-seeds missing in --runs-dir from W&B --wandb-entity/--wandb-project")
    parser.add_argument("--wandb-project", type=str, default="", help="Log every reward's MTP results as a W&B run here (empty: no W&B)")
    parser.add_argument("--wandb-entity", type=str, default=os.environ.get("WANDB_ENTITY", "RSS_TRIRL"), help="W&B entity (team)")
    parser.add_argument("--source-wandb-project", type=str, default="",
                        help="W&B project of the training runs, for --fetch-from-wandb (default: --wandb-project)")
    args = parser.parse_args()
    parallel = args.parallel_mtp == "true"
    seeds = [str(s) for s in args.seeds]

    if args.fetch_from_wandb == "true":
        source_project = args.source_wandb_project or args.wandb_project
        if args.training_seeds is None or not source_project:
            raise ValueError("--fetch-from-wandb needs --training-seeds and --source-wandb-project (or --wandb-project)")
        for algo in args.algorithms:
            if algo != BASELINE:
                fetch_checkpoints(args.runs_dir, algo, args.training_seeds, args.checkpoint, args.wandb_entity, source_project,
                                  suffix=args.run_suffix, experiment=args.experiment)

    runs = {algo: [(BASELINE_RUN, None)] if algo == BASELINE else find_runs(args.runs_dir, algo, args.checkpoint, args.training_seeds, args.run_suffix, args.experiment)
            for algo in args.algorithms}
    for algo, algo_runs in runs.items():
        print(f"{algo.upper()}: {len(algo_runs)} runs: {', '.join(name for name, _ in algo_runs) or 'none'}")
    if not any(runs.values()):
        raise FileNotFoundError(f"No {args.checkpoint} checkpoints of {args.algorithms} under {args.runs_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    info = {"runs_dir": str(args.runs_dir), "run_suffix": args.run_suffix, "experiment": args.experiment, "algorithms": args.algorithms, "checkpoint": args.checkpoint,
            "training_runs": {a: [n for n, _ in r] for a, r in runs.items()}, "poses_seeds": seeds,
            "success_threshold": args.success_threshold, "success_mode": args.success_mode, "parallel_mtp": parallel, "robot": args.robot,
            "mtp": {name.lower(): getattr(mtp_runner, name) for name in MTP_SETTINGS}}
    with open(args.output_dir / "evaluation_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"SUCCESS: {describe(args.success_mode, args.success_threshold)}")

    t_config = poses_from_seeds(seeds, args.output_dir, args.robot)
    print(f"{len(t_config)} start poses from seeds {seeds} -> {args.output_dir / 't_config.npy'}")

    summary = []
    for algo, algo_runs in runs.items():
        for run_name, checkpoint in algo_runs:
            run_dir = args.output_dir / algo / run_name
            baseline = checkpoint is None
            cost = BASELINE_COST if baseline else load_reward(checkpoint, algo).description
            checkpoint_name = "-" if baseline else checkpoint.name
            wandb_run = None
            if args.wandb_project:
                import wandb
                wandb_run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, group=args.wandb_group or wandb_group(algo, args.robot, "" if algo == BASELINE else args.run_suffix),
                                       name=wandb_run_name(run_name, args.robot), job_type="mtp", dir=str(args.output_dir),
                                       config={**info, "algorithm": algo, "source_run": "-" if baseline else run_name,
                                               "checkpoint_file": checkpoint_name, "cost": cost})
                with open(args.output_dir / "wandb_runs.txt", "a") as f:
                    f.write(f"{wandb_run_name(run_name, args.robot)} {wandb_run.id}\n")
            print(f"RUNNING MTP WITH {'ITS ORIGINAL COST (BASELINE)' if baseline else f'THE {algo.upper()} REWARD OF {run_name} ({checkpoint_name})'}"
                  f" FROM {len(t_config)} POSES{' IN PARALLEL' if parallel else ''}")
            results = run_mtp(t_config, checkpoint_path=checkpoint, seeds=seeds, success_threshold=args.success_threshold,
                              output_dir=run_dir, algorithm=None if baseline else algo, parallel=parallel,
                              batch_size=args.batch_size, success_mode=args.success_mode, videos=args.videos == "true",
                              video_title="MTP original cost (baseline)" if baseline else f"{algo.upper()} reward of {run_name}",
                              robot=args.robot)
            run_summary = summarise(results)
            summary.append({"algorithm": algo, "run": run_name, "checkpoint": checkpoint_name, **run_summary})
            write_csv(args.output_dir / "summary.csv", summary)   # after every run, so a crash keeps what is done
            if wandb_run is not None:
                log_to_wandb(wandb_run, results, run_summary, run_dir)
                wandb_run.finish()

    by_algorithm = []
    for algo in args.algorithms:
        rates = [row["success_rate"] for row in summary if row["algorithm"] == algo]
        if rates:
            by_algorithm.append({"algorithm": algo, "runs": len(rates), "mean_success_rate": float(np.mean(rates)),
                                 "std_success_rate": float(np.std(rates)), "min_success_rate": float(np.min(rates)),
                                 "max_success_rate": float(np.max(rates))})
    write_csv(args.output_dir / "summary_by_algorithm.csv", by_algorithm)
    for row in by_algorithm:
        print(f"[mtp] {row['algorithm'].upper()}: MTP success {100 * row['mean_success_rate']:.1f}% "
              f"+- {100 * row['std_success_rate']:.1f} over {row['runs']} runs")


if __name__ == "__main__":
    main()
