"""Final evaluation of one trained or retrained run, for every task (PushT, pizza, ball balancing) and every algorithm (SPIRL,
AIRL, TRIRL and their PPO retraining), with the results added to the run's own W&B entry. Called by scripts/slurm/train_job.sh
and retrain_job.sh at the end of every job, on the run's best and latest checkpoints.

The env is the run's: the env's default_config with the job's --environment.* overrides (ENV_ARGS), Warp backend; the policy
is the deterministic mean action, built by the checkpoint's own algorithm. Per task (eval_<task>.py):
    pusht_mjx        512 random T start poses (pose seeds 0-511), success as in training
    pusht_viperx     the same with the ViperX 300s (its own reachable-square start sampler; off-table pushes end as failures)
    pizza_dr_mjx     the one deterministic episode of the fixed pizza, full horizon (no wander cut)
    balance_fr3_mjx  512 fixed random episodes (PRNGKey(2026)), ball lost ends an episode as in training; per goal family

Outputs in <run_dir>/final_eval/<checkpoint>/ (summary.json, per-episode CSV, plots, videos). W&B (with --wandb-run-id, the
run is resumed): summary final_eval/<checkpoint>/<metric> (balance also final_eval/<checkpoint>/<family>/<metric>), a table
of the episodes, the plots and the videos.

    python final_eval.py --run-dir experiments/runs/<project>/<exp>/<run> --env-name pusht_mjx [--env-args="--environment.friction=0.05"]  (with "=": the value starts with --)
        [--checkpoints best,latest] [--wandb-run-id ID --wandb-project P --wandb-entity E] [--no-captions]  (PushT videos without captions)
"""
import argparse
from importlib import import_module
from pathlib import Path

from eval_common import find_checkpoint

EVALUATORS = {"pusht_mjx": "eval_pusht", "pizza_dr_mjx": "eval_pizza", "balance_fr3_mjx": "eval_balance",
              "pusht_viperx": "eval_pusht"}   # PushT with the ViperX 300s: the PushT evaluation on its env


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="Run folder with models/ (training or <run>_ppo_retraining)")
    p.add_argument("--env-name", required=True, choices=list(EVALUATORS))
    p.add_argument("--env-args", default="", help="The job's ENV_ARGS (--environment.key=value ...), so the eval env is the run's")
    p.add_argument("--checkpoints", default="best,latest", help="Comma-separated checkpoint names in models/ (best, latest, step_0400M, ...)")
    p.add_argument("--wandb-run-id", default="")
    p.add_argument("--wandb-project", default="")
    p.add_argument("--wandb-entity", default="trirl")
    p.add_argument("--no-captions", action="store_true", help="PushT: videos without the error/status caption (clean RGB)")
    args = p.parse_args()
    evaluate = import_module(EVALUATORS[args.env_name]).evaluate
    if args.env_name == "pusht_viperx":
        from functools import partial
        evaluate = partial(evaluate, env_name="pusht_viperx")
    if args.no_captions:
        if EVALUATORS[args.env_name] != "eval_pusht":
            p.error("--no-captions is only for PushT")
        from functools import partial
        evaluate = partial(evaluate, captions=False)

    run = None
    if args.wandb_run_id:
        import wandb
        run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, id=args.wandb_run_id, resume="allow")

    for name in args.checkpoints.split(","):
        checkpoint = find_checkpoint(args.run_dir / "models", name)
        if checkpoint is None:
            print(f"[final_eval] no {name} checkpoint in {args.run_dir / 'models'}, skipped")
            continue
        summary, rows, images, videos = evaluate(checkpoint, args.env_args, args.run_dir / "final_eval" / name)
        scalars = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        for fam, stats in summary.get("families", {}).items():
            scalars.update({f"{fam}/{k}": v for k, v in stats.items() if isinstance(v, (int, float))})
        print(f"[final_eval] {args.env_name} {name}: " + " | ".join(f"{k} {v:.4g}" for k, v in scalars.items() if "/" not in k), flush=True)
        if run is not None:
            import wandb
            for key, value in scalars.items():
                run.summary[f"final_eval/{name}/{key}"] = value
            media = {f"final_eval/{name}/episodes": wandb.Table(columns=list(rows[0].keys()), data=[list(r.values()) for r in rows])}
            media.update({f"final_eval/{name}/{Path(im).stem}": wandb.Image(str(im)) for im in images})
            media.update({f"final_eval/{name}/video_{Path(v).stem}": wandb.Video(str(v), format="mp4") for v in videos})
            run.log(media)
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
