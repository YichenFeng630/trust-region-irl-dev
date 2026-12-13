"""Download the PushT training checkpoints from W&B into the local run layout, when they are not on disk already.

The paper's PushT training runs ran in one account (docs/team_launch.md), and the accounts cannot read each other's files,
but every run uploads its latest and best models to W&B (SPIRL: <name>.model.zip, AIRL / TRIRL: <name>.model). They are
saved where the training would have written them:
    RUNS_DIR/pusht_<algo>/<algo>_pusht_s<k>/models/<checkpoint>.model[.zip]
(suffix, e.g. _k3: the variant runs pusht_<algo><suffix>/<algo>_pusht_s<k><suffix>; experiment: another folder than pusht_<algo><suffix>,
e.g. single_position for RUNS_DIR/single_position/<algo>_pusht_s<k>)
"""
from pathlib import Path

MODEL_FILE_NAMES = ("{checkpoint}.model.zip", "{checkpoint}.model")   # SPIRL, AIRL / TRIRL


def experiment_folder(algorithm, suffix="", experiment=""):
    return experiment or f"pusht_{algorithm}{suffix}"


def local_checkpoint(runs_dir, algorithm, run_name, checkpoint, suffix="", experiment=""):
    models = Path(runs_dir) / experiment_folder(algorithm, suffix, experiment) / run_name / "models"
    for pattern in MODEL_FILE_NAMES:
        path = models / pattern.format(checkpoint=checkpoint)
        if path.is_file():
            return path
    return None


def fetch_checkpoints(runs_dir, algorithm, training_seeds, checkpoint, entity, project, suffix="", experiment=""):
    """Make sure RUNS_DIR holds <checkpoint> of every <algorithm>_pusht_s<k>; download the missing ones from W&B
    entity/project (the finished run of that name; the newest if there are several). Returns {run_name: path}."""
    import wandb
    api = wandb.Api(timeout=120)
    found = {}
    for k in training_seeds:
        run_name = f"{algorithm}_pusht_s{k}{suffix}"
        path = local_checkpoint(runs_dir, algorithm, run_name, checkpoint, suffix, experiment)
        if path is not None:
            print(f"{run_name}: {path.name} already on disk")
            found[run_name] = path
            continue
        names = {pattern.format(checkpoint=checkpoint) for pattern in MODEL_FILE_NAMES}
        candidates = []
        for run in api.runs(f"{entity}/{project}", filters={"display_name": run_name}):
            if run.state != "finished":
                continue
            files = [f for f in run.files() if f.name in names]
            if files:
                candidates.append((run.created_at, run, files[0]))
        if not candidates:
            raise FileNotFoundError(f"no finished W&B run {entity}/{project}/{run_name} with {' or '.join(sorted(names))}")
        _, run, file = max(candidates, key=lambda c: c[0])
        models = Path(runs_dir) / experiment_folder(algorithm, suffix, experiment) / run_name / "models"
        file.download(root=str(models), replace=True)
        path = models / file.name
        if path.stat().st_size != file.size:
            raise IOError(f"{path}: downloaded {path.stat().st_size} bytes, W&B lists {file.size}")
        print(f"{run_name}: downloaded {file.name} ({file.size / 1e6:.1f} MB) from W&B run {run.id}")
        found[run_name] = path
    return found
