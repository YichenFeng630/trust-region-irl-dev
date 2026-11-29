# Running the paper experiments (team of four)

Everything for the RSS paper runs on the cluster in four accounts: Santhosh (3 GPUs), Mohammed (3), Yichen (3) and
Anish (10). Each person runs one script; it knows which jobs belong to whom. Protocol, settings and
the decision log: `docs/paper_experiments.md`.

| Step | What | Jobs | Time (all four in parallel) |
|---|---|---|---|
| 1 | Setup: code, W&B login, demo data | - | once |
| 2 | **Paper runs**: training, PushT retraining and transfer | 75 runs | ~15-18 h |

No tuning phase: all three algorithms use the same discriminator settings on every task (LR 1e-4, 10,240 steps per
iteration, SPIRL's long-standing defaults; `scripts/paper/disc_settings.json`, already in the repository).

## Step 1: setup (each person, once)
1. Code: `git clone -b rss_abs https://github.com/santhosh-gnse/trust-region-irl.git trirl_paper && cd trirl_paper && bash install.sh`
   (conda env `trirl_warp36`, RL-X next to the repo). Already have a clone: `git fetch && git checkout rss_abs && git pull`.
2. W&B: `wandb login` with your own key (you must be a member of the `RSS_TRIRL` team).
3. Data: the three demo files, all needed by everyone, are in the team's Google Drive folder:
   https://drive.google.com/drive/folders/1Lzksz5UpW93LzuZFrZ5HeuSvWncJyoPm?usp=sharing
   Download them and put them, with exactly these names, into `trirl_dataset/rl_expert/` inside your clone (`install.sh`
   creates the folder). From your laptop to the cluster, e.g. `scp *.npz <user>@mn.ias.informatik.tu-darmstadt.de:<clone>/trirl_dataset/rl_expert/`:

   | File | Task | Size | md5 |
   |---|---|---|---|
   | `trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz` | PushT (200 MTP episodes from random T starts) | 5.6 MB | `db90f3b8d2bff2ad5d96f24efc83e9cf` |
   | `trirl_dataset/rl_expert/pizza_dr_demos_100_fixed_centre.npz` | pizza (100 episodes) | 11 MB | `80694a5438f241a685581e17a1c03647` |
   | `trirl_dataset/rl_expert/balance_fr3_varied30s_300_hist.npz` | ball balancing (300 episodes of 30 s) | 42 MB | `3d8ec892cbedf64a68bb99d5f801d364` |

   Check them from the repository root: `md5sum -c scripts/paper/data_md5.txt` must print `OK` for all three. Keep the file
   names exactly as listed (the scripts load them by these names). The launch scripts check the files again and refuse to
   start if one is missing or different.

Fixed for everyone (set by the scripts, nothing to choose): one GPU model per task (PushT incl. retraining / transfer on
RTX 3090, pizza and ball balancing on RTX A5000), Warp backend, W&B team `RSS_TRIRL`, settings from the `rss_abs` branch.

## Step 2: the paper runs
75 runs (`docs/paper_experiments.md`, section 3):
- **Training**: AIRL, TRIRL and SPIRL on PushT, pizza and ball balancing, 5 seeds each = 45 runs, 400M env steps
  (SPIRL: + its own 200M encoder pretraining in the same job), discriminator LR 1e-4 and 10,240 steps per iteration for all.
- **PushT retraining**: PPO with the KL trust region from scratch on the learned reward of each PushT training run
  (latest checkpoint, end of training), same environment, 400M steps = 15 runs.
- **PushT transfer**: the same with block / table friction 0.05 = 15 runs.

| Person | GPUs | Paper runs |
|---|---|---|
| Santhosh | 3 | 8 training runs (pizza 5, balance 3) |
| Mohammed | 3 | 9 training runs (pizza 5, balance 4) |
| Yichen | 3 | 8 training runs (pizza 3, balance 5) |
| Anish | 10 | all 15 PushT training runs with their 15 retraining and 15 transfer runs, + 5 training runs (pizza 2, balance 3) |

(Exact runs per person: `scripts/paper/assignment.json`, from `scripts/paper/assign.py`. Estimated ~15-18 h for everyone.)

Run `bash scripts/paper/launch_<name>.sh --dry-run` (`<name>` = santhosh, mohammed, yichen, anish), then
`bash scripts/paper/launch_<name>.sh`. The job list is written to `scripts/paper/jobs_<date>.tsv`.

What happens automatically:
- Retraining and transfer need the PushT training run's checkpoint file, and the accounts cannot read each other's files,
  so every PushT chain (training -> retraining, transfer) is in one account (Anish's). The retraining and transfer jobs are
  submitted together with their training job and start by themselves when it finishes successfully (`afterok`); each loads
  that run's `models/latest.model` (SPIRL: `latest.model.zip`).
- Every job (training, retraining, transfer) ends with its final evaluation on the best and the latest checkpoint and pushes
  the results (and the latest / best models) to its W&B entry, together with its GPU metrics from `nvidia-smi` (`gpu/*`: GPU
  model, peak and mean memory, utilisation, power, temperature, memory-over-time plot).
- W&B: team `RSS_TRIRL`, project `RSS_abstract_experiment`, groups `<task>_<algo>` (training) and
  `pusht_<retrain|transfer>_<algo>`.

## If something fails
- Look at `logs/<run_name>_<job id>.out` (and `.console`, `.final_eval`).
- Paper runs: `bash scripts/paper/launch_<name>.sh --only <run_name>[,<run_name>]`.
  - A failed PushT training run: its retraining and transfer never start; resubmit the chain together:
    `--only <algo>_pusht_s<k>,<algo>_pusht_s<k>_retrain,<algo>_pusht_s<k>_transfer`.
  - A failed retraining / transfer alone: `--only <algo>_pusht_s<k>_retrain` (it uses the existing training checkpoint).
  - A failed final evaluation does not fail the training job (retraining / transfer still start); it can be rerun alone
    with `experiments/evaluation/final_eval.py`.
- Do not `scontrol update` held / pending jobs (it can turn a user hold into an admin hold that only admins can release);
  cancel and resubmit instead.

## Santhosh (coordination)
- The three demo files are in the team's Google Drive folder (step 1.3). If a file there is ever replaced, its md5 in
  `scripts/paper/data_md5.txt` and in the table above must be updated in the same commit (the launchers check it).
