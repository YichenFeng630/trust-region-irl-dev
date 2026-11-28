# Paper experiments: protocol and run plan

Living document for the experiments of the paper. It records the fixed protocol (what every run uses), the decisions
behind it, and the list of runs to execute. The settings are the defaults of this branch, so a run that does not override
them follows the protocol.

Last updated: 2026-11-28.

## 1. Training budgets (fixed for every task)

| Phase | Env steps | Where it is set |
|---|---|---|
| SPR encoder pretraining (before TRIRL) | **200M** | `trust_region_irl/algorithms/trirl_ppo_spr/flax_full_jit/default_config.py`: `pretrain_env_steps = 200e6` |
| TRIRL training | **300M** | same file: `total_timesteps = 300e6` |
| PPO retraining on a learned reward (reward transfer) | **400M** | `scripts/slurm/retrain_job.sh`: `STEPS=400e6` |

- Pretraining steps are not counted in the 300M TRIRL steps.
- Training runs in whole evaluation blocks (`evaluation_and_save_frequency`, set per run), so the actual length is the
  largest multiple of the block below the budget: with blocks of 2,097,152 steps (4 updates of 4096 envs x 128 steps)
  TRIRL trains 299.9M and retraining 398.5M.

## 2. Fixed method settings

### TRIRL-SPR (`trirl_ppo_spr`)
- Reward: `byol-embodiment-free` (the reward never sees the arm joints; the policy and critic do).
- SPR: `prediction_steps = 5`, `target_momentum = 0.99`. During TRIRL the online SPR networks take only
  `spr_scale * (1 - target_momentum)` of each optimizer step (Mohammed, c14fb83); `spr_learning_mode = "standard"`.
- Trust region: `init_eta = 30`, decaying linearly to 0; `epsilon = 0.2`, `beta = 1000`. Absorbing-state handling on.
- Checkpoints: `latest`, `best`, and one every 25M env steps (`save_every_env_steps = 25e6`, files
  `models/step_<M>M.model.zip`), for choosing the reward checkpoint afterwards.
- Model files stay on disk only; they are not uploaded to W&B (metrics are).
- Learned-reward statistics are logged as `reward/*` (expert vs agent learned reward).

### PPO retraining (`ppo_retraining_curriculum`, selected by `curriculum_learning=True`)
- KL trust-region PPO from scratch on the frozen corrected reward of a TRIRL checkpoint (Mohammed, 79167ee).
- `init_eta = 30` (`ETA` in `retrain_job.sh`), decaying linearly to 0. η = 5 and 10 were tested and tied with 30, while
  the action noise collapsed sooner.
- The env is exactly that of the TRIRL run that produced the reward (or a changed env for transfer experiments).

### Seeds and logging
- 3 seeds per configuration. Metrics to W&B (entity `trirl`).

### Not on this branch yet (in the local development branch)
GAE cut at every episode end; per-update policy-KL logging (`policy_kl/*`); live reward-quality metrics
(`reward/separation_d`, deterministic `eval/coverage`, `eval/learned_reward`); the pizza_dr flat-task / fixed-pizza
environment options; `scripts/transfer_score.py` for checkpoint selection.

## 3. Runs to execute

To be filled in as the experiments are specified (task, setting, seeds, reward checkpoint, retraining env).

| # | Task | TRIRL setting | Seeds | Retraining | Status |
|---|---|---|---|---|---|
| | | | | | |

## 4. Decision log

| Date | Decision |
|---|---|
| 2026-11-27 | SPR pretraining 200M steps for every run (was 25M). |
| 2026-11-28 | Budgets for the paper: TRIRL 300M, pretraining 200M, retraining 400M, for every task; retraining η = 30; a checkpoint every 25M; no model uploads to W&B. |
