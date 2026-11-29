# Paper experiments: protocol and run plan

Living document for the experiments of the paper. It records the fixed protocol (what every run uses), the decisions
behind it, and the list of runs to execute. The settings are the defaults of this branch (`rss_abs`), so a run that does
not override them follows the protocol.

Last updated: 2026-11-29.

## 1. Training budgets (fixed for every task)

| Phase | Env steps | Where it is set |
|---|---|---|
| SPR encoder pretraining before training (**SPIRL only**) | **200M** | `spirl/flax_full_jit/default_config.py`: `pretrain_env_steps = 200e6` |
| IRL training (AIRL, TRIRL, SPIRL) | **400M** | `total_timesteps = 400e6` in each algorithm's `default_config.py` |
| PPO retraining on a learned reward (reward transfer) | **400M** | `scripts/slurm/retrain_job.sh`: `STEPS=400e6` |

- Pretraining exists only in SPIRL (it learns the SPR encoder the reward is built on); AIRL and TRIRL start training
  directly. SPIRL's pretraining steps are not counted in its 400M training steps.
- Training runs in whole evaluation blocks (5,242,880 steps = 10 updates at 4096 envs x 128 steps), so IRL training and
  retraining run 76 blocks = 398.46M of their 400M (400M is not a whole number of 524,288-step updates); reported as
  "400M (398.5M actual)", the same for every algorithm, task and retraining run (user, 2026-11-29).
- All runs (sweeps and paper runs) use the **Warp** backend (`impl = "warp"`, the default of every env).

## 2. Fixed settings

### 2.1 Shared by all three algorithms
The three algorithms differ only in how the reward is learned; everything else is the same (SPIRL's values, the code
defaults of each algorithm).

| Group | Setting |
|---|---|
| PPO learner | 4096 envs x 128 rollout steps, minibatch 512, 10 epochs, LR 4e-4 linearly annealed, γ 0.99, GAE λ 0.95, clip 0.2, entropy 0.001, initial action std 0.4, critic coef 1, max grad norm 5 |
| Shared IRL settings | discriminator LR 1e-4 (annealed like the policy LR), gradient penalty λ 0.5 / α 0.5, discriminator **10,240 steps per iteration** (10 passes over the iteration's data at minibatch 512), the same for all three algorithms and tasks: SPIRL's long-standing defaults, not tuned (section 3.4; `scripts/paper/disc_settings.json`) |
| Reward input | **embodiment-free**: the reward sees only the env's `encoder_input_indices` (no arm joint positions or velocities; on PushT only the T's pose, see 2.3); the policy and critic see the full observation |
| GAE | the advantage recursion stops at every episode end (terminated or truncated); on truncation the value of the true next state is bootstrapped |
| Curriculum | **none** in training or retraining (PushT success-threshold curriculum off; the θ-curriculum flag is removed) |
| Evaluation | deterministic (mean action) every 5,242,880 env steps; `best` = highest `eval/task_score`, `latest` at every evaluation; no periodic checkpoints (`save_every_env_steps = 0`) |
| W&B | metrics plus the `latest` and `best` models |
| Seeds | 5 per configuration (training and retraining) |

### 2.2 Per algorithm

| Algorithm | Folder / `--algorithm.name` | Specific settings |
|---|---|---|
| SPIRL (TRIRL with self-predictive representations) | `spirl.flax_full_jit` | `reward_type = byol-embodiment-free` (linear θ on an SPR encoder, 256 hidden units); 200M SPR pretraining; `prediction_steps = 5`, `target_momentum = 0.99`, online SPR step scaled by `spr_scale * (1 - target_momentum)` (Mohammed, c14fb83); `spr_learning_mode = "decaying"` (`spr_scale` 1 → 0 over training, so the reward's features settle); trust region η starts at 30 (decays linearly to 0), ε 0.2, β 1000; `pretrain_save_path` / `pretrain_load_path` to reuse one pretraining (sweeps) |
| AIRL | `airl_ppo.flax_full_jit` | RL-X's implementation (origin/master 0ff04fe): shaped discriminator f = g(s) + γh(s′) − h(s), g and h 512-256 tanh; `terminal_tail = "single"` (g(s′) counted once when an episode really ends; RL-X's "double" counts it ~10,000x); `log_pi_weight = 1` (policy reward f − w log π) with `max_std_dev = 1` (std cap); PPO reward logged as `reward/airl_reward`, `reward/f`, `reward/minus_log_pi` |
| TRIRL (PPO) | `trirl_ppo.flax_full_jit` | discriminator D(s, a) 512-256, buffer of 100 past discriminators, trust region η starts at 30 (decays to 0), ε 0.2, β 1000, maximum η; `chunk_size = 2` (discriminators re-scored at once in the reward correction: 2.1 GB at 4096 x 128; 10 needs 10.7 GB and runs out of memory on 24 GB GPUs); checkpoints keep the buffer (`reward_fn_approximator = False`) |

### 2.3 Per task

| | PushT | Pizza | Ball balancing |
|---|---|---|---|
| Env (`--environment.name`) | `pusht_mjx` | `pizza_dr_mjx` | `balance_fr3_mjx` |
| Demos (`data_path`) | `pusht_mtp_random_200_episodes.npz` (200 MTP episodes from random starts within 0.2 m, ending at success) | `pizza_dr_demos_100_fixed_centre.npz` (100 demos x 800 steps) | `balance_fr3_varied30s_300_hist.npz` (300 BaMPC demos x 600 steps, 30 s, no ball/plate velocities) |
| Horizon | 250 | 800 | 600 (30 s at 20 Hz) |
| Start | random T pose within 0.2 m of the goal (`random_TPos = True`) | fixed pizza, tool at its centre | varied goal paths, as the demos |
| Episode ends early | success (position and orientation error both < 0.05) | never (fixed horizon) | ball lost (`lost_terminates = True`) |
| Observation | block pose, ee relative to goal, arm joints; **the reward sees only the T's pose** (entries 0-6, 7 values), as Mohammed's PushT runs (`byol-task-based-observation`) | tool x, y, arm joints, sauce grid, rings (`xy_rings_nopizza`) | `positions_history`: positions now and one step back, goal position and velocity, arm joints (no ball/plate velocities) |
| Env return (logged, not trained on) | −(MTP running cost): −(30 \|block − goal\| + 3 · rotation angle + 0.005 · Σᵢ \|ee − Tᵢ\|) (`reward_style = "mtp_cost"`) | env reward (coverage-based) | −(BaMPC cost): −30 \|ball − goal\|² (`reward_style = "bampc_cost"`) |
| Task score (`best.model`) | success − 0.1 x (pos + orient error) | final coverage (0 only if diverged) | −(mean ball-goal distance over the 2nd half), −1 if the ball was lost or diverged |
| Eval episodes | 4096 | 1 (deterministic: fixed pizza, fixed start, mean action) | 4096 |
| `handle_absorbing_states` | on for all three | AIRL **off**, TRIRL **off**, SPIRL on | on for all three |
| Final evaluation (2.6) | 512 start poses, best and latest | the deterministic episode: path figure + coverage | 512 episodes, per goal family |

Notes:
- The env returns match the experts' own costs: PushT's equals MTP's running cost (hydrax `pusht_franka_eval.py`,
  block_type "free") on MuJoCo's sensors to 2e-6; balance's equals BaMPC's Balance-FR3 cost with the demos' reward
  profile (task sampling: w_pos 30, w_orient = w_ctrl = w_arm_home = 0) to 1e-6. The planners' terminal costs (MTP 10x,
  BaMPC 7x) belong to their planning horizon and are not added.
- Absorbing states on pizza: nothing really ends an episode, but the demos mark each demo's last step as absorbing to
  separate episodes. AIRL's and TRIRL's discriminators read that flag (TRIRL as an input; AIRL switches to its
  end-of-episode formula with 99·g(s′)), so only expert samples would carry it (1 in 800). SPIRL's reward reads only the
  state and its end-of-episode term needs a real ending, so on and off train identically; it stays on, as in every
  earlier pizza run.
- Pizza eval episodes are not cut when the tool wanders off (training episodes still are), so the single eval episode
  always shows the whole trajectory; `eval/coverage`, `eval/off_pizza_frac` and `eval/wandered_off` are logged.
  Pizza performance is reported as coverage (an imitation score of the tool path was tried and dropped).

### 2.4 PPO retraining (`ppo_retraining_curriculum`, always)
- KL trust-region PPO from scratch on the frozen learned reward of an IRL checkpoint (Mohammed, 79167ee), with
  absorbing-state handling; no curriculum, the reward stays fixed. η starts at **5** (`ETA` in `retrain_job.sh`) and decays
  linearly to 0 (training starts at 30).
- Reward per source (`ALGO` in `retrain_job.sh` names the algorithm that produced the checkpoint):
  - SPIRL: the corrected reward θ_corr on the SPR features, times `entropy_coef`;
  - AIRL: g(s) of the shaped discriminator (no shaping term, no −log π), times `entropy_coef / log_pi_weight`;
  - TRIRL: the exact corrected reward from the checkpoint's discriminator buffer (TRIRL's own correction over the saved
    buffer and η's; equals the training code's correction). Needs the training run's `nr_envs` / `nr_steps`.
- The PPO settings are pinned for every reward source (`RETRAIN_PPO_ARGS` in `retrain_job.sh` = the shared settings of
  2.1), whatever the source checkpoint's config says.
- Checkpoint retrained: the training run's `latest.model` (end of training, 398.5M steps), never `best` (the last periodic
  checkpoint, `step_0377M`, would be 21M steps earlier).
- PushT only: same env as training (15 runs) and with friction 0.05 (transfer, 15 runs).
- The old policy of the KL is the rollout policy (mean and log-std stored with every transition); logged: `policy_kl/*`
  (table in 2.7).

### 2.5 Normalised return (for reporting)
- Reported return = (R − R_random) / (R_expert − R_random), the TRIRL paper's normalisation; computed offline, not logged.
- R = a run's `eval/episode_return` (W&B); R_random = mean return of a uniform random policy over the full horizon;
  R_expert = mean return of the demos over the full horizon; all with the env return of 2.3.
- R_random and R_expert depend only on the env and the demos, so they are measured after the paper runs.

### 2.6 Final evaluation (every training and retraining job, all tasks)
At the end of every job, the same GPU job runs `experiments/evaluation/final_eval.py` on the run's `best` and `latest`
checkpoints, for every algorithm and for retraining. The env is the run's own (its `default_config` with the job's
`ENV_ARGS`), Warp, deterministic policy (mean action), built by the checkpoint's own algorithm.

| Task | Episodes | Metrics | Media |
|---|---|---|---|
| PushT (`eval_pusht.py`) | 512 random T start poses (pose seeds 0-511, the same for every run); an episode ends as in training | success rate, diverged rate, final position / orientation error, IoU (recorded only), return (−MTP cost), task score, steps of successful episodes | 10 videos |
| Pizza (`eval_pizza.py`) | the one deterministic episode (fixed pizza, start at the centre), full 800 steps without the wander cut | final coverage (= task score unless diverged), coverage at 25 / 50 / 75% of the episode, steps to 50% / 90% coverage, off-pizza fraction, the step a training cut would have fired, return | paper figure (PNG + PDF): tool path on the pizza coloured by time (blue sequential ramp), coverage over time; no video |
| Ball balancing (`eval_balance.py`) | 512 fixed random episodes (`PRNGKey(2026)`, the env's own ball-start and goal-path sampler); ball lost ends an episode as in training | ball-lost rate, diverged rate, mean ball-goal distance (episode, 2nd half, 2nd half without lost episodes), task score, return (−BaMPC cost); overall and per goal family (still, line, ellipse, lissajous, waypoints) | paths and distance plots, one video per goal family (median episode) |

- Outputs in `<run>/final_eval/<checkpoint>/`; W&B: added to the run's own entry (summary `final_eval/<checkpoint>/<metric>`,
  balance also `final_eval/<checkpoint>/<family>/<metric>`; a table of the episodes, the plots, the videos).
- Videos are rendered at 1280 x 720 with paper-style render models (`render_style.py`, render only: same joints as the
  training model): light-grey sky, neutral tiled floor, a shadow-casting key light and a fill light, 8x multisampling,
  8k shadow maps; satin FR3; PushT: coral T, translucent green goal, light table; balance: aluminium plate, orange ball,
  translucent green goal.
- MTP with the learned reward as cost (Mohammed's `mtp_runner.py`) is not included: it supports SPR / feature rewards only.

### 2.6b GPU metrics (every training and retraining job)
`nvidia-smi` is sampled every 5 s for the whole job (training and final evaluation; `gpu_monitor_start` in
`scripts/slurm/common.sh`) and added to the run's W&B entry at the end (`experiments/evaluation/log_gpu.py`): summary
`gpu/name`, `gpu/uuid`, `gpu/count` (GPUs the job saw: 1), `gpu/memory_total_MiB`, `gpu/peak_memory_used_MiB`,
`gpu/peak_memory_frac`, `gpu/mean_memory_used_MiB`, `gpu/mean_utilization_pct`, `gpu/mean_power_W`, `gpu/max_temperature_C`,
`gpu/duration_h`; the plot `gpu/memory_used_over_time`; the CSV as file `gpu_metrics.csv` (also kept as `logs/<run>_<job>.gpu.csv`).
W&B's own system monitor (`system.gpu.0.*`, ~10 s) stays on. A failed upload only warns; the job result is unaffected.

### 2.7 Trust-region KL logging (SPIRL training and retraining)

| Metric | Meaning |
|---|---|
| `policy_kl/update_kl` | the KL the update actually made: KL(rollout policy ‖ policy after all epochs), mean over states |
| `policy_kl/update_kl_max` | the largest per-state KL of the update |
| `policy_kl/update_kl_mean_part`, `policy_kl/update_kl_std_part` | the part from the shift of the mean action / from the change of the action noise |
| `policy_kl/eta_times_update_kl` | η x the update KL |
| `loss/trust_region_loss` | the KL as used in the loss (mean over epochs and minibatches) |
| `loss/trust_region_penalty` | η x `loss/trust_region_loss` |
| `policy_ratio/approx_kl` | sample-based KL estimate (logging only) |
| `correction/eta` | the current η |

## 3. Runs

### 3.1 Main experiment

| Algorithm | PushT | Pizza | Ball balancing | Retraining |
|---|---|---|---|---|
| AIRL | 5 seeds | 5 seeds | 5 seeds | PushT rewards |
| TRIRL (PPO) | 5 seeds | 5 seeds | 5 seeds | PushT rewards |
| SPIRL | 5 seeds | 5 seeds | 5 seeds | PushT rewards |

- Training: 3 algorithms x 3 tasks x 5 seeds = **45** (400M steps; SPIRL also 200M pretraining).
- Retraining (PushT, same env): 3 x 5 = **15** (400M); the reward of training seed k is retrained with retraining seed k.

### 3.2 Transfer experiment: PushT with lower friction
Same as the PushT retraining with block-table friction **0.05** instead of 0.6 (`--environment.friction=0.05`; the env sets
the T-block and table geoms together, since MuJoCo uses the larger of the two): 3 x 5 = **15** runs.

| Block-table friction | Block slides after a 0.2 / 0.35 m/s push | Turns on after a 3 rad/s spin | Source PushT policy success (512 starts, deterministic) |
|---|---|---|---|
| 0.6 (XML, training) | 0.1 / 1.2 cm | 0° | 86% |
| 0.1 | 1.6 / 5.7 cm | 11° | 71% |
| **0.05** | **3.8 / 12 cm** | **20°** | **43%** |
| 0.03 | 6.6 / 20 cm | 41° | 31% |

### 3.3 Total
| Experiment | Runs |
|---|---|
| IRL training (3 tasks x 3 algorithms x 5 seeds) | 45 |
| Retraining on PushT, same env | 15 |
| Retraining on PushT, lower friction (transfer) | 15 |
| **Total** | **75** |

### 3.4 Discriminator settings (no sweep)
All three algorithms use the same discriminator settings on every task: **learning rate 1e-4** (annealed like the policy LR)
and **10,240 gradient steps per iteration** (minibatch 512, = 10 passes over the 4096 x 128 batch). These are the settings of
every SPIRL run so far (10 epochs, LR 1e-4) and the code defaults of all three implementations (RL-X's AIRL, TRIRL, SPIRL);
`scripts/paper/disc_settings.json` sets them explicitly. Decision (user, 2026-11-29): launch the paper runs directly with these
identical settings instead of tuning them. Known caveat for the paper: 10,240 steps is far more discriminator training per env
step than the TRIRL paper used for adversarial baselines (equivalent to 38-128 here) and for TRIRL (~384); SPIRL's
discriminator is only a linear head on encoder features. If AIRL / TRIRL do poorly, a later ablation at the paper's rates
(e.g. AIRL 128, TRIRL 384 on PushT) answers whether the setting is the cause.

The sweep tooling (`scripts/sweep/`: equal-budget grid, two stages, split over the four accounts, scored from W&B) stays in the
repository, tested, but is not part of the paper protocol.

### 3.4b Team split and fairness rules (2026-11-29)
- The 75 runs are split over four accounts: Santhosh (3 GPUs), Mohammed (3), Yichen (3), Anish (10): `scripts/paper/assign.py` ->
  `scripts/paper/assignment.json`; every PushT chain (training + retraining + transfer) stays in one account (Anish); personal
  launchers `scripts/paper/launch_<name>.sh`; instructions `docs/team_launch.md`. Estimated ~14.5 h (lower bound 13.8 h).
- One GPU model per task, for every run of that task: PushT (incl. retraining / transfer) RTX 3090, pizza and
  ball balancing RTX A5000 (`task_gpu` in `scripts/paper/tasks.sh`).
- W&B: team `RSS_TRIRL`, project `RSS_abstract_experiment` for all paper runs; demo data shared by Santhosh directly (into
  `trirl_dataset/rl_expert/`, checked against `scripts/paper/data_md5.txt`).

### 3.5 Work list (done one by one, ticked when finished)
1. [x] No curriculum in training or retraining.
2. [x] Same PPO settings and shared IRL settings for all three algorithms (= SPIRL's).
3. [x] Embodiment-free reward in all three algorithms.
4. [x] TRIRL retraining on the exact corrected reward from the discriminator buffer.
5. [x] AIRL fixes from Yichen's branch: `terminal_tail = "single"`, `log_pi_weight` with `max_std_dev = 1`, reward logging; `nr_disc_steps` in all three.
6. [x] Task settings (2.3): env defaults and per-task data / absorbing settings in `scripts/paper/tasks.sh`.
7. [x] Final evaluation after every job, all three tasks (PushT, pizza, balance), results to W&B; paper-style videos and pizza path figure.
8. [x] Smoke tests (all algorithms and tasks; final evaluation) pass.
9. [x] Discriminator settings (3.4): no sweep; 10,240 steps and LR 1e-4 for all (`scripts/paper/disc_settings.json`).
10. [x] Launcher `scripts/paper/launch_paper_runs.sh` (dry runs for all four accounts: 75 commands): 45 training jobs (task settings from `scripts/paper/tasks.sh`, discriminator settings from `scripts/paper/disc_settings.json`), then the 15 retraining + 15 transfer jobs, each `--dependency=afterok` on its PushT training job and loading its `latest.model`; job list in `scripts/paper/jobs_<date>.tsv`. Chain test passed for all three algorithms.
11. [x] Commit and push `rss_abs` (fork, 2026-11-29).
12. [ ] After the paper runs: R_random and R_expert per task (normalised return).

### 3.6 Open points
- Commit / push of `rss_abs` (everything here is uncommitted).
- MTP with the learned reward as cost in the PushT final evaluation for AIRL and TRIRL rewards (optional; SPR / features only now).

## 4. Decision log
Superseded entries are marked; the sections above always show the current state.

| Date | Decision |
|---|---|
| 2026-11-27 | SPR pretraining 200M steps for every SPIRL run (was 25M). |
| 2026-11-28 | The method is called SPIRL (TRIRL with self-predictive representations): `trust_region_irl/algorithms/spirl/` (`spirl.flax_full_jit`); `trirl_ppo_spr` stays only to load earlier checkpoints. SPIRL default `spr_learning_mode = "decaying"`. |
| 2026-11-28 | SPIRL code defaults = the configuration of all SPIRL runs so far + the protocol. Pretraining (200M) is SPIRL only. |
| 2026-11-28 | ~~Budgets: TRIRL 300M, pretraining 200M, retraining 400M~~ → IRL training 400M for every task and algorithm (same day). |
| 2026-11-28 | KL trust-region η: training starts at 30, PPO retraining at 5 (both decay linearly to 0). |
| 2026-11-28 | Main experiment: AIRL, TRIRL (PPO), SPIRL on PushT, pizza, ball balancing, 5 seeds each; retraining on PushT only, for all three algorithms' rewards. Transfer: PushT retraining with friction 0.05 (source policy 86% → 43%), 15 runs. Total 75 runs; reward of seed k retrained with seed k. |
| 2026-11-28 | Branch `rss_abs`; GAE fix in all PPO-based algorithms; merged Mohammed's 680b9eb. Pizza paper runs use the fixed pizza (tool starts at its centre). |
| 2026-11-28 | Best model by a per-task score (deterministic eval every 5.2M steps); W&B gets latest and best models, not the 25M checkpoints; retraining uses the periodic 25M checkpoints, not best; no transfer score on this branch. |
| 2026-11-28 | Retraining stores the rollout policy (mean and log-std) per transition as the KL's old policy; SPIRL training and retraining log `policy_kl/*`. |
| 2026-11-28 | ~~Ball balancing horizon 300 (15 s)~~ → 600 steps with the 30 s demos (same day, below). |
| 2026-11-28 | AIRL = the RL-X implementation (the old repo version computed the reward with the initial, never-updated discriminator, used a wrong absorbing-state log-probability and scaled the entropy twice). Retraining on an AIRL reward uses g(s); retraining pins the PPO settings for every reward source. |
| 2026-11-28 | No curriculum learning in training or retraining (success-threshold curriculum off, θ-curriculum flag removed; retraining always KL with the fixed reward). |
| 2026-11-28 | All three algorithms use SPIRL's PPO settings and shared IRL settings (discriminator LR / epochs, gradient penalty, η 30 for the trust-region methods). |
| 2026-11-28 | Embodiment-free reward is the default and is used throughout, for all three algorithms. |
| 2026-11-28 | Env return = negative expert-planner cost: PushT −(MTP cost), ball balancing −(BaMPC cost) (`reward_style` mtp_cost / bampc_cost). |
| 2026-11-28 | Pizza: one deterministic eval episode, no wander cut in eval, task score = coverage (0 only if diverged). |
| 2026-11-28 | ~~Pizza imitation score (tool x, y vs best-matching demo, 1 cm)~~ → removed; coverage is the pizza performance measure (same day). |
| 2026-11-28 | Reported return = (R − R_random) / (R_expert − R_random), computed offline; the raw return is logged. |
| 2026-11-28 | Ball balancing: horizon 600 steps (30 s at 20 Hz); demos = the 300 BaMPC 30 s demos without ball/plate velocities (`balance_fr3_varied30s_300_hist.npz`, obs `positions_history`, now the env default). |
| 2026-11-28 | AIRL `terminal_tail = "single"` (from Yichen Feng's baselines-dp-airl): g(s′) counts once at a real episode end (100 per ending step incl. g(s)) instead of RL-X's ~10,000 (verified numerically). SPIRL, TRIRL and retraining already count it once. |
| 2026-11-28 | AIRL `log_pi_weight = 1` with `max_std_dev = 1` (std cap); retraining scales the AIRL reward by entropy_coef / w; PPO reward logged in its parts. |
| 2026-11-29 | All runs (sweeps and paper) on Warp (`impl = "warp"` default in all envs). PushT default `random_TPos = True` (as the demos). |
| 2026-11-29 | Ball balancing `lost_terminates = True` (env default): losing the ball ends the episode as a failure. |
| 2026-11-29 | Pizza absorbing states: off for AIRL and TRIRL, on for SPIRL; PushT and balance: on for all three. |
| 2026-11-29 | Discriminator sweep (3.4) for all three algorithms (AIRL added instead of taking Yichen's values, which were tuned with `log_pi_weight` 0.03 and other inputs / demos); settings chosen per task. New options: `nr_disc_steps` (all three), SPIRL `pretrain_save_path` / `pretrain_load_path`. |
| 2026-11-29 | TRIRL retraining uses the exact corrected reward from the discriminator buffer (not the fitted reward network). |
| 2026-11-29 | R_random and R_expert are measured after the paper runs (R from W&B). |
| 2026-11-29 | PushT final evaluation (512 starts, best and latest, Warp) in the same job after every PushT training and retraining run, results to the run's W&B entry. Extended the same day to pizza (one deterministic episode, time-coloured path figure, no video) and ball balancing (512 episodes, per goal family, one video per family); paper-style render models for the videos. |
| 2026-11-29 | All tuning stopped (user): sweep runs, SPIRL pretraining and the release job cancelled before any sweep run started; `scripts/sweep/disc_sweep.sh` is ready to resubmit (pinned GPUs, held, low priority). |
| 2026-11-29 | PushT demos: the **latest** MTP demo file (not the 2026-11-13 copy `trirl_expert_data_100_episodes.npz`, md5 547feb3a...). The PushT sweep (pretraining 248004, held, and its 18 runs) waits for it. |
| 2026-11-29 | Team split over four accounts (Santhosh 3, Mohammed 3, Yichen 3, Anish 10 GPUs), PushT chains in one account; one GPU model per task (PushT RTX 3090, pizza / balance RTX A5000) for sweep and paper runs; W&B team RSS_TRIRL / project RSS_abstract_experiment. Sweep resubmitted pinned (248004-248058, release job 248059). |
| 2026-11-29 | PushT reward input = the T's pose only (7 values, `encoder_input_indices` 0-6), as Mohammed's PushT runs, for all three algorithms (was T pose + end-effector, 10 values). The running PushT SPIRL pretraining (247881) was cancelled and restarted as 247983; the PushT SPIRL sweep runs now wait for it. |
| 2026-11-29 | Retraining and transfer load the training run's `latest.model` (end of training), not the last periodic checkpoint. Launched with Slurm dependencies on their training job (`launch_paper_runs.sh`). |
| 2026-11-29 | Budgets stay 76 evaluation blocks = 398.5M steps (reported as 400M); not changed to 763 updates / 400.03M. |
| 2026-11-29 | AIRL and TRIRL reuse an existing `models/` folder (`exist_ok`), so a rerun under the same run name works. |
| 2026-11-29 | TRIRL `chunk_size = 2` (default): with 4096 x 128 batches, 10 discriminators re-scored at once need 10.7 GB and run out of memory on 24 GB GPUs; 2 gives the same reward with 2.1 GB, so TRIRL runs on any 24 GB GPU (the 48 GB GPUs are only 8 of ~80). |
| 2026-11-29 | Discriminator sweep redesigned (user): equal budget per method = 4 step counts x 3 LRs (12 settings) per method and task, seed 0, then the top 2 with seeds 1 and 2 (confirmation, mean of 3 seeds); LRs 3e-5 / 1e-4 / 3e-4 for all, step counts per method up to the shared default 10,240 (3.4). Split over the four accounts (`assign_sweep.py`, `sweep_<name>.sh`); scores read from W&B. |
| 2026-11-29 | Fixes from the smoke tests: final evaluation got `--env-args "--environment.friction=0.05"` as two options and failed on every transfer run -> `--env-args="..."` in `train_job.sh` / `retrain_job.sh`; TRIRL retraining crashed (the discriminator buffer holds TrainStates, the reward export applied them as parameters) -> uses `.params` as training does. |
| 2026-11-29 | PushT md5 in `scripts/paper/data_md5.txt` set to a placeholder (all zeros) so no launcher accepts the old PushT file; replaced by the md5 of the latest file when it is in. |
| 2026-11-29 | Thorough smoke test before handing out (all green): fresh clone of rss_abs + the changes, fresh conda env from `install.sh` (same pinned stack), paper `--smoke` chain for AIRL / TRIRL / SPIRL (training -> retraining, transfer at friction 0.05, final eval, W&B RSS_TRIRL), paper dry runs for all four accounts (75 runs once, GPU per task, groups), the sweep's two stages through `sweep_<name>.sh` (tiny grid, `SWEEP_SMOKE=1`) incl. scoring from W&B and the settings file read by the launcher. Fix found: `score_sweep.py` reads W&B history with an unfiltered `scan_history()` (the key-filtered call fails on some finished runs). |
| 2026-11-29 | PushT demos = the latest `pusht_mtp_random_200_episodes.npz` (md5 db90f3b8...), used under its own name (the old `trirl_expert_data_100_episodes.npz`, 600 episodes, md5 547feb3a..., is unchanged and no longer used by the paper scripts). Checked: same arrays and 24-value observation layout as the env, 200 episodes all ending at the goal (median 0.75 cm / 1.7 deg) with the absorbing flag, starts over the env's full 0-0.2 m spawn range, same T-pose conventions as env resets, loads in all three algorithms. 2 episodes briefly lift the end-effector (not in the reward input). |
| 2026-11-29 | Correction (user): the new PushT demos keep their own name `pusht_mtp_random_200_episodes.npz` everywhere (tasks.sh, data_md5.txt, sweep_launch.sh, docs). Renaming them to `trirl_expert_data_100_episodes.npz` was wrong: the name said 100 episodes and silently changed the data behind an existing name. The old file is restored unchanged under its original name. |
| 2026-11-29 | No discriminator sweep (user): the paper runs start directly with the same discriminator settings for all three algorithms and tasks, LR 1e-4 and 10,240 steps per iteration (SPIRL's long-standing defaults, all implementations' code defaults), written to `scripts/paper/disc_settings.json` (3.4). Supersedes the sweep plans above. |
| 2026-11-29 | GPU metrics from `nvidia-smi` (every 5 s, whole job) logged to each run's W&B entry: peak / mean memory, utilisation, power, temperature, GPU name and count, memory-over-time plot, CSV (2.6b; user). |
| 2026-11-29 | No periodic checkpoints (user): `save_every_env_steps = 0` in AIRL, TRIRL and SPIRL, only `latest` and `best` are kept (retraining / transfer use `latest`; the 25M checkpoints were unused and cost ~1-2 GB of disk per TRIRL run). |
