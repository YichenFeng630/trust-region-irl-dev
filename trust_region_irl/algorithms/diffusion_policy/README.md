# Diffusion Policy

`flax_full_jit/` is a Flax port of the state-based Diffusion Policy with the CNN U-Net (Chi et al. 2023, [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)), from the official code [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) at `5ba07ac`, configured as `train_diffusion_unet_lowdim_workspace.yaml`. It trains offline on an expert dataset and evaluates closed-loop in the environment.

Files in `flax_full_jit/`:

| File | Ported from |
|---|---|
| `unet.py` | `model/diffusion/conditional_unet1d.py`, `conv1d_components.py`, `positional_embedding.py` |
| `scheduler.py` | diffusers 0.11.1 `DDPMScheduler` (epsilon prediction, `fixed_small`, `clip_sample`) |
| `normalizer.py` | `model/common/normalizer.py` (`limits` mode, [-1, 1]) |
| `dataset.py` | `common/sampler.py` (`create_indices`, `sample_sequence`) |
| `policy.py` | `policy/diffusion_unet_lowdim_policy.py`, `model/diffusion/ema_model.py`, diffusers cosine schedule with warm-up, `torch.optim.AdamW` |
| `diffusion_policy.py` | `workspace/train_diffusion_unet_lowdim_workspace.py` (training loop), RL-X algorithm interface |

Parameters keep PyTorch's names, shapes and default initialisation, so an official `state_dict` maps onto them one to one. `tests/test_dp_parity.py` checks every module against the official code on CPU with the same weights and random draws: the full U-Net agrees to 2e-6 and the full 100-step inference to 2e-5 (float32).

**Defaults** (as the official lowdim config): observation history 2, prediction horizon 16, 8 executed actions; U-Net 256/512/1024, kernel 5, 8 groups, step embedding 256, FiLM with scale; DDPM with 100 steps, `squaredcos_cap_v2`; AdamW (lr 1e-4, betas 0.95/0.999, weight decay 1e-6), cosine schedule with 500 warm-up steps, batch 256; EMA with power 0.75 used for evaluation.

**Differences from the official training loop:** a fixed number of gradient steps (`total_gradient_steps`, default 200k) instead of epochs, with the last incomplete batch of each epoch dropped; no validation split; checkpoints are `latest.model`, written at every evaluation, and `best.model`, written at a new high of `eval/task_score` (`eval/episode_return` if the env has none), as AIRL, TRIRL and SPIRL (no top-k selection); only global observation conditioning (no local conditioning).

```bash
cd experiments
python experiment.py --algorithm.name=diffusion_policy.flax_full_jit \
  --algorithm.data_path=../trirl_dataset/rl_expert/pizza_dr_demos_100.npz \
  --environment.name=pizza_dr_mjx --environment.impl=jax --environment.nr_envs=512 \
  --runner.mode=train --runner.save_model=True --runner.track_console=True
```
`environment.nr_envs` is the number of evaluation episodes. Evaluation logs the environment's task metrics (`eval/coverage`, `eval/is_success`, ... for pizza; `eval/goal_dist`, `eval/ball_lost` for ball balancing; `eval/is_success` for PushT). With PushT's `curriculum_success` in the environment options, the evaluation uses the curriculum's last success threshold, as TRIRL-SPR and AIRL do.

## Paper runs (rss_abs)

Scripts in `scripts/dp/`, with the Python environment active. Demos and env options come from `scripts/paper/tasks.sh`,
so DP trains and is evaluated on the same data and envs as AIRL, TRIRL and SPIRL.

| Script | What it does |
|---|---|
| `run_dp.sh TASK SEED` | one run: training, then `experiments/evaluation/final_eval.py` on best and latest, with the failure checks of `scripts/slurm/train_job.sh` |
| `launch_mps.sh` | all runs of one machine at once, several per GPU under CUDA MPS (how the paper runs were launched) |
| `dp_queue.sh` | the same runs one after the other per GPU (no MPS) |
| `transfer_dp.sh SEED` | PushT transfer (friction 0.05, `docs/paper_experiments.md` 3.2): DP has no reward to retrain on, so the trained `dp_pusht_s<seed>` is rolled out zero-shot with the unchanged `final_eval.py`, into a new W&B run (group `pusht_transfer_dp`) |

Settings of the paper runs (the defaults): 1M gradient steps; 8 executed actions on PushT and balance, 1 on pizza;
evaluation every 100k steps (512 envs; 64 for pizza during training); Warp; seeds 0-4; W&B `RSS_TRIRL/RSS_abstract_experiment`,
group `<task>_dp`, run `dp_<task>_s<seed>`. The 15 runs used this algorithm and evaluation code (fork commit `508f792`,
before the rebase onto the current rss_abs), three runs per RTX 5090 under MPS.

DP samples its actions, so its final evaluation draws noise from the fixed key `DP_EVAL_SEED` (default 0). It is still not
bitwise reproducible on GPU: three evaluations of one PushT checkpoint gave 0.357, 0.387 and 0.379 success (512 starts),
so a single evaluation carries about ±1.5 percentage points of noise.
