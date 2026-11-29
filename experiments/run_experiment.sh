#!/bin/sh
# Example run: SPIRL (trirl_ppo_spr) on the Push-T task.
# Only values that differ from the default configs are set here:
#   trust_region_irl/algorithms/trirl_ppo_spr/flax_full_jit/default_config.py
#   trust_region_irl/environments/pusht_mjx/default_config.py
# Extra arguments are passed through and override the values below, e.g.
#   ./run_experiment.sh --environment.seed=1 --runner.track_wandb=True
cd "$(dirname "$0")" || exit 1

python experiment.py \
   --algorithm.name="trirl_ppo_spr.flax_full_jit" \
   --algorithm.data_path="../trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz" \
   --algorithm.total_timesteps=10e6 \
   --algorithm.clip_range=0.2 \
   --algorithm.nr_epochs_disc=10 \
   --algorithm.minibatch_size=512 \
   --algorithm.learning_rate_disc=1e-04 \
   --algorithm.epsilon=0.2 \
   --algorithm.init_eta=30.0 \
   --algorithm.gp_lambda=0.5 \
   --algorithm.gae_lambda=0.95 \
   --algorithm.std_dev=0.4 \
   --algorithm.evaluation_and_save_frequency=2097152 \
   --environment.name="pusht_mjx" \
   --environment.nr_envs=4096 \
   --environment.seed=0 \
   --environment.feature_fn="base_without_ctrl" \
   --runner.track_tb=True \
   --runner.track_console=True \
   --runner.exp_name="pusht_spirl_seed0" \
   "$@"
