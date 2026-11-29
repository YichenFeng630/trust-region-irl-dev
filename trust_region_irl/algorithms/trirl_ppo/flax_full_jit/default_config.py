from ml_collections import config_dict


def get_config(algorithm_name):
    config = config_dict.ConfigDict()

    config.name = algorithm_name
    # PPO settings and the shared IRL settings (discriminator LR and epochs, gradient penalty, eta) = SPIRL's, so the three algorithms differ only in the reward learning

    config.device = "gpu"  # cpu, gpu
    config.nr_parallel_seeds = 1
    config.total_timesteps = 400e6      # paper protocol (docs/paper_experiments.md): IRL training 400M env steps for every task and algorithm
    config.learning_rate = 4e-4
    config.anneal_learning_rate = True
    config.nr_steps = 128
    config.nr_epochs = 10
    config.minibatch_size = 512
    config.gamma = 0.99
    config.gae_lambda = 0.95
    config.clip_range = 0.2
    config.entropy_coef = 0.001
    config.critic_coef = 1.0
    config.max_grad_norm = 5.0
    config.std_dev = 0.4
    config.action_clipping_and_rescaling = False
    config.evaluation_and_save_frequency = 5242880  # env steps between deterministic evaluations and saves (10 updates at 4096 envs x 128 steps; must be a multiple of nr_envs * nr_steps); -1 to disable
    config.save_every_env_steps = 0  # paper protocol: only latest and best checkpoints (user, 2026-11-29); > 0: also keep one every this many env steps (models/step_<M>M.model)
    config.evaluation_active = True
    # Discriminator architecture: comma-separated hidden layer widths (as boltzmann_hidden_dims in trirl_ppo_fb)
    config.disc_hidden_dims = "512,256"
    config.learning_rate_disc = 1e-4
    config.nr_epochs_disc = 10
    config.nr_disc_steps = -1   # > 0: discriminator gradient steps per iteration (each on a fresh minibatch of minibatch_size agent + expert samples); <= 0: nr_epochs_disc full passes (10,240 steps at 4096 envs x 128 steps, minibatch 512)
    config.env_reward_frac = 0.0
    config.data_path = "../trirl_dataset/rl_expert/Ant-v5_30_PPO.npz"

    config.gp_lambda = 0.5
    config.gp_alpha = 0.5
    config.handle_absorbing_states = True
    config.embodiment_free_reward = True   # the reward sees the env's encoder_input_indices (no arm joints, as SPIRL's reward); the policy and critic keep the full observation

    config.epsilon = 0.2
    config.disc_buffer_capacity = 100
    config.chunk_size = 2   # discriminators re-scored at once in the reward correction: memory ~ chunk_size x nr_envs x nr_steps x 512 x 4 B (2.1 GB at 4096 x 128); 10 (old default, sized for 10 steps per env) needs 10.7 GB and runs out of memory
    config.init_eta = 30.0
    config.const_eta = False
    config.retraining = False   # test mode: PPO from scratch on the frozen corrected reward (discriminator buffer) of the loaded checkpoint
    config.beta = float(1/config.entropy_coef)
    config.nr_epochs_rew = 30
    config.learning_rate_reward_fn = 5e-5
    config.reward_fn_approximator = False

    return config
