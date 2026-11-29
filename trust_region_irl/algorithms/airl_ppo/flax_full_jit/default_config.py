from ml_collections import config_dict


def get_config(algorithm_name):
    config = config_dict.ConfigDict()

    config.name = algorithm_name
    # PPO settings and the shared IRL settings (discriminator LR and epochs, gradient penalty, eta) = SPIRL's, so the three algorithms differ only in the reward learning
    # AIRL as in RL-X (rl_x/algorithms/airl_ppo/flax_full_jit, origin/master 0ff04fe) plus the paper protocol (docs/paper_experiments.md)

    config.device = "gpu"  # cpu, gpu
    config.nr_parallel_seeds = 1
    config.total_timesteps = 400e6      # paper protocol: IRL training 400M env steps for every task and algorithm (RL-X: 100e6)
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
    config.learning_rate_disc = 1e-4
    config.nr_epochs_disc = 10
    config.nr_disc_steps = -1   # > 0: discriminator gradient steps per iteration (each on a fresh minibatch of minibatch_size agent + expert samples); <= 0: nr_epochs_disc full passes (10,240 steps at 4096 envs x 128 steps, minibatch 512)
    config.env_reward_frac = 0.0
    config.data_path = "../trirl_dataset/rl_expert/Ant-v5_30_PPO.npz"

    config.gp_lambda = 0.5
    config.gp_alpha = 0.5
    config.handle_absorbing_states = True
    config.log_pi_weight = 1.0   # w in the policy reward f - w log pi; the discriminator always uses f - log pi (1.0 = RL-X / TRIRL paper code; the original AIRL code used 0.1)
    config.max_std_dev = 1.0     # > 0: the learnable policy std is projected to at most this after every update (actions are clipped to [-1, 1], so with w > 0 -log pi could otherwise grow without bound); <= 0: no cap
    config.terminal_tail = "single"   # absorbing-state reward after an episode ends: single = g(s') counted once (bug fix, Yichen Feng's baselines-dp-airl) | double = RL-X (g(s') ~10,000x in the policy return vs 99x in the discriminator loss)
    config.embodiment_free_reward = True   # the reward sees the env's encoder_input_indices (no arm joints, as SPIRL's reward); the policy and critic keep the full observation

    # Retraining: KL trust-region PPO from scratch on the frozen learned reward g(s) of a checkpoint (test mode, retraining=True)
    config.retraining = False
    config.init_eta = 5.0               # KL trust-region weight at the start of retraining (decays linearly to 0); paper protocol: 5
    config.const_eta = False

    return config
