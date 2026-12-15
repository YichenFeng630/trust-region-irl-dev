from ml_collections import config_dict


def get_config(algorithm_name):
    config = config_dict.ConfigDict()

    config.name = algorithm_name
    # Defaults = the configuration of all SPIRL runs so far plus the paper protocol (docs/paper_experiments.md)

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
    config.evaluation_active = True

    # TRIRL Params
    config.nr_hidden_units_disc = 256
    config.learning_rate_disc = 1e-4
    config.nr_epochs_disc = 10
    config.nr_disc_steps = -1   # > 0: discriminator gradient steps per iteration (each on a fresh minibatch of minibatch_size agent + expert samples); <= 0: nr_epochs_disc full passes (10,240 steps at 4096 envs x 128 steps, minibatch 512)
    config.env_reward_frac = 0.0
    config.data_path = "../trirl_dataset/rl_expert/Ant-v5_30_PPO.npz"

    config.epsilon = 0.2
    config.init_eta = 30.0              # paper protocol: KL trust-region weight of SPIRL training starts at 30 (decays linearly to 0); retraining starts at 5 (retrain_job.sh)
    config.const_eta = False
    config.beta = float(1/config.entropy_coef)
    config.gp_lambda = 0.5
    config.gp_alpha = 0.5

    # BYOL Params
    config.target_momentum = 0.99 # For EMA
    config.pretrain_save_path = ""   # write the pre-trained encoder params to this file after pretraining
    config.pretrain_load_path = ""   # start from a saved pre-trained encoder and skip pretraining (sweeps: one pretraining per task)
    config.pretrain_env_steps = 200e6   # paper protocol: 200M env steps of encoder-only (SPR) pretraining before TRIRL for every task (not counted in total_timesteps)
    config.save_every_env_steps = 0  # paper protocol: only latest and best checkpoints (user, 2026-11-29); > 0: also keep one every this many env steps (models/step_<M>M.model.zip)
    config.warmup_env_steps = 0 # TRIRL steps during which the discriminator loss does not train the encoder
    config.w_disc_loss = 1.0
    config.prediction_steps = 5
    config.spr_learning_mode = "decaying"   # paper protocol (SPIRL default): the SPR networks' step scale falls linearly from 1 to 0 over training | "standard" | "freeze"

    config.canonical_quat = False   # True: the reward encoder gives the block quaternion the sign with w >= 0 (PushT; q and -q are the same rotation). Paper runs: False
    config.reward_probe_every = 0   # > 0: write the reward on fixed T poses (PushT) every this many iterations to <run>/reward_probe (reward_probe.py; diagnostics)

    config.handle_absorbing_states = True
    config.reward_type = 'byol-embodiment-free'   # the reward never sees the arm joints (the policy and critic do)
    config.retraining = False
    # Retraining (retraining=True) with a theta curriculum (ppo_retraining_curriculum): the reward theta follows the training's thetas
    # (models/theta_matrix.npy), each for as many PPO gradient steps as the training used it, then the last one to the end. False: the
    # checkpoint's theta for the whole run (ppo_retraining; paper runs)
    config.retraining_curriculum = False
    config.thetas_path = ""             # the thetas file; "" = theta_matrix.npy next to runner.load_model
    config.curriculum_irl_nr_envs = 0   # nr_envs of the training run (its gradient steps per theta); 0 = the retraining's nr_envs

    # Optional frozen reward exports. Both use the same SPIRL training run.
    config.h5_export = ""  # "", "h5", "channel", or "both"
    config.h5_every = 10
    config.reward_export_npz = ""  # fixed-reward PPO only
    return config
