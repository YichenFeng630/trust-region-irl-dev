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

    config.handle_absorbing_states = True
    config.reward_type = 'byol-embodiment-free'   # the reward never sees the arm joints (the policy and critic do); byol-visual: the reward reads the camera image (below)

    # Visual reward (reward_type byol-visual, PushT with --environment.camera=True): the discriminator reads features of the
    # rendered reward window from a frozen backbone (trust_region_irl/visual/featurizers.py); policy and critic read the state
    config.visual_backbone = "identity"    # identity (the observation, no rendering: plumbing check) | pool (8x8 average, test) | dinov2_cls | dinov2_pool | dinov2_pca | ae_cnn
    config.visual_backbone_path = ""       # dinov2_*: the converted weights for the window (scripts/visual/dinov2_convert.py); ae_cnn: backbone_screen.py ae_cnn.msgpack
    config.visual_pca_path = ""            # dinov2_pca: mean and components (scripts/visual/backbone_screen.py, backbones_<W>x<H>/dino_pca.npz)
    config.visual_chunk = 1024             # observations rendered and featurized per call (the renderer's worlds)
    config.visual_next_capacity = 20480    # next states at episode ends featurized per block; more needed: more blocks (exact, slower)
    config.visual_matmul_precision = "tensorfloat32"   # the backbone's matmuls (RL-X sets bfloat16 globally); as in the backbone screen
    config.visual_feature_dtype = "float32"   # storage of the feature tables; bfloat16 halves them (needed for 3072-d features on 24 GB)
    config.retraining = False

    return config
