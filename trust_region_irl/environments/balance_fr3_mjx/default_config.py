from ml_collections import config_dict


def get_config(environment_name):
    config = config_dict.ConfigDict()
    config.name = environment_name
    config.seed = 1
    config.nr_envs = 64
    config.render = False
    config.device = "gpu"
    config.copy_train_env_for_eval = True
    config.horizon = 600               # steps at 20 Hz (30 s, as the 30 s BaMPC demos balance_fr3_varied30s_300_hist.npz); fixed, no early termination
    config.impl = "warp"               # MJX backend: warp (paper: all runs) | jax (MuJoCo 3.6, see requirements.txt)
    config.contacts_per_env = 64       # warp only: contact slots per env in the shared contact pools
    config.obs_mode = "positions_history"   # paper: no ball or plate velocities (43: positions now and one step back, as on the real robot) | full (39, with ball and plate velocities)
    config.reward_style = "bampc_cost"  # env reward (training/eval return; IRL does not train on it): bampc_cost = -(BaMPC cost) | neg_dist = -(xy ball-goal distance)
    config.lost_terminates = True      # paper: losing the ball ends the episode as a failure (terminated); False: the ball loss is only a metric
    # dynamics variants for reward-transfer tests (1.0 = nominal BaMPC task)
    config.ball_mass_scale = 1.0       # ball mass and inertia
    config.tilt_gain_scale = 1.0       # IK: commanded plate tilt rate per unit action
    config.ik_k_pos_scale = 1.0        # IK: plate position hold gain
    config.ik_k_yaw_scale = 1.0        # IK: plate yaw hold gain
    config.ik_damping_scale = 1.0      # IK: damped least-squares regulariser
    return config
