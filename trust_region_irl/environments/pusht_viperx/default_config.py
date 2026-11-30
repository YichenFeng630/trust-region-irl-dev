from ml_collections import config_dict


def get_config(environment_name):
    config = config_dict.ConfigDict()

    config.name = environment_name

    config.seed = 1
    config.nr_envs = 64
    config.render = False
    config.device = "gpu"
    config.copy_train_env_for_eval = True
    config.reward_style = "mtp_cost"  # env reward (training/eval return; IRL does not train on it): mtp_cost = -(MTP expert cost) | dense = -(pos + orient error) | sparse
    config.feature_fn = "base"  # IRL feature basis: base | base_rbf | base_without_ctrl | pos_ort | state_action
    config.random_TPos = True   # paper: random T start within 0.2 m of the goal, as the demos (pusht_mtp_random_200_episodes.npz: 200 MTP episodes from random starts up to 0.2 m)
    config.impl = "warp"             # MJX backend: warp (paper: all runs) | jax (warp needs the trirl_warp36 conda env: MuJoCo 3.6, CUDA 12)
    config.contacts_per_env = 64     # warp only: contact slots per env in the shared contact pools (raise for contact-heavy tasks)
    config.ls_iterations = 0         # >0: override the solver linesearch iterations (0 = keep the XML value)
    config.friction = 0.0            # >0: T-block and table sliding friction (0 = XML: block 0.5, table 0.6); transfer experiment: 0.05
    config.success_threshold = 0.05  # Success: position error AND orientation error below this (used when the curriculum is off)
    config.curriculum_success = False  # The success threshold changes over the course of training (trirl_ppo_spr)
    config.success_threshold_values = "0.5,0.25,0.1,0.05" # Success thresholds over the course of training
    config.success_threshold_fractions = "0.2,0.2,0.2,0.4" # How long should each threshold from the training steps
    """
    Example usage for success threshold values and fractions:
    In the default values, 0.5 will be the success threshold for the first 20% of training steps and 0.05 for the last 40% of training steps.
    """

    return config
