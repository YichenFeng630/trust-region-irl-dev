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
    # Visual PushT (camera.py): a fixed ZED X-style camera on a tripod at the table edge opposite the FR3 base. Off = the paper's
    # state-only model, unchanged; on adds rendering only (the physics stays identical).
    config.camera = False
    config.camera_distance = 0.55      # m, horizontal distance from the goal, on the side away from the FR3 base
    config.camera_height = 0.487       # m above the table top: 40 deg down to the goal. Steeper views let the hand hide the T at
                                       # the goal (scripts/visual/viewpoint_screen.py, 2026-12-06: final states half hidden 1.5 % at
                                       # 40 deg vs 16 % at 53 deg)
    config.camera_azimuth_deg = 0.0    # rotation about the vertical through the goal; 0 = straight across from the base
    config.camera_intrinsics = ""      # "fx,fy,cx,cy" (pixels, OpenCV) at camera_full_res; "" = nominal ZED X 2.2 mm (80 deg vertical)
    config.camera_full_res = "1920,1200"   # ZED X HD1200 left image
    config.window_half_extent = 0.35   # m, the reward window shows goal +- this horizontally (the start poses are within 0.2 m)
    config.window_res = "192,96"       # reward window pixels: "N" (square) or "W,H" (the window keeps that aspect). Seen from
                                       # 40 deg the workspace is ~2:1; 192x96 read the T best of 128x64, 96x96, 128x128, 192x96
                                       # (scripts/visual/window_probe.py, 2026-12-06: near-goal yaw error p90 0.056 rad)
    config.camera_goal_marker = "flat"  # flat: an opaque 1 mm T on the table (a printed target) | hidden. MJX-Warp ignores alpha
    """
    Example usage for success threshold values and fractions:
    In the default values, 0.5 will be the success threshold for the first 20% of training steps and 0.05 for the last 40% of training steps.
    """

    return config
