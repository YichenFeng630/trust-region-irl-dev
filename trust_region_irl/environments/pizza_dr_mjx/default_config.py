from ml_collections import config_dict


def get_config(environment_name):
    config = config_dict.ConfigDict()
    # Paper runs (rss_abs) use the fixed pizza: one pizza (centre on the start-table pose nearest (0.55, 0), R 15 cm), the tool
    # starts at its centre and spreads from step 0, flat task, crust and off-pizza rings, no pizza centre/radius in the observation
    config.name = environment_name
    config.seed = 1
    config.nr_envs = 64
    config.render = False
    config.device = "gpu"
    config.copy_train_env_for_eval = True
    config.horizon = 800               # steps at 20 Hz (40 s): travel, touchdown, spiral of the largest pizza, lift-off
    config.success_threshold = 0.90    # sauce-area coverage counted as success (evaluation metric)
    config.end_on_success = False      # True: end the episode at success (False: fixed horizon, no termination bias)
    config.wander_margin = 0.0         # 0 = env default (m beyond the rim, after touchdown)
    config.wander_hold_s = 0.0         # 0 = env default
    config.impl = "warp"               # MJX backend: warp (paper: all runs) | jax (MuJoCo 3.6, see requirements.txt)
    config.contacts_per_env = 64       # warp only: contact slots per env in the shared contact pools
    config.ls_iterations = 0           # >0: override the solver linesearch iterations
    config.obs_mode = "xy_rings_nopizza"  # full (212, with the tool position) | grid_only (257, no tool position; crust and off-pizza rings added) | grid_ee (259: grid_only + tool x, y for the policy and critic only)
    config.off_pizza_terminates = False  # True: touching the off-pizza ring ends the episode as a failure (terminated), not a cut
    config.flat_start = "pizza"  # task_mode=flat: tool start region, sauce (inside the sauce disc) | pizza (anywhere on the pizza, as the lift starts)
    config.flat_spread_from_centre = True  # task_mode=flat: True = go to the centre first without spreading (as lift mode's travel), spread from there
    config.flat_end_on_still = False   # task_mode=flat: True = the episode ends after 0.5 s of standing still while spreading (lift mode's lift-off signal)
    config.fixed_pizza = "0.5498259,-0.00389895,0.15"  # "cx,cy,R" (m): the same pizza in every episode; "" = a random pizza per episode
    config.start_at_centre = True  # True: the tool starts at the pizza centre in every episode (closest start-table pose)
    config.task_mode = "flat"  # lift (travel, touchdown, spiral, lift-off) | flat (start on the sauce at the spreading height, no lift-off)
    return config
