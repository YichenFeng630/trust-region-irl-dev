"""Metrics computed but not logged (W&B, TensorBoard, console): constant or duplicated under the paper settings, so the
logging cards stay readable. Checked by the log() method of SPIRL, AIRL, TRIRL and the KL retraining."""

HIDDEN_METRICS = {
    # pizza (flat task, fixed pizza, start at the centre: no lift-off, touchdown, off-pizza or still ending)
    "rollout/lift_step", "rollout/lifted", "rollout/clean_finish", "rollout/touchdown_step", "rollout/left_pizza", "rollout/still_end",
    "env_info/lifted", "env_info/touched_down", "env_info/pizza_R",   # constant
    "rollout/task_err", "env_info/task_err", "eval/task_err",          # = 1 - coverage
    "rollout/success_clean", "env_info/is_success",                   # = is_success x (not wandered off) / per-step copy of is_success
    "rollout/episode_length_all",                                     # = episode_length (fixed horizon)
    # PushT
    "env_info/reward_dist", "env_info/reward_orient",                 # = -pos_err, -orient_err
    "env_info/reward_ctrl",                                           # not part of any reward
    # ball balancing
    "rollout/goal_family", "env_info/goal_speed",                     # an average family index; a goal-path detail
    # algorithms
    "steps/nr_updates",                                               # = env steps / batch (steps/nr_env_steps is the x-axis)
    "policy_kl/eta_times_update_kl",                                  # = correction/eta x policy_kl/update_kl
    "loss/encoder_switch",                                            # constant after the warm-up (0 steps by default)
}
HIDDEN_PREFIXES = ("loss/byol_step_",)                                # the per-prediction-step SPR losses; loss/byol_loss is their mean


def hidden(name):
    return name in HIDDEN_METRICS or name.startswith(HIDDEN_PREFIXES)
