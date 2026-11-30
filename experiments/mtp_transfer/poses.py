"""Random T start poses, one per seed, drawn exactly as experiments/evaluation/env_policy.py draws them.

PushT._reset samples the pose (the same sampler as training with random_TPos: disk around the goal, any angle, clear of
the end effector) from PRNGKey(seed). A seed therefore gives the same pose here, in the policy evaluation and for every
checkpoint, whatever other seeds are evaluated with it.
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: trust_region_irl

from trust_region_irl.environments.pusht_mjx.environment import PushT
from trust_region_irl.environments.pusht_viperx.environment import PushTViperX

ENVS = {"fr3": PushT, "viperx": PushTViperX}   # viperx: pusht_viperx's sampler (only starts the ViperX can solve)


def initial_states(env, seeds):
    """Reset one env per seed to a random T pose drawn by PushT._reset from PRNGKey(seed)."""
    keys = jnp.stack([jax.random.PRNGKey(seed) for seed in seeds])
    return jax.vmap(lambda s: env._reset(s, force_random=True))(env.reset(keys, True))


def block_poses(state):
    """(nr, 3) block pose [x, y, angle] of every env, angle in [0, 2 pi)."""
    qpos = np.asarray(state.data.qpos)
    angle = np.mod(2.0 * np.arctan2(qpos[:, 6], qpos[:, 3]), 2.0 * np.pi)  # quat (w, 0, 0, z) about the vertical axis
    return np.stack([qpos[:, 0], qpos[:, 1], angle], axis=1)


def poses_from_seeds(seeds, output_dir=None, robot="fr3"):
    """(len(seeds), 3) start poses [x, y, angle] (world frame), one per seed (strings or ints). With output_dir, also
    saves initial_poses.csv and t_config.npy there (the same files as the policy evaluation)."""
    seeds = [int(s) for s in seeds]
    env = ENVS[robot](render=False, success_threshold=0.0)
    poses = block_poses(initial_states(env, seeds))
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "initial_poses.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["rollout", "pose_seed", "block_x_m", "block_y_m", "block_angle_rad"])
            for i, (x, y, angle) in enumerate(poses):
                writer.writerow([i + 1, seeds[i], f"{x:.5f}", f"{y:.5f}", f"{angle:.5f}"])
        np.save(output_dir / "t_config.npy", poses)
    return poses
