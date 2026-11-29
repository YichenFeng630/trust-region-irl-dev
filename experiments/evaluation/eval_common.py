"""Shared parts of the final evaluation (final_eval.py): checkpoint lookup, the env as the run used it, the policy step."""
import os
import shlex
import sys
import types
from importlib import import_module
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") else "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax

from plot_rewards import load_checkpoint   # noqa: F401  (re-exported for the task evaluators)


def find_checkpoint(models_dir, name):
    """<models_dir>/<name>.model.zip (SPIRL, retraining) or <name>.model (AIRL, TRIRL), or an explicit file name."""
    for candidate in (f"{name}.model.zip", f"{name}.model", name):
        if (Path(models_dir) / candidate).is_file():
            return Path(models_dir) / candidate
    return None


def parse_env_args(env_args):
    """'--environment.friction=0.05 --environment.horizon=300' -> {'friction': '0.05', 'horizon': '300'} (the job's ENV_ARGS)."""
    out = {}
    for token in shlex.split(env_args or ""):
        if token.startswith("--environment.") and "=" in token:
            key, value = token[len("--environment."):].split("=", 1)
            out[key] = value
    return out


def _cast(value, like):
    if isinstance(like, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(like, int):
        return int(float(value))
    if isinstance(like, float):
        return float(value)
    return value


def build_env(env_name, env_args, nr_envs):
    """The env as the run used it: its default_config, the job's --environment.* overrides, nr_envs eval episodes in parallel."""
    config = import_module(f"trust_region_irl.environments.{env_name}.default_config").get_config(env_name)
    for key, value in parse_env_args(env_args).items():
        if key in config:
            config[key] = _cast(value, config[key])
    config.nr_envs = nr_envs
    config.render = False
    config.copy_train_env_for_eval = True
    env, _ = import_module(f"trust_region_irl.environments.{env_name}.create_env").create_train_and_eval_env(types.SimpleNamespace(environment=config))
    env.general_properties = import_module(f"trust_region_irl.environments.{env_name}.general_properties").GeneralProperties
    return env, config


def make_policy_step(env, config, policy_params):
    """Jitted state -> state stepping every env with the policy mean; the policy is built by the checkpoint's own algorithm."""
    algo = import_module(f"trust_region_irl.algorithms.{config['name']}.policy")
    cfg = types.SimpleNamespace(algorithm=types.SimpleNamespace(std_dev=config["std_dev"], action_clipping_and_rescaling=config["action_clipping_and_rescaling"]))
    policy, get_processed_action = algo.get_policy(cfg, env)

    @jax.jit
    def step(state):
        action_mean, _ = policy.apply(policy_params, state.next_observation)
        return env.step(state, get_processed_action(action_mean))
    return step
