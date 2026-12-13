"""Learned PushT rewards of AIRL, TRIRL and SPIRL checkpoints, as a function MTP can use as its (negative) cost.

Every reward is computed with the algorithm's own network module (trust_region_irl/algorithms/...), on the PushT observation
pusht_mjx gives the policy (PushT.get_observation, 24-D):
    [block pos rel goal (3), block quat conj(goal)*block (4), ee pos rel goal (3), arm q (7), arm qvel (7)]
and the PushT action (2-D, normalised: planar ee velocity / PushT.MAX_SPEED). The modules pick their own inputs from it
(input_indices: on PushT every paper reward is embodiment-free and reads only the block pose, entries 0-6).

The reward returned is the reward PPO retraining trains on (each algorithm's make_reward_function), divided by
entropy_coef, i.e. measured relative to the policy's entropy weight, the scale on which it defines the soft-optimal behaviour:
    SPIRL  r(s)    = theta_corr . z(s)                       z = online SPR encoder of the corrected reward (spirl.make_reward_function_fc)
    AIRL   r(s)    = g(s) / log_pi_weight                    g = state-only reward net of the shaped discriminator (airl_ppo.make_reward_function, shaping 0)
    TRIRL  r(s, a) = sum_j w_j * beta * D_j(s, absorbing=0, a)   the exact corrected reward over the saved discriminator buffer,
                                                             TRIRL's own correction (trirl_ppo.make_reward_function); w_j folds the
                                                             recursion corr <- (1 - step_j) corr + step_j beta D_j, step_j = eps / (1 + eta_j)
For SPIRL this is exactly the cost of experiments/evaluation (theta_corr . z), so its MTP results stay comparable.
"""
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: trust_region_irl

from trust_region_irl.algorithms.airl_ppo.flax_full_jit.discriminator import DiscriminatorShaped
from trust_region_irl.algorithms.spirl.flax_full_jit.byol import BYOL
from trust_region_irl.algorithms.trirl_ppo.flax_full_jit.discriminator import Discriminator

ALGORITHMS = ("airl", "trirl", "spirl")
OBSERVATION_DIM = 24
ACTION_DIM = 2
PUSHT_ENCODER_INPUT_INDICES = tuple(range(7))   # PushT.encoder_input_indices: the block pose, what every embodiment-free reward reads


@dataclass
class LearnedReward:
    algorithm: str             # airl | trirl | spirl
    checkpoint: Path
    fn: Callable               # (observation (24,), action (2,)) -> scalar reward, jit- and vmap-able
    uses_action: bool          # True: the reward reads the action (TRIRL's D(s, a))
    description: str


def algorithm_of(checkpoint):
    """airl | trirl | spirl, from the algorithm name stored in the checkpoint (config_algorithm.json)."""
    name = _read_config(checkpoint)["name"]
    for algorithm, prefix in (("airl", "airl_ppo"), ("trirl", "trirl_ppo."), ("spirl", "spirl")):
        if name.startswith(prefix):
            return algorithm
    raise ValueError(f"{checkpoint} was trained with {name}; only AIRL, TRIRL and SPIRL rewards are supported")


def load_reward(checkpoint, algorithm=None):
    """The learned reward of an AIRL / TRIRL / SPIRL checkpoint (latest.model, best.model or *.model.zip)."""
    checkpoint = Path(checkpoint)
    detected = algorithm_of(checkpoint)
    if algorithm is not None and algorithm != detected:
        raise ValueError(f"{checkpoint} holds a {detected.upper()} reward, not {algorithm.upper()}")
    config = _read_config(checkpoint)
    return {"airl": _airl_reward, "trirl": _trirl_reward, "spirl": _spirl_reward}[detected](checkpoint, config)


# ------------------------------------------------------------------ loading #
def _read_config(checkpoint):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.unpack_archive(str(checkpoint), tmp, "zip")
        return json.load(open(Path(tmp) / "config_algorithm.json"))


def _restore(checkpoint, keys):
    """The checkpoint entries `keys`, exactly as stored, every leaf as a NumPy array (no dummy target needed)."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.unpack_archive(str(checkpoint), tmp, "zip")
        checkpointer = ocp.PyTreeCheckpointer()
        metadata = checkpointer.metadata(tmp)
        metadata = getattr(metadata, "item_metadata", metadata)
        metadata = getattr(metadata, "tree", metadata)
        target = {key: metadata[key] for key in keys}
        restore_args = jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), target)
        return checkpointer.restore(tmp, item=target, restore_args=restore_args, partial_restore=True)


def _input_indices(config, first_kernel, extra_inputs=0):
    """The state entries the reward reads: the env's encoder_input_indices for embodiment-free rewards, else all 24,
    checked against the input size of the network's first layer."""
    embodiment_free = config.get("embodiment_free_reward", False) or config.get("reward_type") == "byol-embodiment-free"
    indices = PUSHT_ENCODER_INPUT_INDICES if embodiment_free else tuple(range(OBSERVATION_DIM))
    expected = len(indices) + extra_inputs
    if first_kernel.shape[0] != expected:
        raise ValueError(f"the reward network takes {first_kernel.shape[0]} inputs, expected {expected} "
                         f"({len(indices)} state entries + {extra_inputs})")
    return indices


# ----------------------------------------------------------------- rewards #
def _spirl_reward(checkpoint, config):
    params = {"params": _restore(checkpoint, ["corrected_reward"])["corrected_reward"]["params"]["params"]}
    reward_type = config.get("reward_type")
    first_kernel = params["params"]["online_enc1"]["kernel"]
    if reward_type == "byol-observation-based":
        indices = ()   # BYOL: empty input_indices = the whole observation
        _input_indices({}, first_kernel)
    elif reward_type in ("byol-embodiment-free", "byol-task-based-observation"):   # on PushT both read the block pose (0-6)
        indices = _input_indices({"embodiment_free_reward": True}, first_kernel)
    else:
        raise ValueError(f"unknown SPIRL reward_type {reward_type}")
    # canonical_quat (SPIRL option): the encoder gives the block quaternion (entries 3-6 of its input) the sign with w >= 0
    byol = BYOL(input_indices=indices, quat_index=3 if config.get("canonical_quat", False) else -1)
    params = jax.tree_util.tree_map(jnp.asarray, params)

    def fn(observation, action):
        return byol.apply(params, observation, jnp.zeros(ACTION_DIM), method=byol._reward)   # the action only feeds the SPR predictor, not z

    return LearnedReward("spirl", checkpoint, fn, uses_action=False,
                         description=f"SPIRL theta_corr . z(s), {reward_type}, input {len(indices) or OBSERVATION_DIM}-D")


def _airl_reward(checkpoint, config):
    params = {"params": _restore(checkpoint, ["discriminator"])["discriminator"]["params"]["params"]}
    indices = _input_indices(config, params["params"]["gnet_dense1"]["kernel"])
    disc = DiscriminatorShaped(handle_absorbing_states=bool(config["handle_absorbing_states"]), gamma=config["gamma"],
                               input_indices=indices)
    log_pi_weight = float(config.get("log_pi_weight", 1.0))
    params = jax.tree_util.tree_map(jnp.asarray, params)

    def fn(observation, action):
        # shaping 0: f = g(s), without gamma h(s') - h(s) and -log pi, as airl_ppo.make_reward_function (next state unused)
        g = disc.apply(params, observation[None], action[None], observation[None], jnp.zeros(1), 0.0, shaping=0.0)
        return g[0] / log_pi_weight

    return LearnedReward("airl", checkpoint, fn, uses_action=False,
                         description=f"AIRL g(s) / log_pi_weight ({log_pi_weight}), input {len(indices)}-D")


def trirl_buffer_weights(disc_buffer_n, etas, capacity, epsilon):
    """Level and per-discriminator weights w_j of TRIRL's corrected reward over the saved buffer, as
    trirl_ppo.make_reward_function sets the correction up (maximum_eta: one eta per entry):
        corr = 0; for j < level: corr = (1 - step_j) corr + step_j beta D_j,  step_j = eps / (1 + max(eta_j, 0))
    = beta sum_j w_j D_j with w_j = step_j prod_{j < k < level} (1 - step_k).
    Returns (roll, level, weights): roll = the buffer is full, so its oldest discriminator is rolled to the end and left out."""
    level = int(min(int(disc_buffer_n), capacity))
    etas_saved = np.max(np.asarray(etas).reshape(np.asarray(etas).shape[0], -1), axis=1)   # one eta per entry
    roll = level >= capacity
    if roll:
        level = capacity - 1
    etas_per_entry = np.concatenate([etas_saved, np.zeros(capacity - etas_saved.shape[0], etas_saved.dtype)])
    steps = epsilon / (1.0 + np.clip(etas_per_entry[:level].astype(np.float64), 0.0, None))
    weights = np.zeros(capacity)
    later = 1.0
    for j in range(level - 1, -1, -1):
        weights[j] = steps[j] * later
        later *= 1.0 - steps[j]
    return roll, level, weights


def _trirl_reward(checkpoint, config):
    if config.get("reward_fn_approximator", False):
        raise NotImplementedError("TRIRL checkpoints with reward_fn_approximator=True hold no discriminator buffer")
    if not config.get("maximum_eta", True):
        raise NotImplementedError("only TRIRL's maximum_eta correction (its default) is supported")
    stored = _restore(checkpoint, ["disc_buffer", "etas_buffer"])
    buffer_params = {"params": stored["disc_buffer"]["params"]["params"]["params"]}   # the buffer holds TrainStates
    capacity = int(jax.tree_util.tree_leaves(buffer_params)[0].shape[0])
    roll, level, weights = trirl_buffer_weights(stored["disc_buffer"]["n"], stored["etas_buffer"]["etas"], capacity,
                                                float(config["epsilon"]))
    if roll:
        buffer_params = jax.tree_util.tree_map(lambda x: np.roll(x, -1, axis=0), buffer_params)
    handle_absorbing = bool(config["handle_absorbing_states"])
    indices = _input_indices(config, buffer_params["params"]["Dense_0"]["kernel"][0],
                             extra_inputs=ACTION_DIM + int(handle_absorbing))
    disc = Discriminator(handle_absorbing_states=handle_absorbing, hidden_dims=config["disc_hidden_dims"], input_indices=indices)
    beta = 1.0 / float(config["entropy_coef"])
    keep = np.nonzero(weights > 0.0)[0]   # entries past level have weight 0
    buffer_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x[keep]), buffer_params)
    weights = jnp.asarray(weights[keep], dtype=jnp.float32)

    def fn(observation, action):
        d = jax.vmap(lambda p: disc.apply(p, observation, action, observation, jnp.zeros(1))[0])(buffer_params)   # absorbing = 0: MTP never plans through an episode end
        return beta * jnp.dot(weights, d)

    return LearnedReward("trirl", checkpoint, fn, uses_action=True,
                         description=f"TRIRL corrected reward over {level} buffered discriminators, input "
                                     f"{len(indices)}-D state + {'absorbing + ' if handle_absorbing else ''}2-D action")
