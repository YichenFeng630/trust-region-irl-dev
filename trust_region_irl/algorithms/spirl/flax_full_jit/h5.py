"""Sample raw SPIRL discriminators without changing the reward used for training."""
from pathlib import Path
from flax.core import unfreeze

import jax
import jax.numpy as jnp
import numpy as np


LAYERS = ("online_enc1", "online_enc_norm", "online_enc2", "online_enc3")


def init(params, mode, count):
    """Allocate K networks for H5, constant space for channel merge alone."""
    if mode not in ("h5", "channel", "both") or count < 1:
        raise ValueError("h5_export must be h5, channel or both, with at least one sample")
    params = unfreeze(params)
    state = {"count": jnp.int32(0)}
    if mode in ("h5", "both"):
        member = {k: params[k] for k in (*LAYERS, "theta")}
        state["members"] = jax.tree.map(lambda x: jnp.zeros((count, *x.shape), x.dtype), member)
    if mode in ("channel", "both"):
        width = params["online_enc3"]["kernel"].shape[0]
        zeros = jnp.zeros(width, params["theta"].dtype)
        state["merge"] = dict(encoder=jax.tree.map(jnp.zeros_like, {k: params[k] for k in LAYERS[:-1]}),
                              head=zeros, mass=zeros, weight=jnp.zeros_like(zeros[0]), bias=jnp.zeros_like(zeros[0]))
    return state


def update(state, params, beta):
    # Store beta * theta once. PPO multiplies by entropy_coef on readout.
    params = unfreeze(params)
    head = beta * params["theta"]
    i = state["count"]
    out = {"count": i + 1}
    if "members" in state:
        sample = {k: params[k] for k in LAYERS}
        sample["theta"] = head
        out["members"] = jax.tree.map(lambda a, b: a.at[i].set(b), state["members"], sample)
    if "merge" in state:
        m = state["merge"]
        # Fold the final affine layer into the raw head before weighting hidden channels.
        last = params["online_enc3"]
        w = jnp.dot(last["kernel"], head, precision=jax.lax.Precision.HIGHEST)
        b = jnp.dot(last["bias"], head, precision=jax.lax.Precision.HIGHEST)
        weight = jnp.linalg.norm(w)
        encoder = {}
        for layer, block in m["encoder"].items():
            factor = jnp.abs(w) if layer == "online_enc2" else weight
            encoder[layer] = {k: v + factor * params[layer][k] for k, v in block.items()}
        out["merge"] = dict(encoder=encoder, head=m["head"] + w, bias=m["bias"] + b,
                            mass=m["mass"] + jnp.abs(w), weight=m["weight"] + weight)
    return out


def _merged(m, count, dim):
    enc = {}
    for layer, block in m["encoder"].items():
        mass = m["mass"] if layer == "online_enc2" else m["weight"]
        enc[layer] = {k: v / np.where(mass == 0, 1, mass) for k, v in block.items()}
    # Express the folded scalar readout as an ordinary BYOL reward.
    kernel = np.zeros((len(m["head"]), dim), np.float32)
    kernel[:, 0] = m["head"] / count
    bias = np.zeros(dim, np.float32)
    bias[0] = m["bias"] / count
    enc["online_enc3"] = {"kernel": kernel, "bias": bias}
    enc["theta"] = np.eye(1, dim, dtype=np.float32)[0]
    return jax.tree.map(lambda a: a[None], enc)


def save(directory, state, iterations, module, dim, entropy_coef):
    state = jax.device_get(state)
    if int(state["count"]) != len(iterations):
        raise ValueError("H5 snapshot count mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def write(name, members):
        data = {f"encoder.{layer}.{k}": a for layer in LAYERS for k, a in members[layer].items()}
        data["theta"] = members["theta"]
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Non-finite H5 reward")
        data.update({"meta.iterations": iterations, "meta.quat_start": module.quat_index,
                     "meta.input_indices": np.asarray(module.input_indices, dtype=int),
                     "meta.entropy_coef": entropy_coef, "meta.rule": name})
        np.savez(directory / (name + ".npz"), **data)

    if "members" in state:
        write("h5", state["members"])
    if "merge" in state:
        write("h5_channel_merge", _merged(state["merge"], len(iterations), dim))


def load(path, module, base, entropy_coef):
    """Return a frozen reward in PPO units. Evaluate one member at a time."""
    with np.load(path, allow_pickle=False) as data:
        if int(data["meta.quat_start"]) != module.quat_index:
            raise ValueError("H5 quaternion convention differs from checkpoint")
        if not np.array_equal(data["meta.input_indices"], module.input_indices):
            raise ValueError("H5 input indices differ from checkpoint")
        if not np.isclose(data["meta.entropy_coef"], entropy_coef):
            raise ValueError("H5 entropy coefficient differs from checkpoint")
        members = {layer: {k: data[f"encoder.{layer}.{k}"] for k in base["params"][layer]} for layer in LAYERS}
        members["theta"] = data["theta"]
        count = len(members["theta"])
        if not count:
            raise ValueError("Empty H5 reward")
        for layer, values in members.items():
            for v, target in zip(jax.tree.leaves(values), jax.tree.leaves(base["params"][layer])):
                if v.shape != (count, *target.shape) or not np.isfinite(v).all():
                    raise ValueError(f"Invalid H5 parameters for {layer}")
    members = jax.tree.map(jnp.asarray, members)

    def reward(state, action):
        def score(member):
            params = {**base, "params": {**base["params"], **member}}
            return module.apply(params, state, action, method=module._reward)
        if count == 1:
            return entropy_coef * score(jax.tree.map(lambda a: a[0], members))
        return entropy_coef * jax.lax.map(score, members).mean(axis=0)

    return reward
