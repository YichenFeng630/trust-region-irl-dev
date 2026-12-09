import numpy as np
import jax
import jax.numpy as jnp


def prepare_expert_data(data_path, cutoff=1):
    dataset = dict()
    expert_files = np.load(data_path)

    def _flatten_feature_array(x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim <= 2:
            return x
        return x.reshape(-1, x.shape[-1])

    def _flatten_scalar_array(x):
        return np.asarray(x, dtype=np.float32).reshape(-1)

    states = _flatten_feature_array(expert_files["states"])
    actions = _flatten_feature_array(expert_files["actions"])

    cutoff = int(states.shape[0] / cutoff)

    dataset["states"] = states[:cutoff]
    dataset["actions"] = actions[:cutoff]
    dataset["next_states"] = _flatten_feature_array(expert_files["next_states"])[:cutoff]
    dataset["absorbing"] = _flatten_scalar_array(expert_files["absorbing"])[:cutoff]

    return dataset


def expert_data_spec(num_samples, state_dim, action_dim):
    """
    Dummy spec for use with full jittting
    """
    return {
        "states": jax.ShapeDtypeStruct(
            shape=(num_samples, state_dim),
            dtype=jnp.float32,
        ),
        "actions": jax.ShapeDtypeStruct(
            shape=(num_samples, action_dim),
            dtype=jnp.float32,
        ),
        "next_states": jax.ShapeDtypeStruct(
            shape=(num_samples, state_dim),
            dtype=jnp.float32,
        ),
        "absorbing": jax.ShapeDtypeStruct(
            shape=(num_samples,),
            dtype=jnp.float32,
        ),
    }

def agent_windows(actions, next_states, dones, k):
    T, N = dones.shape
    idx = jnp.arange(T)[:, None] + jnp.arange(k)[None, :]
    clamped = jnp.minimum(idx, T-1)

    action_windows = jnp.swapaxes(actions[clamped], 1, 2).reshape((T * N, k) + actions.shape[2:])
    next_states_windows = jnp.swapaxes(next_states[clamped], 1, 2).reshape((T * N, k) + next_states.shape[2:])

    in_range = (jnp.arange(T) + k - 1) <= (T - 1)
    crosses_episode_end = jnp.any(dones[clamped[:, :k - 1]], axis=1)

    valid = (in_range[:, None] & ~crosses_episode_end).reshape(-1)

    weight = valid / jnp.maximum(jnp.mean(valid), 1e-8)

    return action_windows, next_states_windows, valid, weight

def expert_windows(expert_actions, expert_next_states, expert_absorbing, expert_idx, k):
    M = expert_absorbing.shape[0]

    idx = expert_idx[:, None] + jnp.arange(k)[None, :]
    clamped = jnp.minimum(idx, M-1)

    action_windows = expert_actions[clamped]
    next_states_windows = expert_next_states[clamped]

    in_range = (expert_idx + k - 1) <= (M - 1)
    crosses_episode_end = jnp.any(expert_absorbing[clamped[:, :k - 1]] > 0, axis=1)

    valid = in_range & ~crosses_episode_end

    weight = valid / jnp.maximum(jnp.mean(valid), 1e-8)

    return action_windows, next_states_windows, valid, weight

def agent_window_index(T, N, k):
    """Row indices into next_states.reshape(T * N, ...) of agent_windows' next-state windows: row t * N + n, step j ->
    next_states[min(t + j, T - 1), n]. Lets a caller gather the windows per minibatch instead of materialising them
    ((T * N, k, D): 32 GB for 524k states x 5 steps x 3072-d image features)."""
    clamped = jnp.minimum(jnp.arange(T)[:, None] + jnp.arange(k)[None, :], T - 1)          # (T, k)
    return (clamped[:, None, :] * N + jnp.arange(N)[None, :, None]).reshape(T * N, k)


def expert_window_index(expert_idx, M, k):
    """Row indices into the expert next states of expert_windows' next-state windows (same clamping)."""
    return jnp.minimum(expert_idx[:, None] + jnp.arange(k)[None, :], M - 1)


def byol_windows(gather, actions, next_states, dones, expert_actions, expert_next_states, expert_absorbing, expert_idx, k):
    """The BYOL k-step windows of an update: (agent action windows, agent next-state window getter, agent weights, expert action
    windows, expert next-state window getter, expert weights). A getter maps minibatch indices to (b, k, ...) next states.
    gather=False: the windows are materialised (agent_windows / expert_windows, the state version). gather=True: next-state
    windows are gathered per minibatch from next_states and expert_next_states (visual features: materialised they would take
    T * N * k * D floats); the values are the same."""
    if not gather:
        aw, nw, _, w = agent_windows(actions, next_states, dones, k)
        eaw, enw, _, ew = expert_windows(expert_actions, expert_next_states, expert_absorbing, expert_idx, k)
        return aw, (lambda mb: nw[mb]), w, eaw, (lambda mb: enw[mb]), ew
    T, N = dones.shape
    M = expert_absorbing.shape[0]
    aw, _, _, w = agent_windows(actions, jnp.zeros((T, N, 1), jnp.float32), dones, k)
    eaw, _, _, ew = expert_windows(expert_actions, jnp.zeros((M, 1), jnp.float32), expert_absorbing, expert_idx, k)
    flat_next, agent_idx = next_states.reshape((T * N,) + next_states.shape[2:]), agent_window_index(T, N, k)
    expert_idx_w = expert_window_index(expert_idx, M, k)
    f32 = lambda x: x.astype(jnp.float32)   # tables may be stored in bfloat16; the losses run in float32
    return aw, (lambda mb: f32(flat_next[agent_idx[mb]])), w, eaw, (lambda mb: f32(expert_next_states[expert_idx_w[mb]])), ew
