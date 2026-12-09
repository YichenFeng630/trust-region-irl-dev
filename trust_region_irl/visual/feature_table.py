"""The per-iteration feature table of visual SPIRL: every rollout state is rendered once and passed once through the frozen
backbone; the discriminator, its gradient penalty and the BYOL windows then read features instead of observations.

A rollout (scan over T steps of N envs) gives states s_t (the observations the actions were taken in) and next states
s'_t = actual_next_observation. s'_t equals s_{t+1} except where the episode ended at step t (s'_t is then the true final state,
and s_{t+1} the next episode's start) and at t = T - 1. So the table renders the T * N states, plus only those next states:
their indices are gathered and featurized in blocks of `capacity` (a multiple of the renderer's nworld), as many blocks as
needed (a while loop), and written into the shifted state table. Exact for any number of episode ends; memory: the two tables
and one block. "overflow" in the returned info: more than one block was needed (slower, still exact).
"""
import jax
import jax.numpy as jnp


def next_state_mask(dones):
    """(T, N) bool: next states that are not the following step's state (episode ends, and the last step)."""
    return dones.astype(bool).at[-1].set(True)


def chunked(featurize, chunk, obs):
    """featurize over obs (n, obs_dim) in chunks of `chunk` rows (lax.map, so only one chunk's images exist at a time)."""
    n = obs.shape[0]
    if n % chunk:
        raise ValueError(f"{n} observations are not a multiple of the chunk {chunk}")
    out = jax.lax.map(featurize, obs.reshape((n // chunk, chunk) + obs.shape[1:]))
    return out.reshape((n,) + out.shape[2:])


def build(featurize, chunk, states, next_states, dones, capacity):
    """states, next_states (T, N, obs_dim), dones (T, N) -> (features of states (T, N, D), features of next states (T, N, D),
    info {"n_next_rendered", "overflow"}). featurize: observations (chunk, obs_dim) -> features (chunk, D), e.g. render the
    window and run the frozen backbone. capacity: a multiple of chunk. Traceable."""
    T, N = dones.shape
    n = T * N
    flat = states.reshape((n,) + states.shape[2:])
    f = chunked(featurize, chunk, flat).reshape(T, N, -1)
    need = next_state_mask(dones).reshape(-1)
    count = jnp.sum(need)
    f_next = jnp.concatenate([f[1:], f[-1:]], axis=0).reshape(n, -1)   # s_{t+1}; the needed next states are overwritten below
    flat_next = next_states.reshape((n,) + next_states.shape[2:])
    idx = jnp.nonzero(need, size=n + capacity, fill_value=n)[0]       # the needed rows in order, then padding (n: no row)

    def block(i, table):   # featurize the i-th block of `capacity` needed next states and write them in
        rows = jax.lax.dynamic_slice(idx, (i * capacity,), (capacity,))
        g = chunked(featurize, chunk, flat_next[jnp.minimum(rows, n - 1)])
        return table.at[rows].set(g.astype(table.dtype), mode="drop")

    f_next = jax.lax.fori_loop(0, (count + capacity - 1) // capacity, block, f_next)
    return f, f_next.reshape(T, N, -1), {"n_next_rendered": count, "overflow": count > capacity}


def featurize_all(featurize, chunk, obs):
    """Features of any number of observations (padded to a multiple of chunk), e.g. the expert data once at the start."""
    n = obs.shape[0]
    pad = (-n) % chunk
    if pad:
        obs = jnp.concatenate([obs, jnp.repeat(obs[-1:], pad, axis=0)])
    return chunked(featurize, chunk, obs)[:n]
