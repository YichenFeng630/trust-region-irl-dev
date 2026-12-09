"""Feature table plumbing, deterministic (GPU): what visual SPIRL hands the discriminator, against the state version, on one
fixed rollout. Whole SPIRL runs cannot be compared bit for bit: Warp's physics differs from run to run in the last digits (12-09:
the first pretraining BYOL loss of two runs of the same code, 1.77762 and 1.77800).

One rollout of --nr-envs envs x --nr-steps steps (random actions) with a short horizon, so episodes end inside it; the expert
data. With the identity featurizer (features = observations), every discriminator input of the visual path must equal the
state path's bit for bit:
  states       feature_table.build: features of the states == the states
  next states  == the next states (actual_next_observation), also at episode ends and the last step; with one block
               enough and with one too small (the full fallback)
  expert       featurize_all(expert states / next states) == the expert data
  windows      data_utils.byol_windows(gather=True) per minibatch == byol_windows(gather=False) (materialised): agent and
               expert next-state windows, action windows and weights, for every minibatch of one epoch
SPIRL calls these same functions (spirl.py: disc_inputs, byol_windows), and the discriminator code is unchanged.

  python scripts/visual/feature_table_check.py
"""
import argparse
import json

import numpy as np
import jax
import jax.numpy as jnp

from trust_region_irl.algorithms.spirl.flax_full_jit.data_utils import prepare_expert_data, byol_windows
from trust_region_irl.environments.pusht_mjx.environment import PushT
from trust_region_irl.visual import feature_table

DATA = "trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nr-envs", type=int, default=1024)
    p.add_argument("--nr-steps", type=int, default=32)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--out", default="")
    args = p.parse_args()
    N, T, k = args.nr_envs, args.nr_steps, args.k

    env = PushT(render=False, impl="warp", nr_envs=N, horizon=args.horizon)
    key = jax.random.PRNGKey(0)
    state = env.reset(jax.random.split(key, N), False)

    def step(carry, _):
        s, kk = carry
        kk, sub = jax.random.split(kk)
        obs = s.next_observation
        s = env.step(s, jax.random.uniform(sub, (N, 2), minval=-1.0, maxval=1.0))
        return (s, kk), (obs, s.actual_next_observation, s.terminated | s.truncated, jax.random.normal(sub, (N, 2)))
    _, (states, next_states, dones, actions) = jax.jit(lambda s, kk: jax.lax.scan(step, (s, kk), None, T))(state, key)
    report = {"episode_ends": int(dones.sum()), "rollout": [T, N]}

    identity = lambda o: o
    checks = {}
    for name, cap in (("buffer", 8 * args.chunk), ("multi_block", args.chunk)):
        f, f_next, info = jax.jit(lambda s, ns, d, cap=cap: feature_table.build(identity, args.chunk, s, ns, d, cap))(states, next_states, dones)
        checks[f"states_{name}"] = bool(np.array_equal(np.asarray(f), np.asarray(states)))
        checks[f"next_states_{name}"] = bool(np.array_equal(np.asarray(f_next), np.asarray(next_states)))
        report[f"{name}_next_rendered"], report[f"{name}_overflow"] = int(info["n_next_rendered"]), bool(info["overflow"])

    data = prepare_expert_data(DATA)
    e_s, e_ns, e_a, e_abs = (jnp.asarray(data[x]) for x in ("states", "next_states", "actions", "absorbing"))
    fe = jax.jit(lambda o: feature_table.featurize_all(identity, args.chunk, o))
    checks["expert_states"] = bool(np.array_equal(np.asarray(fe(e_s)), np.asarray(e_s)))
    checks["expert_next_states"] = bool(np.array_equal(np.asarray(fe(e_ns)), np.asarray(e_ns)))

    batch = T * N
    expert_idx = jax.random.randint(jax.random.PRNGKey(1), (batch,), 0, e_s.shape[0])
    perm = jax.random.permutation(jax.random.PRNGKey(2), batch)[: (batch // args.minibatch) * args.minibatch].reshape(-1, args.minibatch)

    def windows(gather):
        aw, ag, w, eaw, eg, ew = byol_windows(gather, actions, next_states, dones, e_a, e_ns, e_abs, expert_idx, k)
        return aw, jax.lax.map(ag, perm), w, eaw, jax.lax.map(eg, perm), ew
    ref = jax.jit(lambda: windows(False))()
    got = jax.jit(lambda: windows(True))()
    for name, a, b in zip(("agent_action_windows", "agent_next_windows", "agent_weights", "expert_action_windows",
                           "expert_next_windows", "expert_weights"), ref, got):
        checks[name] = bool(np.array_equal(np.asarray(a), np.asarray(b)))
    report["checks"] = checks
    report["pass"] = all(checks.values()) and report["episode_ends"] > 0 and report["multi_block_overflow"] and not report["buffer_overflow"]
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
