"""Offline check of frozen TRIRL rewards on Balance-FR3: what the reward that PPO retraining uses gives to the expert's
states, to the states of a few policies and to the observation at which the ball is lost, and which of these policies the
reward prefers.

Reward as in retraining (ppo_retraining_curriculum with make_reward_function_fc): r(s) = entropy_coef * z(s) . theta, with
the encoder and theta of the checkpoint's corrected reward. Return J of an episode, discounted from its start, with
retraining's absorbing-state rule: if the ball is lost at step T (lost_terminates=True), J = sum_{t<=T} gamma^t r(s_t)
+ gamma^T * gamma / (1 - gamma) * (r(s_lost) + entropy_coef * H_terminal); an episode that reaches the horizon is
bootstrapped with the mean reward of its last 20 steps. Policies act with their mean action. The policy entropy bonus of
PPO is left out (about entropy_coef per step).

    python scripts/balance/reward_check.py OUT.json --run NAME TRIRL_CKPT [RETRAINED_CKPT ...] [--run ...]
        [--data trirl_dataset/rl_expert/balance_fr3_varied_300_hist.npz] [--n 1024] [--lost-terminates 1]
"""
import argparse
import json
import shutil
import tempfile

import numpy as np
import jax
import jax.numpy as jnp
import orbax.checkpoint

from trust_region_irl.environments.balance_fr3_mjx.environment import BalanceFR3
from trust_region_irl.algorithms.trirl_ppo_spr.flax_full_jit.policy import Policy
from trust_region_irl.algorithms.trirl_ppo_spr.flax_full_jit.byol import BYOL
from trust_region_irl.policy_checkpoint import load_policy_params

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--run", nargs="+", action="append", required=True, metavar="NAME CKPT",
                    help="name, TRIRL checkpoint (reward and TRIRL policy), then any retrained policy checkpoints")
parser.add_argument("--data", default="trirl_dataset/rl_expert/balance_fr3_varied_300_hist.npz")
parser.add_argument("--n", type=int, default=1024)
parser.add_argument("--impl", default="warp")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--lost-terminates", type=int, default=1)
args = parser.parse_args()


def load_checkpoint(path):
    tmp = tempfile.mkdtemp()
    try:
        shutil.unpack_archive(path, tmp, "zip")
        cfg = json.load(open(f"{tmp}/config_algorithm.json"))
        checkpointer = orbax.checkpoint.PyTreeCheckpointer()
        meta = checkpointer.metadata(tmp)
        meta = getattr(meta, "item_metadata", meta)
        meta = getattr(meta, "tree", meta)
        restore_args = jax.tree.map(lambda _: orbax.checkpoint.RestoreArgs(restore_type=np.ndarray), meta)
        checkpoint = checkpointer.restore(tmp, restore_args=restore_args)
    finally:
        shutil.rmtree(tmp)
    return checkpoint, cfg


env = BalanceFR3(render=False, nr_envs=args.n, impl=args.impl, obs_mode="positions_history",
                 lost_terminates=bool(args.lost_terminates))
H = env.horizon
byol = BYOL(input_indices=tuple(int(i) for i in env.encoder_input_indices))
policy = Policy((2,), 1.0, jnp.arange(env.single_observation_space.shape[0]))
H_TERMINAL = float(np.sum(np.log(env.single_action_space.high - env.single_action_space.low)))


@jax.jit
def logit(reward_params, s):
    return byol.apply(reward_params, s, jnp.zeros(s.shape[:-1] + (2,)), method=byol._reward)


def rollout(act):
    @jax.jit
    def run(params, keys):
        s0 = env.reset(keys, True)
        def step(s, _):
            o = s.next_observation
            s2 = env.step(s, act(params, o))
            return s2, dict(obs=o, next_obs=s2.actual_next_observation, term=s2.terminated, trunc=s2.truncated,
                            dist=s2.info["env_info/goal_dist"], lost=s2.info["env_info/ball_lost"])
        return jax.lax.scan(step, s0, None, length=H)[1]
    return run


run_zero = rollout(lambda p, o: jnp.zeros(o.shape[:-1] + (2,)))
run_policy = rollout(lambda p, o: policy.apply(p, o)[0])
keys = jax.random.split(jax.random.PRNGKey(args.seed), args.n)
recs = {"zero action": {k: np.asarray(v) for k, v in run_zero(None, keys).items()}}

data = np.load(args.data)
T_e = int(data["episode_lengths"][0])
expert_states = data["states"]


def q(x):
    return {f"p{p}": float(np.percentile(x, p)) for p in (5, 50, 95)}


def episode_stats(rec, r_fn, gamma, c):
    """rec: rollout arrays (time, envs, ...); first episode of every env only."""
    term, trunc = rec["term"].astype(bool), rec["trunc"].astype(bool)
    done = term | trunc
    T = np.where(done.any(0), done.argmax(0), H - 1)                # last step of the first episode
    lost = term[T, np.arange(done.shape[1])]                       # the episode ended by losing the ball
    r = r_fn(rec["obs"])                                            # (time, envs)
    alive = np.arange(H)[:, None] <= T[None]
    disc = gamma ** np.arange(H)[:, None]
    J = (disc * r * alive).sum(0)
    r_lost = r_fn(rec["next_obs"][T, np.arange(done.shape[1])])     # reward of the observation after the last step
    last20 = np.array([r[max(0, t - 19):t + 1, i].mean() for i, t in enumerate(T)])
    J = J + np.where(lost, gamma ** T * gamma / (1 - gamma) * (r_lost + c), gamma ** (T + 1) * last20 / (1 - gamma))
    dist = (rec["dist"] * alive).sum(0) / alive.sum(0)
    ball_lost = (rec["lost"] * alive).max(0) > 0.5                  # ball lost at some point (also without termination)
    out = dict(ball_lost=float(ball_lost.mean()), terminated=float(lost.mean()), episode_length=float((T + 1).mean()), J=float(J.mean()),
               r_alive=float(r[alive].mean()), goal_dist_cm=float(100 * dist.mean()))
    if lost.any():
        out.update(r_lost_obs=float(r_lost[lost].mean()), r_last5_before_loss=float(np.mean([r[max(0, t - 4):t + 1, i].mean() for i, t in enumerate(T) if lost[i]])))
    if (~lost).any():
        out["J_kept_ball"] = float(J[~lost].mean())
    if lost.any():
        out["J_lost_ball"] = float(J[lost].mean())
    return out


results = {"lost_terminates": bool(args.lost_terminates), "n": args.n}
for spec in args.run:
    name, trirl_ckpt, retrained = spec[0], spec[1], spec[2:]
    ck, cfg = load_checkpoint(trirl_ckpt)
    reward_params = ck["corrected_reward"]["params"]
    ent, gamma = float(cfg["entropy_coef"]), float(cfg["gamma"])
    c = ent * H_TERMINAL

    def r_fn(s, reward_params=reward_params, ent=ent):
        s = np.asarray(s); flat = s.reshape(-1, s.shape[-1])
        out = np.concatenate([np.asarray(logit(reward_params, jnp.asarray(flat[i:i + 65536]))) for i in range(0, len(flat), 65536)])
        return ent * out.reshape(s.shape[:-1])

    r_exp = r_fn(expert_states).reshape(-1, T_e)                     # (episodes, time)
    disc = gamma ** np.arange(T_e)
    J_exp = (r_exp * disc).sum(1) + gamma ** T_e * r_exp[:, -20:].mean(1) / (1 - gamma)
    res = {"checkpoint": trirl_ckpt, "theta_norm": float(np.linalg.norm(reward_params["params"]["theta"])),
           "expert": dict(r=float(r_exp.mean()), **q(r_exp), J=float(J_exp.mean())), "policies": {}}
    recs_run = dict(recs)
    recs_run["TRIRL policy"] = {k: np.asarray(v) for k, v in run_policy(load_policy_params(trirl_ckpt), keys).items()}
    for p in retrained:
        recs_run[f"retrained {p.split('/models/')[0].split('/')[-1]}"] = {k: np.asarray(v) for k, v in run_policy(load_policy_params(p), keys).items()}
    for pname, rec in recs_run.items():
        res["policies"][pname] = episode_stats(rec, r_fn, gamma, c)
    results[name] = res
    print(f"\n== {name}  (reward per step = {ent} * z.theta; expert r mean {res['expert']['r']:.4f} "
          f"[p5 {res['expert']['p5']:.4f}, p95 {res['expert']['p95']:.4f}], expert J {res['expert']['J']:.2f})", flush=True)
    for pname, s in res["policies"].items():
        extra = f" | r(lost obs) {s['r_lost_obs']:.4f}, r(last 5 before) {s['r_last5_before_loss']:.4f}" if "r_lost_obs" in s else ""
        print(f"  {pname:60s} lost {100 * s['ball_lost']:5.1f}%  len {s['episode_length']:5.1f}  dist {s['goal_dist_cm']:6.2f} cm  "
              f"r(alive) {s['r_alive']:.4f}  J {s['J']:7.2f}{extra}", flush=True)
json.dump(results, open(args.out, "w"), indent=1)
print("wrote", args.out)
