"""Synthetic expert demos for pizza_dr_mjx: travel to the centre, (env) touchdown, clockwise centre-out spiral.

Natural ending: the spiral reaches the sauce edge (R - crust), closes one full loop there, slows to a stop, the env
lifts the tool off after 0.5 s standstill, and the tool hovers until the fixed horizon (no early termination).
Every demo is played through the env itself (random pizza position/size and start pose from its reset), so states are
exactly what the agent sees. Spiral pitch, start angle and speed vary per demo so the discriminator cannot memorise
one pattern; the direction is always clockwise. Only demos that run the full horizon, lift off and cover at least the
env's success threshold of the sauce area are kept (no wander-off, no divergence).

Output keys: states, actions, next_states, rewards, absorbing (1 on each demo's last step), episode_lengths, demo_meta
(per demo: cx cy R pitch speed length touchdown_step coverage off_pizza_frac lift_step).

    python scripts/pizza/generate_demos.py OUT.npz N_ENVS ROUNDS [OBS_MODE] [TASK_MODE] [HORIZON]      (e.g. 512 envs x 4 rounds -> about 2,000 demos)

TASK_MODE=flat (env task_mode): no travel height, touchdown or lift-off. The tool starts on the sauce at the spreading
height, goes straight to the centre, spirals out to EDGE_GAP short of the sauce edge (tool edge, so the crust and the
off-pizza ring are never touched), closes one loop there, stops and stands still until the horizon. Kept only with the
whole sauce disc covered (coverage 1.0) and the tool footprint inside the sauce disc at every step. demo_meta columns:
cx cy R pitch speed length centre_step coverage off_pizza_frac stop_step start_x start_y max_r.

OBS_MODE is the env's obs_mode (full, the default, or grid_only). The scripted expert reads the tool position from the
simulator (the same kinematics the observation uses), so the demos are identical in both modes; only the stored
observations differ.
"""
import os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from mujoco import mjx
from trust_region_irl.environments.pizza_dr_mjx.environment import PizzaSpreadDR

OUT, N, ROUNDS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OBS_MODE = sys.argv[4] if len(sys.argv) > 4 else "full"
TASK_MODE = sys.argv[5] if len(sys.argv) > 5 else "lift"
HORIZON = int(sys.argv[6]) if len(sys.argv) > 6 else 800
FLAT = TASK_MODE == "flat"
# flat expert style (env var EXPERT): "strict" = the no-crust expert (tight pitch, edge gap, slowdown, cross-track, coverage 1.0
# and crust untouched required); "a" = the lift-mode expert of pizza_dr_demos_100.npz at constant height (same pitch, final
# loop 0.75 cm into the crust, same path following and acceptance: coverage >= success_threshold), standing still (held) at the end
A_STYLE = FLAT and os.environ.get("EXPERT", "strict") == "a"
STRICT = FLAT and not A_STYLE
SPREAD_FROM_CENTRE = os.environ.get("SPREAD_FROM_CENTRE", "0") == "1"   # flat: coverage only from the centre on (env flat_spread_from_centre)
END_ON_STILL = os.environ.get("END_ON_STILL", "0") == "1"   # flat: the episode (and demo) ends 0.5 s after the expert stops (env flat_end_on_still)
FIXED_PIZZA = os.environ.get("FIXED_PIZZA", "")   # "cx,cy,R": the same pizza in every demo (env fixed_pizza)
START_AT_CENTRE = os.environ.get("START_AT_CENTRE", "0") == "1"   # the tool starts at the pizza centre in every demo (env start_at_centre)
START = os.environ.get("START", "sauce")   # flat: tool start region, "sauce" (inside the sauce disc) or "pizza" (anywhere on the pizza, as the lift starts)
EDGE_GAP = 0.0045           # flat: the outermost loop keeps the tool edge this far inside the sauce edge, m (<= 5 mm still sweeps the outer ring of the smallest pizza)
R_SLOW, SLOW_MIN = 0.05, 0.35   # flat: within R_SLOW of the centre the spiral speed scales down with radius (to SLOW_MIN), so the tight first turns are not cut
WIN_FLAT = 8                # flat: path-index search window (points); the 24-point default spans a whole inner turn and skips it
K_CT = 3.0                  # flat: cross-track gain (1/s) toward the closest path point, against the outward drift on loops
PITCH_FLAT = (0.018, 0.025) # flat: tighter turns, so the few mm the tool runs inside each turn leave no gap between turns
K_HOLD = 3.0                # flat: position hold (1/s) at the stop point while standing still; a zero command lets the tool creep
PITCH = (0.022, 0.030)      # m between spiral turns; <= tool diameter (30 mm) so no gaps
SPEED = (0.18, 0.30)        # m/s along the spiral
TRAVEL_SPEED = 0.25         # m/s to the centre
DS, WIN, LOOK, K_STOP, ARRIVE = 0.004, 24, 4, 2.0, 0.004
env = PizzaSpreadDR(render=False, nr_envs=N, obs_mode=OBS_MODE, task_mode=TASK_MODE, horizon=HORIZON, flat_start=START, flat_spread_from_centre=SPREAD_FROM_CENTRE, flat_end_on_still=END_ON_STILL,
                   fixed_pizza=FIXED_PIZZA, start_at_centre=START_AT_CENTRE)
T = env.horizon

def spiral(c, R, pitch, th0):
    """Clockwise Archimedean spiral from the centre to the sauce edge, then one full loop there, points every DS (world)."""
    r_out = (R - env.CRUST) - (env.TOOL_R + EDGE_GAP if STRICT else 0.5 * env.TOOL_R)
    out, th = [], 0.0
    while True:
        r = pitch * th / (2 * np.pi)
        if r >= r_out: break
        out.append(c + r * np.array([np.cos(th0 - th), np.sin(th0 - th)])); th += DS / max(r, DS)
    r = r_out
    for k in range(int(2 * np.pi * r / DS) + 1):
        a = th0 - th - k * DS / r; out.append(c + r * np.array([np.cos(a), np.sin(a)]))
    return np.array(out, np.float32)

def run_round(seed):
    rng = np.random.default_rng(seed)
    state = env.reset(jax.random.split(jax.random.PRNGKey(seed), N), False)
    piz = np.asarray(state.info_episode_store["pizza"])
    pitch, th0, speed = rng.uniform(*(PITCH_FLAT if STRICT else PITCH), N), rng.uniform(0, 2 * np.pi, N), rng.uniform(*SPEED, N)
    paths = [spiral(piz[i, :2], piz[i, 2], pitch[i], th0[i]) for i in range(N)]
    L = max(len(p) for p in paths)
    refs = jnp.asarray(np.stack([np.concatenate([p, np.repeat(p[-1:], L - len(p), 0)]) for p in paths]))
    last = jnp.asarray([len(p) - 1 for p in paths]); centre = jnp.asarray(piz[:, :2])
    amp, amp_t = jnp.asarray(speed / env.MAX_SPEED, jnp.float32), TRAVEL_SPEED / env.MAX_SPEED

    def step(carry, _):
        s, idx, arrived, at_centre = carry
        obs = s.next_observation
        xy = jax.vmap(lambda d: mjx.kinematics(env.mjx_model, d).xpos[env.ee_body_id, :2])(s.data)   # tool position, as the observation's
        # travel: straight to the centre, slowing over the last 3 cm
        d_c = centre - xy; n_c = jnp.linalg.norm(d_c, axis=-1, keepdims=True)
        at_centre = at_centre | (n_c[:, 0] < ARRIVE)
        spreading = at_centre if (FLAT and not SPREAD_FROM_CENTRE) else s.info_episode_store["phase"] > 0.5   # flat: spiral once at the centre (already on the sauce)
        a_travel = amp_t * jnp.minimum(1.0, n_c / 0.03) * d_c / (n_c + 1e-9)
        # spreading: follow the spiral at constant speed (env freezes xy during the descent)
        win = jnp.minimum(idx[:, None] + jnp.arange(WIN_FLAT if STRICT else WIN)[None], last[:, None])
        cand = jnp.take_along_axis(refs, win[:, :, None], axis=1)
        idx = jnp.where(spreading, jnp.minimum(idx + jnp.argmin(jnp.linalg.norm(cand - xy[:, None], axis=-1), 1), last), idx)
        tgt = jnp.take_along_axis(refs, jnp.minimum(idx + LOOK, last)[:, None, None], axis=1)[:, 0]
        d = tgt - xy
        end = jnp.take_along_axis(refs, last[:, None, None], axis=1)[:, 0]; d_end = jnp.linalg.norm(end - xy, axis=-1)
        final = idx + LOOK >= last
        arrived = arrived | (spreading & final & (d_end < ARRIVE))
        amp_i = amp * jnp.clip(jnp.linalg.norm(tgt - centre, axis=-1) / R_SLOW, SLOW_MIN, 1.0) if STRICT else amp
        mag = jnp.where(final, jnp.minimum(amp_i, K_STOP * d_end / env.MAX_SPEED), amp_i) * ~arrived   # slow to a stop at the end, then stand still (env lifts off)
        a_spiral = mag[:, None] * d / (jnp.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
        if FLAT:   # pull back onto the path; standing still: hold the stop point
            near = jnp.take_along_axis(refs, idx[:, None, None], axis=1)[:, 0]
            if STRICT:
                a_spiral = a_spiral + ~arrived[:, None] * K_CT * (near - xy) / env.MAX_SPEED
            a_spiral = jnp.where(arrived[:, None], jnp.clip(K_HOLD * (end - xy) / env.MAX_SPEED, -1.0, 1.0), a_spiral)
        a = jnp.where(spreading[:, None], a_spiral, a_travel)
        ns = env.step(s, a)
        done = ns.terminated | ns.truncated
        xy_n = jax.vmap(lambda d: mjx.kinematics(env.mjx_model, d).xpos[env.ee_body_id, :2])(ns.data)
        return (ns, idx, arrived, at_centre), (obs, a, ns.actual_next_observation, ns.reward, ns.terminated, done, ns.info["rollout/wandered_off"],
                           ns.info["rollout/diverged"], ns.info["rollout/coverage"], ns.info["rollout/touchdown_step"], ns.info["rollout/off_pizza_frac"],
                           ns.info["rollout/lift_step"], xy, jnp.linalg.norm(xy_n - centre, axis=-1), at_centre, arrived)

    z = jnp.zeros(N, bool)
    _, out = jax.jit(lambda s: jax.lax.scan(step, (s, jnp.zeros(N, jnp.int32), z, z), None, length=T))(state)
    return [np.asarray(x) for x in out], piz, pitch, speed, th0, refs

S, A, NS, Rw, AB, meta = [], [], [], [], [], []
rejects = np.zeros((2, 2, 2), int)   # flat: rejected demos by (coverage < 1, not stopped, crust touched)
t0 = time.time()
for rd in range(ROUNDS):
    (obs, act, nobs, rew, term, done, wand, div, cov, tds, offf, lifts, xy, rad, atc, arr), piz, pitch, speed, th0, refs = run_round(rd)
    if FLAT and os.environ.get("DIAG"):   # per-demo diagnostics of the flat expert: overshoot past the sauce edge, missed cells
        diag = []
        for i in range(N):
            e = np.where(done[:, i])[0]; e = e[0] if len(e) else T - 1
            S_ = piz[i, 2] - env.CRUST
            r_path = np.r_[np.linalg.norm(xy[:e + 1, i] - piz[i, :2], axis=-1), rad[:e, i]]
            stop = np.argmax(arr[:, i]) if arr[:, i].any() else -1
            g = nobs[e, i, 17:17 + env.N_RAD * env.N_ANG].reshape(env.N_RAD, env.N_ANG) if OBS_MODE == "grid_only" else np.zeros((env.N_RAD, env.N_ANG))
            diag.append((piz[i, 2], pitch[i], speed[i], r_path.max() + env.TOOL_R - S_, r_path[:stop].max() + env.TOOL_R - S_ if stop > 0 else np.nan, stop, cov[e, i], *(env.N_ANG - g.sum(1))))
        np.save(os.environ["DIAG"], np.array(diag, np.float32))
        np.savez(os.environ["DIAG"].replace(".npy", "_paths.npz"), xy=xy[:, :64], piz=piz[:64], grid=np.stack([nobs[np.where(done[:, i])[0][0], i, 17:17 + env.N_RAD * env.N_ANG] for i in range(64)]),
                 refs=np.asarray(refs[:64]), pitch=pitch[:64], th0=th0[:64])
    for i in range(N):
        ends = np.where(done[:, i])[0]
        if len(ends) == 0: continue
        e = ends[0]   # first episode of this env only (the auto-reset starts a different pizza)
        if (e != T - 1 and not (END_ON_STILL and term[e, i])) or wand[e, i] or div[e, i]: continue   # full horizon (or the stand-still end), no wander-off or divergence
        if A_STYLE:   # as the lift demos: sauce area covered to the success threshold, and the expert stopped (instead of lifted off)
            max_r = max(np.linalg.norm(xy[:e + 1, i] - piz[i, :2], axis=-1).max(), rad[:e, i].max())
            if cov[e, i] < env.success_threshold or not arr[e, i]: continue
        elif FLAT:   # whole sauce disc covered, stopped before the horizon, tool footprint never on the crust
            max_r = max(np.linalg.norm(xy[:e + 1, i] - piz[i, :2], axis=-1).max(), rad[:e, i].max())   # rad[e] is already the auto-reset pose
            if cov[e, i] < 1.0 - 1e-6 or not arr[e, i] or max_r + env.TOOL_R > piz[i, 2] - env.CRUST: rejects[int(cov[e, i] < 1.0 - 1e-6), int(not arr[e, i]), int(max_r + env.TOOL_R > piz[i, 2] - env.CRUST)] += 1; continue
        elif lifts[e, i] <= 0 or cov[e, i] < env.success_threshold: continue   # lifted off, sauce area covered
        S.append(obs[:e + 1, i]); A.append(act[:e + 1, i]); NS.append(nobs[:e + 1, i]); Rw.append(rew[:e + 1, i])
        ab = np.zeros(e + 1, np.float32); ab[-1] = 1.0; AB.append(ab)
        if FLAT:
            meta.append((piz[i, 0], piz[i, 1], piz[i, 2], pitch[i], speed[i], e + 1, np.argmax(atc[:, i]), cov[e, i], offf[e, i], np.argmax(arr[:, i]), xy[0, i, 0], xy[0, i, 1], max_r))
        else:
            meta.append((piz[i, 0], piz[i, 1], piz[i, 2], pitch[i], speed[i], e + 1, tds[e, i], cov[e, i], offf[e, i], lifts[e, i]))
    print(f"round {rd}: kept {len(meta)} demos so far | {time.time() - t0:.0f}s" + (f" | rejected: coverage<1 {rejects[1].sum()}, not stopped {rejects[:, 1].sum()}, crust touched {rejects[:, :, 1].sum()}" if FLAT else ""), flush=True)
meta = np.array(meta, np.float32)
np.savez_compressed(OUT, states=np.concatenate(S), actions=np.concatenate(A), next_states=np.concatenate(NS), rewards=np.concatenate(Rw),
                    absorbing=np.concatenate(AB), episode_lengths=meta[:, 5].astype(np.int32),
                    demo_meta=meta, demo_meta_cols=np.array(("cx cy R pitch speed length centre_step coverage off_pizza_frac stop_step start_x start_y max_r" if FLAT else
                                                             "cx cy R pitch speed length touchdown_step coverage off_pizza_frac lift_step").split()))
L = meta[:, 5]
if FLAT:
    print(f"saved {OUT}: {len(meta)} demos, {int(L.sum())} transitions, horizon {T} | at centre by step {meta[:,6].max():.0f} | stopped at step {meta[:,9].min():.0f}-{meta[:,9].max():.0f} "
          f"(mean {meta[:,9].mean():.0f}; standing still {np.mean(1 - meta[:,9] / L):.0%} of steps) | R {meta[:,2].min():.3f}-{meta[:,2].max():.3f} | coverage min {meta[:,7].min():.3f} | "
          f"closest tool edge to the sauce edge {100 * np.min(meta[:,2] - env.CRUST - meta[:,12] - env.TOOL_R):.2f} cm")
    sys.exit(0)
print(f"saved {OUT}: {len(meta)} demos, {int(L.sum())} transitions | length {L.min():.0f}-{L.max():.0f} (mean {L.mean():.0f}) | touchdown at step {meta[:,6].mean():.0f} | "
      f"lift-off at step {meta[:,9].min():.0f}-{meta[:,9].max():.0f} | R {meta[:,2].min():.3f}-{meta[:,2].max():.3f} | coverage {meta[:,7].min():.3f}-{meta[:,7].max():.3f} | off-pizza frac max {meta[:,8].max():.3f}")
