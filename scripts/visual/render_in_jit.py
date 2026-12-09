"""Render in jit (GPU): the MJX-Warp window renderer inside a jitted, SPIRL-shaped training iteration, and the per-iteration
feature table (trust_region_irl/visual/feature_table.py).

  equal    JitRenderer.images inside jit (kinematics) against BatchRenderer.render_qpos outside jit (full forward), pixel for
           pixel, on demo states and on states of a random-action rollout.
  loop     one jitted function = an outer scan over --iterations iterations, each a scan of --nr-steps env steps of --nr-envs
           envs (random actions) followed by the feature table: every state rendered once in nworld chunks, then the next
           states at episode ends and at the last step (buffer of --capacity, full fallback). Test backbone: the image averaged
           over 8 x 8 pixel blocks (exact to recompute). Checks on the last iteration: s'_t == s_{t+1} where no episode ended;
           the table against the same states rendered outside jit; the next-state features against the true next states.
           Also under an outer vmap over one seed (SPIRL's jit(vmap(train))): the renderer alone, and the whole table
           (recorded, not a check: see below).
  speed    physics alone (the same scan without rendering), rendering alone (the map over 1e5+ states), the whole iteration,
           BatchRenderer.render_qpos; pass: in-loop rendering >= 90 % of BatchRenderer's rate. Per 1e8 env steps.
  memory   peak device memory of the iteration (JAX allocator) for the test backbone and for a feature width of --wide
           (a fixed random projection), e.g. DINOv2's pooled 3072.

  sbatch --qos=debug --gres=gpu:rtx3090:1 -c 4 --mem=40G -t 01:00:00 scripts/slurm/run_job.sh scripts/visual/render_in_jit.py \
      --out results/visual/render_in_jit
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.batch_render import BatchRenderer, JitRenderer
from trust_region_irl.environments.pusht_mjx.demos import demo_episodes
from trust_region_irl.environments.pusht_mjx.environment import PushT
from trust_region_irl.visual import feature_table

POOL = 8


def pool_images(images):
    """Test backbone: uint8 (B, H, W, 3) -> the mean over POOL x POOL pixel blocks, flattened, float32."""
    B, H, W, C = images.shape
    x = images.astype(jnp.float32).reshape(B, H // POOL, POOL, W // POOL, POOL, C)
    return x.mean(axis=(2, 4)).reshape(B, -1)


def pool_np(images):
    B, H, W, C = images.shape
    return images.astype(np.float32).reshape(B, H // POOL, POOL, W // POOL, POOL, C).mean(axis=(2, 4)).reshape(B, -1)


def gpu_mem_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 else -1


def peak_bytes():
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use", -1)


def timed(fn, reps):
    jax.block_until_ready(fn())
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / reps


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window", default="224x112")
    p.add_argument("--nr-envs", type=int, default=4096)
    p.add_argument("--nr-steps", type=int, default=128)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--capacity", type=int, default=20480, help="next-state buffer (multiple of nworld)")
    p.add_argument("--wide", type=int, default=3072, help="feature width of the memory check")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n-check", type=int, default=4096)
    p.add_argument("--only-vmap", action="store_true", help="debug: only the one-seed vmap run")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    W, H = (int(v) for v in args.window.split("x"))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    N, T = args.nr_envs, args.nr_steps
    report = {"gpu": gpu, "args": {k: str(v) for k, v in vars(args).items()}}
    log = lambda m: print(m, flush=True)

    env = PushT(render=False, impl="warp", nr_envs=N, random_TPos=True, reward_style="mtp_cost", success_threshold=0.05,
                camera={**cam.DEFAULTS, "window_res": (W, H)})
    mem_env = gpu_mem_mib()
    jr = JitRenderer(env, args.nworld)
    br = BatchRenderer(env, args.nworld)
    goal, gq, qadr, nq = np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, env.mj_model.nq
    adim = env.single_action_space.shape[0]
    log(f"GPU {gpu} | window {W}x{H} | {N} envs x {T} steps | nworld {args.nworld} | GPU MiB after env {mem_env}")

    # ---- equal: demo states, inside jit vs outside
    demos = np.concatenate(demo_episodes())
    pick = demos[np.random.default_rng(0).choice(len(demos), args.nworld, replace=False)]
    img_jit = np.asarray(jax.jit(jr.images)(jnp.asarray(pick)))
    img_ref = br.render_qpos(cam.qpos_from_observation(pick, goal, gq, qadr, nq))["zedx_window"]
    diff = np.abs(img_jit.astype(int) - img_ref.astype(int))
    report["equal_demo"] = {"max_abs": int(diff.max()), "frac_pixels_differing": float(np.mean(diff.max(-1) > 0))}
    log(f"[equal] demo states: max pixel diff {diff.max()}, pixels differing {np.mean(diff.max(-1) > 0):.2e}")

    # ---- the SPIRL-shaped iteration
    def rollout(env_state, key):
        def step(carry, _):
            s, k = carry
            k, sub = jax.random.split(k)
            obs = s.next_observation
            s = env.step(s, jax.random.uniform(sub, (N, adim), minval=-1.0, maxval=1.0))
            return (s, k), (obs, s.actual_next_observation, s.terminated | s.truncated)
        (env_state, key), (states, next_states, dones) = jax.lax.scan(step, (env_state, key), None, T)
        return env_state, key, states, next_states, dones

    def iteration(carry, _, backbone=pool_images):
        env_state, key = carry
        env_state, key, states, next_states, dones = rollout(env_state, key)
        f, f_next, info = feature_table.build(lambda o: backbone(jr.images(o)), jr.nworld, states, next_states, dones, args.capacity)
        # a stand-in for the updates: one number per iteration that depends on the whole table
        return (env_state, key), (jnp.mean(f) + jnp.mean(f_next), info["n_next_rendered"], info["overflow"])

    def train(key, backbone=pool_images, keep_last=True):
        env_state = env.reset(jax.random.split(key, N), False)
        env_state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=x.dtype), env_state)
        (env_state, key), stats = jax.lax.scan(lambda c, x: iteration(c, x, backbone), (env_state, key), None, args.iterations - 1)
        # the last iteration returns its arrays for the checks
        env_state, key, states, next_states, dones = rollout(env_state, key)
        f, f_next, info = feature_table.build(lambda o: backbone(jr.images(o)), jr.nworld, states, next_states, dones, args.capacity)
        return stats, (states, next_states, dones, f, f_next, info) if keep_last else jnp.mean(f) + jnp.mean(f_next)

    key = jax.random.PRNGKey(0)
    if args.only_vmap:
        out = jax.block_until_ready(jax.jit(jax.vmap(train))(key[None]))
        log(f"[vmap only] ok {np.asarray(out[1][3]).shape}")
        return
    t0 = time.perf_counter()
    train_jit = jax.jit(train)
    stats, (states, next_states, dones, f, f_next, info) = jax.block_until_ready(train_jit(key))
    t_first = time.perf_counter() - t0
    peak_loop = peak_bytes()
    states, next_states, dones = np.asarray(states), np.asarray(next_states), np.asarray(dones)
    f, f_next = np.asarray(f), np.asarray(f_next)
    log(f"[loop] compiled + ran {args.iterations} iterations in {t_first:.1f} s | next states rendered per iteration "
        f"{np.asarray(stats[1]).tolist() + [int(info['n_next_rendered'])]} (capacity {args.capacity}), overflow "
        f"{np.asarray(stats[2]).tolist() + [bool(info['overflow'])]} | peak device memory {peak_loop / 2**30:.2f} GiB")

    # checks on the last iteration
    rng = np.random.default_rng(1)
    not_end = ~dones[:-1]
    shift_diff = float(np.abs(next_states[:-1][not_end] - states[1:][not_end]).max()) if not_end.any() else 0.0
    flat_s, flat_f = states.reshape(T * N, -1), f.reshape(T * N, -1)
    idx = rng.choice(T * N, args.n_check, replace=False)
    ref = pool_np(br.render_qpos(cam.qpos_from_observation(flat_s[idx], goal, gq, qadr, nq))["zedx_window"])
    table_diff = float(np.abs(ref - flat_f[idx]).max())
    need = feature_table.next_state_mask(jnp.asarray(dones))
    need = np.asarray(need).reshape(-1)
    flat_ns, flat_fn = next_states.reshape(T * N, -1), f_next.reshape(T * N, -1)
    idx_n = rng.choice(np.nonzero(need)[0], min(args.n_check, int(need.sum())), replace=False)
    ref_n = pool_np(br.render_qpos(cam.qpos_from_observation(flat_ns[idx_n], goal, gq, qadr, nq))["zedx_window"])
    next_diff = float(np.abs(ref_n - flat_fn[idx_n]).max())
    idx_s = rng.choice(np.nonzero(~need)[0], args.n_check, replace=False)
    ref_s = pool_np(br.render_qpos(cam.qpos_from_observation(flat_ns[idx_s], goal, gq, qadr, nq))["zedx_window"])
    shifted_diff = float(np.abs(ref_s - flat_fn[idx_s]).max())
    report["loop"] = {"first_call_s": t_first, "next_rendered": int(info["n_next_rendered"]), "overflow": bool(info["overflow"]),
                      "episode_ends": int(dones.sum()), "peak_device_GiB": peak_loop / 2**30,
                      "next_equals_following_state_max_diff": shift_diff, "table_vs_outside_max_diff": table_diff,
                      "next_table_at_ends_vs_outside_max_diff": next_diff, "next_table_elsewhere_vs_outside_max_diff": shifted_diff}
    log("[loop] " + json.dumps(report["loop"]))

    # the renderer alone under an outer vmap over one seed (SPIRL: jit(vmap(train_function))), against the plain call
    try:
        img_v = np.asarray(jax.jit(jax.vmap(jr.images))(jnp.asarray(pick)[None]))[0]
        report["vmap_seed_images_equal"] = bool(np.array_equal(img_v, img_jit))
    except Exception as e:   # noqa: BLE001
        report["vmap_seed_images_equal"] = f"failed: {type(e).__name__}: {e}"
    # the whole table under that vmap: Warp's custom batching inside lax.map inside vmap fails (12-09: broadcast_in_dim in
    # the render output); visual SPIRL therefore jits its training function without the one-seed vmap. Recorded, not a check.
    try:
        jax.block_until_ready(jax.jit(jax.vmap(lambda k: train(k, keep_last=False)))(key[None]))
        report["vmap_seed_table"] = "ok"
    except Exception as e:   # noqa: BLE001
        report["vmap_seed_table"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
    log(f"[vmap] renderer under a one-seed vmap: {report['vmap_seed_images_equal']} | whole table: {report['vmap_seed_table']}")

    # ---- speed
    env_state = env.reset(jax.random.split(key, N), False)
    env_state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=x.dtype), env_state)
    phys = jax.jit(lambda s, k: rollout(s, k)[2])
    t_phys = timed(lambda: phys(env_state, key), args.reps)
    flat_dev = jnp.asarray(flat_s)
    rend = jax.jit(lambda o: jr.map(o, pool_images))
    t_rend = timed(lambda: rend(flat_dev), args.reps)
    one = jax.jit(lambda c: iteration(c, None)[1])
    t_iter = timed(lambda: one((env_state, key)), args.reps)
    q_ref = cam.qpos_from_observation(flat_s[:16 * args.nworld], goal, gq, qadr, nq)
    t_br = timed(lambda: br.render_qpos(q_ref)["zedx_window"], 2)
    sp = {"physics_sps": T * N / t_phys, "render_in_jit_images_per_s": T * N / t_rend,
          "batchrenderer_images_per_s": len(q_ref) / t_br, "iteration_sps": T * N / t_iter,
          "iteration_s": t_iter, "physics_s": t_phys, "render_s": t_rend}
    sp["render_ratio_vs_batchrenderer"] = sp["render_in_jit_images_per_s"] / sp["batchrenderer_images_per_s"]
    sp["hours_per_1e8"] = {"physics": 1e8 / sp["physics_sps"] / 3600, "render": 1e8 / sp["render_in_jit_images_per_s"] / 3600,
                           "iteration": 1e8 / sp["iteration_sps"] / 3600}
    report["speed"] = sp
    log("[speed] " + json.dumps(sp))

    # ---- memory with a wide feature table (a fixed random projection of the pooled image)
    proj = jax.random.normal(jax.random.PRNGKey(7), (H // POOL * W // POOL * 3, args.wide), jnp.float32) / 30.0
    wide = lambda im: pool_images(im) @ proj
    jax.clear_caches()
    stats_w, _ = jax.block_until_ready(jax.jit(lambda k: train(k, wide, keep_last=False))(key))
    report["memory_wide"] = {"width": args.wide, "peak_device_GiB": peak_bytes() / 2**30, "nvidia_smi_MiB": gpu_mem_mib(),
                             "table_GiB_float32_states_and_next": 2 * T * N * args.wide * 4 / 2**30}
    log("[memory] " + json.dumps(report["memory_wide"]))

    ok = (report["equal_demo"]["max_abs"] == 0 and report["loop"]["next_equals_following_state_max_diff"] == 0.0
          and report["loop"]["table_vs_outside_max_diff"] < 1e-3 and report["loop"]["next_table_at_ends_vs_outside_max_diff"] < 1e-3
          and report["loop"]["next_table_elsewhere_vs_outside_max_diff"] < 1e-3 and sp["render_ratio_vs_batchrenderer"] >= 0.9)
    report["pass"] = bool(ok)
    (args.out / "render_in_jit.json").write_text(json.dumps(report, indent=2))
    log(f"[done] {'PASS' if ok else 'CHECK'}")


if __name__ == "__main__":
    main()
