"""Visual PushT throughput (GPU): what rendering the reward window costs next to the physics, at the paper's scale.

For each number of worlds (--nr-envs), after a warm-up, timed with block_until_ready:
  physics   env.step of every world (random actions)                                          -> env steps/s
  render    kinematics + BVH refit + MJX-Warp render + unpack of the reward window (on the GPU) -> images/s
  both      physics then render, every step                                                    -> env steps/s
  encoder   a small conv encoder (the window probe's) on the rendered batch: forward, and forward + backward -> images/s
  memory    GPU memory in use (nvidia-smi) after building the env and after the first render
Then a projection for one SPIRL run (200M SPR-pretraining + 400M IRL env steps) from the state-based run's measured speed
(--base-sps: 28.3k env steps/s on an RTX 3090, R3 runs of 2026-12-06), for two designs:
  A  render once and run the reward encoder forward once per env step
  B  A, plus one encoder forward + backward per rollout image per update (encoder training)
and the size of one rollout of window images (nr_envs x nr_steps, uint8), which the GPU would have to hold if stored.

  sbatch --gres=gpu:rtx3090:1 scripts/slurm/run_job.sh scripts/visual/throughput.py --out results/visual/throughput
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
from mujoco import mjx

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.environment import PushT

RUN_STEPS = 600e6     # 200M pretraining + 400M IRL env steps (docs/paper_experiments.md)
NR_STEPS = 128        # rollout length per update


class Encoder(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        for features in (32, 64, 64, 128):
            x = nn.relu(nn.Conv(features, (3, 3), strides=(2, 2))(x))
        return nn.Dense(256)(x.reshape((x.shape[0], -1)))


def gpu_mem_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 else -1


def timed(fn, reps):
    for _ in range(2):   # warm-up: compiles; the first env.step after reset compiles once more (reset leaves weak types)
        jax.block_until_ready(fn())
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / reps


def measure(n, reps, window, encoder=True):
    env = PushT(render=False, impl="warp", nr_envs=n, random_TPos=True, reward_style="mtp_cost", success_threshold=0.05,
                camera={**cam.DEFAULTS, "window_res": window})
    mem_env = gpu_mem_mib()
    key = jax.random.PRNGKey(0)
    state = env.reset(jax.random.split(key, n), False)
    actions = jax.random.uniform(key, (n, 2), minval=-1.0, maxval=1.0)
    step = jax.jit(lambda s: env.step(s, actions))
    holder = {"state": state}

    def physics():
        holder["state"] = step(holder["state"])
        return holder["state"].next_observation

    t_phys = timed(physics, reps)

    m, mx = env.mj_model, env.mjx_model
    names = [m.camera(i).name for i in range(m.ncam)]
    context = mjx.create_render_context(m, nworld=n, cam_res=[tuple(window)], cam_active=[x == "zedx_window" for x in names],
                                        render_rgb=[True], render_depth=[False], use_textures=True, use_shadows=False)
    ctx = context.pytree()
    kin = jax.jit(jax.vmap(lambda d: mjx.kinematics(mx, d)))   # env.step leaves pre-integration body poses in data
    refit = jax.jit(jax.vmap(mjx.refit_bvh, in_axes=(None, 0, None)))
    render = jax.jit(jax.vmap(mjx.render, in_axes=(None, 0, None)))
    unpack = jax.vmap(lambda x: mjx.get_rgb(ctx, 0, x))
    to_u8 = jax.jit(lambda x: (jnp.clip(x, 0.0, 1.0) * 255).astype(jnp.uint8))

    def draw(data):
        rgb, _ = render(mx, refit(mx, kin(data), ctx), ctx)
        return to_u8(unpack(rgb))

    t_render = timed(lambda: draw(holder["state"].data), reps)
    mem_render = gpu_mem_mib()

    def both():
        holder["state"] = step(holder["state"])
        return draw(holder["state"].data)

    t_both = timed(both, reps)
    mem_both = gpu_mem_mib()
    out = {"nr_envs": n, "window": list(window), "physics_sps": n / t_phys, "render_images_per_s": n / t_render,
           "physics_and_render_sps": n / t_both, "gpu_mem_MiB_after_env": mem_env, "gpu_mem_MiB_after_render": mem_render,
           "gpu_mem_MiB_after_physics_and_render": mem_both,
           "rollout_images_GB_uint8": n * NR_STEPS * window[0] * window[1] * 3 / 1e9}
    if not encoder:
        del context
        return out
    images = draw(holder["state"].data)

    enc = Encoder()
    params = enc.init(key, images[:1])
    fwd = jax.jit(enc.apply)
    fwd_bwd = jax.jit(jax.grad(lambda p, x: jnp.mean(enc.apply(p, x) ** 2)))
    t_fwd = timed(lambda: fwd(params, images), reps)
    t_fwd_bwd = timed(lambda: fwd_bwd(params, images), reps)
    out.update(encoder_fwd_images_per_s=n / t_fwd, encoder_fwd_bwd_images_per_s=n / t_fwd_bwd)
    del context
    return out


def project(r, base_sps):
    per_image_render, per_image_fwd, per_image_bwd = 1 / r["render_images_per_s"], 1 / r["encoder_fwd_images_per_s"], \
        1 / r["encoder_fwd_bwd_images_per_s"]
    sps_a = 1 / (1 / base_sps + per_image_render + per_image_fwd)
    sps_b = 1 / (1 / base_sps + per_image_render + per_image_fwd + per_image_bwd)
    return {"base_sps": base_sps, "base_run_h": RUN_STEPS / base_sps / 3600, "A_sps": sps_a, "A_run_h": RUN_STEPS / sps_a / 3600,
            "B_sps": sps_b, "B_run_h": RUN_STEPS / sps_b / 3600}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nr-envs", default="1024,2048,4096")
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--base-sps", type=float, default=28300.0)
    p.add_argument("--no-encoder", action="store_true", help="skip the encoder timings (memory check of physics + render only)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    window = cam.window_size(cam.DEFAULTS["window_res"])
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print(f"GPU {gpu} | window {window[0]}x{window[1]} | base (state SPIRL) {args.base_sps:.0f} env steps/s", flush=True)
    results = []
    for n in [int(x) for x in args.nr_envs.split(",")]:
        r = measure(n, args.reps, window, encoder=not args.no_encoder)
        gc.collect()
        jax.clear_caches()   # drop the compiled functions holding this size's env before the next one
        results.append(r)
        print(f"{n:5d} envs | physics {r['physics_sps']:9.0f} sps | render {r['render_images_per_s']:9.0f} img/s | "
              f"physics+render {r['physics_and_render_sps']:9.0f} sps | GPU MiB after env {r['gpu_mem_MiB_after_env']}, "
              f"after render {r['gpu_mem_MiB_after_render']}, after physics+render {r['gpu_mem_MiB_after_physics_and_render']} | "
              f"rollout images {r['rollout_images_GB_uint8']:.1f} GB", flush=True)
        if "encoder_fwd_images_per_s" in r:
            r["projection"] = pr = project(r, args.base_sps)
            print(f"      encoder fwd {r['encoder_fwd_images_per_s']:9.0f} img/s, fwd+bwd {r['encoder_fwd_bwd_images_per_s']:9.0f} img/s | "
                  f"run (600M steps): state {pr['base_run_h']:.1f} h | A render+fwd {pr['A_run_h']:.1f} h ({pr['A_sps']:.0f} sps) | "
                  f"B +fwd/bwd {pr['B_run_h']:.1f} h ({pr['B_sps']:.0f} sps)", flush=True)
    (args.out / "throughput.json").write_text(json.dumps({"gpu": gpu, "results": results}, indent=2))


if __name__ == "__main__":
    main()
