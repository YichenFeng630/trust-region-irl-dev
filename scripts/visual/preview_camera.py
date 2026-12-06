"""Visual PushT camera preview (GPU). Renders expert-demo states with MJX-Warp, the renderer that training will use, and with
MuJoCo's OpenGL renderer, and checks both against the camera's pinhole projection (trust_region_irl/environments/pusht_mjx/camera.py).

The states are spread over the 200 demos (start, middle, end; the end is the true final state from next_states). Each state's
qpos is rebuilt from its observation (camera.qpos_from_observation), which renders it exactly.

Writes to --out:
  warp_full.png         the full ZED X view at preview resolution, the reward window outlined in yellow
  warp_window.png       the reward window at window_res: what a visual reward reads
  warp_window_x4.png    the same window at 4x resolution, the projected outline of the T's top face in red
  opengl_window_x4.png  OpenGL, same camera and states (sites hidden: they are not part of the scene a camera sees)
  camera.json           camera pose, intrinsics, window crop, depression angle, and the checks below
Checks (the job fails if one fails):
  depth agreement   the two renderers' depth maps of the 4x window agree (Warp's ray distances converted to OpenGL's distance
                    along the optical axis) on at least 97 % of the pixels where both hit something, within 5 mm
  T position        at the projected centre of the T's top face, Warp's depth equals that point's distance in at least 75 % of
                    the states (the pusher may hide it in the others)

  sbatch scripts/slurm/run_job.sh scripts/visual/preview_camera.py --out results/visual/camera_preview
"""
import argparse
import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from PIL import Image, ImageDraw

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.environment import PushT

DEMOS = Path(__file__).resolve().parents[2] / "trirl_dataset" / "rl_expert" / "pusht_mtp_random_200_episodes.npz"
FULL_PREVIEW = (480, 300)
# the T's top face outline in the block frame (bottom bar 0.1 x 0.05 at the origin, top bar 0.05 x 0.12 at x = 0.075; height 0.05)
T_OUTLINE = np.array([(-0.05, -0.025), (0.05, -0.025), (0.05, -0.06), (0.10, -0.06), (0.10, 0.06), (0.05, 0.06), (0.05, 0.025),
                      (-0.05, 0.025)])
T_TOP_Z = 0.025


def demo_states(n_episodes, per_episode):
    d = np.load(DEMOS)
    s, ns = d["states"], d["next_states"]
    ends = np.nonzero(np.any(np.abs(s[1:] - ns[:-1]) > 1e-6, axis=1))[0].tolist() + [len(s) - 1]
    starts = [0] + [e + 1 for e in ends[:-1]]
    assert len(starts) == 200, len(starts)
    obs, labels = [], []
    for e in np.linspace(0, len(starts) - 1, n_episodes).round().astype(int):
        traj = np.concatenate([s[starts[e]:ends[e] + 1], ns[ends[e]:ends[e] + 1]])   # states, then the true final state
        for k in np.linspace(0, len(traj) - 1, per_episode).round().astype(int):
            obs.append(traj[k])
            labels.append(f"demo {e} t={k}/{len(traj) - 1}")
    return np.array(obs), labels


def scaled(intrinsics, factor):
    fx, fy, cx, cy = intrinsics
    return fx * factor, fy * factor, (cx + 0.5) * factor - 0.5, (cy + 0.5) * factor - 0.5


def block_points(qpos, local):
    """World coordinates of points given in the block frame, for every state."""
    out = []
    for q in qpos:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, q[3:7] / np.linalg.norm(q[3:7]))
        out.append(q[0:3] + local @ rot.reshape(3, 3).T)
    return np.array(out)


def tile(images, labels, cols=4):
    h, w = images[0].shape[:2]
    rows = int(np.ceil(len(images) / cols))
    canvas = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, (img, label) in enumerate(zip(images, labels)):
        im = Image.fromarray(img)
        if w >= 200:
            ImageDraw.Draw(im).text((4, 2), label, fill=(255, 255, 255))
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    return canvas


def to_uint8(rgb):
    return (np.clip(np.asarray(rgb), 0, 1) * 255).round().astype(np.uint8)


def warp_render(env, qpos, cam_res):
    """RGB and depth (m, along the ray) of zedx_full and zedx_window for every state, MJX-Warp batch rendering."""
    m, mx, n = env.mj_model, env.mjx_model, len(qpos)
    active = [m.camera(i).name in cam.CAMERA_NAMES for i in range(m.ncam)]

    def one(q):
        d = env.mjx_data.replace(qpos=q, qvel=jnp.zeros(m.nv, jnp.float32), mocap_pos=env.mocap_pos, mocap_quat=env.mocap_quat)
        return mjx.forward(mx, d)

    data = jax.jit(jax.vmap(one))(jnp.asarray(qpos, jnp.float32))
    rc = mjx.create_render_context(m, nworld=n, cam_res=cam_res, cam_active=active, render_rgb=True, render_depth=True,
                                   use_textures=True, use_shadows=False)
    ctx = rc.pytree()
    data = jax.jit(jax.vmap(mjx.refit_bvh, in_axes=(None, 0, None)))(mx, data, ctx)
    rgb, depth = jax.jit(jax.vmap(mjx.render, in_axes=(None, 0, None)))(mx, data, ctx)
    images = [to_uint8(jax.vmap(mjx.get_rgb, in_axes=(None, None, 0))(ctx, i, rgb)) for i in range(2)]
    depths = [np.asarray(jax.vmap(mjx.get_depth, in_axes=(None, None, 0, None))(ctx, i, depth, 10.0)).reshape(n, *images[i].shape[1:3]) * 10.0
              for i in range(2)]   # get_depth gives (H, W, 1) per world
    return images, depths


def opengl_render(env, qpos, camera, res):
    m = env.mj_model
    d = mujoco.MjData(m)
    d.mocap_pos[:] = np.asarray(env.mocap_pos)
    d.mocap_quat[:] = np.asarray(env.mocap_quat)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    renderer = mujoco.Renderer(m, res[1], res[0])
    images, depths = [], []
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=camera, scene_option=opt)
        images.append(renderer.render().copy())
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=camera, scene_option=opt)
        depths.append(renderer.render().copy())
        renderer.disable_depth_rendering()
    renderer.close()
    return images, np.array(depths)


def ray_norms(intrinsics, w, h):
    """|(X/Z, Y/Z, 1)| of every pixel centre: Warp's ray distance / this = distance along the optical axis."""
    fx, fy, cx, cy = intrinsics
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    return np.sqrt(((u - cx - 0.5) / fx) ** 2 + ((v - cy - 0.5) / fy) ** 2 + 1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--per-episode", type=int, default=4)
    for key, value in cam.DEFAULTS.items():
        if key not in ("intrinsics", "full_res"):
            p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = p.parse_args()
    kw = {**cam.DEFAULTS, **{k: getattr(args, k) for k in cam.DEFAULTS if hasattr(args, k)}}
    args.out.mkdir(parents=True, exist_ok=True)

    obs, labels = demo_states(args.episodes, args.per_episode)
    env = PushT(render=False, impl="warp", nr_envs=len(obs), camera=kw)
    info, m = env.camera_info, env.mj_model
    qpos = cam.qpos_from_observation(obs, np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, m.nq)
    w, h = info["window_res"]
    k4 = scaled(info["intrinsics"], 4)

    (full, window), _ = warp_render(env, qpos, [FULL_PREVIEW, (w, h)])
    (_, window4), (_, depth4) = warp_render(env, qpos, [FULL_PREVIEW, (4 * w, 4 * h)])
    gl4, gl_depth4 = opengl_render(env, qpos, "zedx_window", (4 * w, 4 * h))

    # full view with the window
    s = FULL_PREVIEW[0] / info["full_res"][0]
    left, top, width, height = (x * s for x in info["crop"])
    full_marked = []
    for img in full:
        im = Image.fromarray(img)
        ImageDraw.Draw(im).rectangle([left, top, left + width, top + height], outline=(255, 220, 0), width=2)
        full_marked.append(np.asarray(im))
    # 4x window with the projected T outline
    outline = block_points(qpos, np.column_stack([T_OUTLINE, np.full(len(T_OUTLINE), T_TOP_Z)]))
    marked = []
    for img, pts in zip(window4, outline):
        uv, _ = cam.project(pts, info["cam_pos"], info["cam_rot"], k4)
        im = Image.fromarray(img)
        ImageDraw.Draw(im).polygon([tuple(x) for x in uv], outline=(255, 0, 0))
        marked.append(np.asarray(im))

    # check 1: depth maps of the two renderers
    planar = depth4 / ray_norms(k4, 4 * w, 4 * h)[None]
    both = (depth4 > 0) & (gl_depth4 > 0) & (gl_depth4 < 0.99 * m.vis.map.zfar * m.stat.extent)
    agree = float(np.mean(np.abs(planar - gl_depth4)[both] < 0.005))
    # check 2: Warp depth at the T's top-face centre
    centre = block_points(qpos, np.array([[0.0, 0.0, T_TOP_Z]]))[:, 0]
    uv, _ = cam.project(centre, info["cam_pos"], info["cam_rot"], k4)
    ij = np.floor(uv).astype(int)
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < 4 * w) & (ij[:, 1] >= 0) & (ij[:, 1] < 4 * h)
    expected = np.linalg.norm(centre - info["cam_pos"], axis=1)
    got = np.array([depth4[i, ij[i, 1], ij[i, 0]] if inside[i] else np.nan for i in range(len(qpos))])
    t_hit = np.abs(got - expected) < 0.003
    checks = {"depth_agreement": agree, "depth_agreement_ok": agree >= 0.97,
              "t_centre_hits": int(t_hit.sum()), "states": len(qpos), "t_centre_ok": bool(t_hit.mean() >= 0.75),
              "t_centre_errors_mm": [None if np.isnan(g) else round(float(1000 * (g - e)), 2) for g, e in zip(got, expected)]}

    tile(full_marked, labels).save(args.out / "warp_full.png")
    tile(window, labels).save(args.out / "warp_window.png")
    tile(marked, labels).save(args.out / "warp_window_x4.png")
    tile(gl4, labels).save(args.out / "opengl_window_x4.png")
    record = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
    record.update(states=labels, checks=checks)
    (args.out / "camera.json").write_text(json.dumps(record, indent=2))
    print(f"camera at {np.round(info['cam_pos'], 3).tolist()}, depression {info['depression_deg']:.1f} deg, "
          f"window crop {np.round(info['crop'], 1).tolist()} px of {info['full_res']} (inside: {info['inside_full_image']})")
    print(f"depth agreement Warp vs OpenGL: {agree:.4f} | T centre seen by Warp: {t_hit.sum()}/{len(qpos)}")
    ok = checks["depth_agreement_ok"] and checks["t_centre_ok"]
    print("PASS" if ok else "FAIL", "->", args.out)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
