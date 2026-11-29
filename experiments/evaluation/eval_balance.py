"""Ball-balancing final evaluation: the deterministic policy on N fixed random episodes (keys from PRNGKey(seed), the env's own
ball-start and goal-path sampler, as scripts/balance/eval_policies.py), so every run sees the same episodes. An episode ends as
in training: the horizon, the ball lost (lost_terminates) or divergence. Metrics overall and per goal family; path and
distance plots; one video per family (the episode with the family's median 2nd-half distance, goal path drawn on the plate)."""
import csv
import json

import numpy as np
import jax
import jax.numpy as jnp
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_common import build_env, load_checkpoint, make_policy_step
from render_style import paper_model, VIDEO_W, VIDEO_H

N_EPISODES = 512
SEED = 2026
FAMS = ["still", "line", "ellipse", "lissajous", "waypoints"]
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
C_GOAL, C_BALL = "#9a9994", "#2a78d6"
CAMERA = "video"


def plate_local(obs, ix, idx):
    """Plate-local position of the world point obs[..., idx:idx+3] (plate position and quaternion wxyz from env.obs_index)."""
    p, q, x = obs[..., ix["plate_pos"]], obs[..., ix["plate_quat"]], obs[..., idx:idx + 3]
    w, v = q[..., :1], -q[..., 1:4]
    d = x - p; t = 2 * np.cross(v, d)
    return d + w * t + np.cross(v, t)


def evaluate(checkpoint, env_args, out_dir, n_episodes=N_EPISODES, seed_start=SEED, n_videos=len(FAMS)):
    ckpt, config = load_checkpoint(checkpoint)
    env, env_config = build_env("balance_fr3_mjx", env_args, n_episodes)
    ix = env.obs_index; BALL, GOAL = ix["ball_pos"].start, ix["goal_pos"].start
    H = env.horizon
    state = env.reset(jax.random.split(jax.random.PRNGKey(seed_start), n_episodes), True)
    state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=x.dtype), state)
    fam = np.asarray(state.info_episode_store["fam"]).astype(int)
    step = make_policy_step(env, config, ckpt["policy"]["params"])

    obs, qpos, dist = [np.asarray(state.next_observation)], [np.asarray(state.data.qpos)], []
    ended = np.full(n_episodes, -1)
    end = {}
    for t in range(H):
        state = step(state)
        dist.append(np.asarray(state.info["env_info/goal_dist"]))
        obs.append(np.asarray(state.actual_next_observation)); qpos.append(np.asarray(state.data.qpos))
        done = np.asarray(state.terminated | state.truncated)
        for i in np.nonzero(done & (ended < 0))[0]:
            ended[i] = t
            end[i] = {key: float(np.asarray(state.info[key])[i]) for key in ("rollout/episode_return", "rollout/task_score", "rollout/ball_lost", "rollout/diverged", "rollout/episode_length")}
        if (ended >= 0).all():
            break
    obs, qpos, dist = np.stack(obs), np.stack(qpos), np.stack(dist)   # obs, qpos: (T+1, N, .); dist: (T, N)
    steps = np.arange(dist.shape[0])[:, None]
    valid = steps <= ended[None]                       # the steps of each episode (it auto-resets after its end)
    second = valid & (steps >= H // 2)
    mean_of = lambda mask: np.where(mask.sum(0) > 0, (dist * mask).sum(0) / np.maximum(mask.sum(0), 1), np.nan)
    d_all, d_2nd = mean_of(valid), mean_of(second)
    rows = [{"episode": i + 1, "family": FAMS[fam[i]], "steps": int(end[i]["rollout/episode_length"]), "ball_lost": int(end[i]["rollout/ball_lost"] > 0.5),
             "diverged": int(end[i]["rollout/diverged"] > 0.5), "goal_dist_cm": float(100 * d_all[i]), "goal_dist_2nd_half_cm": float(100 * d_2nd[i]),
             "task_score": end[i]["rollout/task_score"], "return": end[i]["rollout/episode_return"]} for i in range(n_episodes)]

    def stats(mask):
        sel = [r for r, m in zip(rows, mask) if m]
        kept = [r for r in sel if not r["ball_lost"]]
        mean = lambda key, rs: float(np.nanmean([r[key] for r in rs])) if rs else float("nan")
        return {"n": len(sel), "ball_lost_rate": float(np.mean([r["ball_lost"] for r in sel])), "diverged_rate": float(np.mean([r["diverged"] for r in sel])),
                "goal_dist_cm": mean("goal_dist_cm", sel), "goal_dist_2nd_half_cm": mean("goal_dist_2nd_half_cm", sel),
                "goal_dist_2nd_half_cm_not_lost": mean("goal_dist_2nd_half_cm", kept),
                "task_score": mean("task_score", sel), "return": mean("return", sel)}
    summary = {"checkpoint": str(checkpoint), "algorithm": config["name"], "n_episodes": n_episodes, "episode_seed": seed_start,
               "horizon": H, "lost_terminates": bool(env_config.lost_terminates), **stats(np.ones(n_episodes, bool)),
               "families": {name: stats(fam == f) for f, name in enumerate(FAMS) if (fam == f).any()}}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # paths: one row per family, 4 episodes each (plate-local cm); distance over time per family
    fig, axes = plt.subplots(5, 4, figsize=(11, 13.5), facecolor=SURF)
    for f in range(5):
        eps = np.where(fam == f)[0][:4]
        for j in range(4):
            ax = axes[f, j]; ax.set_facecolor(SURF)
            if j >= len(eps):
                ax.axis("off"); continue
            i = eps[j]; T_i = ended[i] + 1
            ax.add_patch(plt.Rectangle((-19.5, -25), 39, 50, fill=False, lw=0.8, color=INK2))
            g, b = plate_local(obs[:T_i + 1, i], ix, GOAL)[:, :2] * 100, plate_local(obs[:T_i + 1, i], ix, BALL)[:, :2] * 100
            ax.plot(g[:, 0], g[:, 1], color=C_GOAL, lw=2, ls="--"); ax.plot(b[:, 0], b[:, 1], color=C_BALL, lw=1.2)
            ax.plot(*b[0], "o", ms=5, color=C_BALL); ax.plot(*g[0], "o", ms=5, color=C_GOAL); ax.plot(*b[-1], "s", ms=5, color=C_BALL)
            ax.set_xlim(-21, 21); ax.set_ylim(-27, 27); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"2nd half {rows[i]['goal_dist_2nd_half_cm']:.1f} cm" + (" | ball lost" if rows[i]["ball_lost"] else ""), fontsize=8, color=INK2)
            if j == 0:
                ax.set_ylabel(FAMS[f], fontsize=11, color=INK)
    fig.suptitle(f"ball balancing, {config['name']}, {checkpoint.name}: ball (blue) vs goal (grey) on the plate, plate-local cm", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out_dir / "paths.png", dpi=110, facecolor=SURF); plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), facecolor=SURF, sharey=True)
    tt = np.arange(1, dist.shape[0] + 1) / env.CONTROL_FREQ
    for f, ax in enumerate(axes):
        ax.set_facecolor(SURF)
        m = valid[:, fam == f]
        if m.size:
            ax.plot(tt, 100 * np.where(m.sum(1) > 0, (dist[:, fam == f] * m).sum(1) / np.maximum(m.sum(1), 1), np.nan), color=C_BALL, lw=1.5)
        ax.set_title(f"{FAMS[f]} (n={int((fam == f).sum())})", fontsize=10, color=INK); ax.set_xlabel("time (s)"); ax.grid(alpha=0.25); ax.set_yscale("log")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("ball-goal distance (cm, log)")
    fig.suptitle("mean ball-goal distance over the episode (episodes still running)", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out_dir / "goal_dist.png", dpi=110, facecolor=SURF); plt.close(fig)
    images = [out_dir / "paths.png", out_dir / "goal_dist.png"]

    videos = []
    if n_videos > 0:   # one per family: the median episode by 2nd-half distance, rendered offline from the recorded joint states
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont
        m = paper_model("balance")   # paper-style render model (render_style.py; same joints and bodies as the env's)
        goal_mocap = m.body_mocapid[m.body("goal").id]
        renderer = mujoco.Renderer(m, VIDEO_H, VIDEO_W)
        opt = mujoco.MjvOption(); opt.sitegroup[:] = 0
        data = mujoco.MjData(m)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 26)
        except OSError:
            font = ImageFont.load_default()
        line_z = env.rest_z - 0.038

        def add_path(scn, local_xy, rgba, width):
            if len(local_xy) < 2:
                return
            P, Rm = data.xpos[env.plate_id], data.xmat[env.plate_id].reshape(3, 3)
            pts = P + np.c_[local_xy, np.full(len(local_xy), line_z)] @ Rm.T
            for a, b in zip(pts[:-1], pts[1:]):
                if scn.ngeom >= scn.maxgeom or np.linalg.norm(b - a) < 1e-5:
                    continue
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
                scn.ngeom += 1

        for f, name in enumerate(FAMS[:n_videos]):
            idx = np.where(fam == f)[0]
            if len(idx) == 0:
                continue
            i = int(idx[np.argsort(np.nan_to_num(d_2nd[idx], nan=np.inf))[len(idx) // 2]])
            T_i = ended[i] + 1
            goal_xy, ball_xy = plate_local(obs[:T_i + 1, i], ix, GOAL)[:, :2], plate_local(obs[:T_i + 1, i], ix, BALL)[:, :2]
            path = out_dir / f"balance_{name}.mp4"
            with imageio.get_writer(path, fps=env.CONTROL_FREQ, macro_block_size=None) as writer:
                for t in range(T_i):
                    data.qpos[:] = qpos[t, i]
                    data.mocap_pos[goal_mocap] = obs[t, i, GOAL:GOAL + 3]; data.mocap_quat[goal_mocap] = obs[t, i, ix["plate_quat"]]
                    mujoco.mj_forward(m, data)
                    renderer.update_scene(data, camera=CAMERA, scene_option=opt)
                    add_path(renderer.scene, goal_xy[::2], (0.1, 0.8, 0.1, 0.9), 0.003)
                    add_path(renderer.scene, ball_xy[:t + 1:2], (0.2, 0.45, 0.95, 0.9), 0.002)
                    img = Image.fromarray(renderer.render()); dr = ImageDraw.Draw(img)
                    for k, s in enumerate((f"{config['name']} {checkpoint.name} | goal: {name}" + (" | ball lost" if rows[i]["ball_lost"] else ""),
                                           f"t {t / env.CONTROL_FREQ:4.1f} s   ball-goal {100 * dist[min(t, dist.shape[0] - 1), i]:5.1f} cm")):
                        dr.text((18, 14 + 34 * k), s, fill=(25, 25, 25), font=font)
                    writer.append_data(np.asarray(img))
            videos.append(path)
        renderer.close()
    return summary, rows, images, videos
