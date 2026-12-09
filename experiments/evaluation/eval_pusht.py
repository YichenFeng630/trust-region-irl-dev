"""PushT final evaluation: the deterministic policy from N random T start poses (PushT's own sampler, within 0.2 m of the goal),
pose seeds start .. start + N - 1 (the same poses for every run); an episode ends as in training (success: position and
orientation error both below the env's success_threshold, the horizon, or divergence). env_name: pusht_mjx (the FR3, the paper's
PushT) or pusht_viperx (the ViperX 300s; its own start-pose sampler, the reachable square around the goal, and a T pushed off its
smaller table ends the episode as a failure), with the matching paper-style render model for the videos.

The env resets inside the step that ends an episode, so after that step state.data already holds the next episode's start. A
video's last frame is therefore rendered from actual_next_observation (the true final state: block pose and arm joints, other
joints from the step before), not from state.data. captions=False writes the videos without the error/status caption."""
import csv
import json

import numpy as np
import jax
import jax.numpy as jnp
import mujoco

from eval_common import build_env, load_checkpoint, make_checkpoint_step
from env_policy import caption, load_font, CAMERA, FPS
from render_style import paper_model, VIDEO_W, VIDEO_H
from success import iou
from trust_region_irl.environments.pusht_mjx.camera import qpos_from_observation

N_EPISODES = 512


RENDER_TASKS = {"pusht_mjx": "pusht", "pusht_viperx": "pusht_viperx"}   # render_style.paper_model task of each env


def true_final_qpos(env, final_obs, prev_qpos):
    """The sim state at an episode's true end: the qpos of the step before, with the block pose and arm joints that
    actual_next_observation gives (exact; camera.qpos_from_observation)."""
    q = np.array(prev_qpos, dtype=np.float64)
    full = qpos_from_observation(final_obs, np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, q.shape[-1])
    q[0:7] = full[0:7]
    q[env._arm_qadr_np] = full[env._arm_qadr_np]
    return q


def evaluate(checkpoint, env_args, out_dir, n_episodes=N_EPISODES, seed_start=0, n_videos=10, env_name="pusht_mjx", captions=True):
    ckpt, config = load_checkpoint(checkpoint)
    env, env_config = build_env(env_name, env_args, n_episodes)
    seeds = list(range(seed_start, seed_start + n_episodes))
    keys = jnp.stack([jax.random.PRNGKey(s) for s in seeds])
    state = jax.vmap(lambda s: env._reset(s, force_random=True))(env.reset(keys, True))
    state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=x.dtype), state)   # reset leaves weak types; avoid a second compile of step
    q0 = np.asarray(state.data.qpos)
    start_poses = np.stack([q0[:, 0], q0[:, 1], np.mod(2.0 * np.arctan2(q0[:, 6], q0[:, 3]), 2.0 * np.pi)], axis=1)
    step = make_checkpoint_step(env, config, ckpt)

    k = min(n_videos, n_episodes)
    qpos_trace = [q0[:k]]
    final_qpos = [None] * k   # per video episode: the true final state (state.data is the next start after the last step)
    rows = [None] * n_episodes
    for t in range(env.horizon):
        state = step(state)
        done = np.asarray(state.terminated | state.truncated)
        term = np.asarray(state.terminated)
        info = {key: np.asarray(state.info[key]) for key in ("rollout/episode_return", "rollout/episode_length", "rollout/task_score", "env_info/pos_err", "env_info/orient_err")}
        actual_next = np.asarray(state.actual_next_observation)
        rel = actual_next[:, 0:7]
        qpos_trace.append(np.asarray(state.data.qpos)[:k])
        for i in np.nonzero(done)[0]:
            if rows[i] is not None:
                continue
            length = int(info["rollout/episode_length"][i])
            status = "success" if term[i] else ("timeout" if length >= env.horizon else "diverged")
            rows[i] = {"pose": i + 1, "pose_seed": seeds[i], "block_x_m": start_poses[i, 0], "block_y_m": start_poses[i, 1],
                       "block_angle_rad": start_poses[i, 2], "status": status, "success": int(status == "success"), "steps": length,
                       "pos_err": float(info["env_info/pos_err"][i]), "orient_err": float(info["env_info/orient_err"][i]),
                       "iou": float(iou(rel[i, 0:2], rel[i, 3:7])), "return": float(info["rollout/episode_return"][i]),
                       "task_score": float(info["rollout/task_score"][i])}
            if i < k:
                final_qpos[i] = true_final_qpos(env, actual_next[i], qpos_trace[-2][i])
        if all(r is not None for r in rows):
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    col = lambda key: np.array([r[key] for r in rows], dtype=np.float64)
    success = col("success")
    summary = {"checkpoint": str(checkpoint), "algorithm": config["name"], "n_episodes": n_episodes, "pose_seeds": f"{seeds[0]}-{seeds[-1]}",
               "success_threshold": float(env_config.success_threshold), "friction": float(env_config.friction),
               "success_rate": float(success.mean()), "diverged_rate": float(np.mean([r["status"] == "diverged" for r in rows])),
               "mean_pos_err": float(col("pos_err").mean()), "mean_orient_err": float(col("orient_err").mean()), "mean_iou": float(col("iou").mean()),
               "mean_return": float(col("return").mean()), "mean_task_score": float(col("task_score").mean()),
               "mean_steps_success": float(col("steps")[success > 0].mean()) if success.any() else float("nan")}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    videos = []
    if k > 0:   # rendered offline from the recorded joint states with the paper-style model (render_style.py; same joints)
        rm = paper_model(RENDER_TASKS[env_name])
        renderer = mujoco.Renderer(rm, VIDEO_H, VIDEO_W)
        data = mujoco.MjData(rm)
        data.mocap_pos[:] = np.asarray(env.mocap_pos); data.mocap_quat[:] = np.asarray(env.mocap_quat)
        font = load_font(24)
        import imageio.v2 as imageio
        for i in range(k):
            r = rows[i]
            label = f"pose {i + 1} | pos {r['pos_err']:.3f} m  ort {r['orient_err']:.3f} rad  IoU {r['iou']:.2f} | {r['status']}"
            path = out_dir / f"rollout_{i + 1}.mp4"
            with imageio.get_writer(path, fps=FPS, macro_block_size=None) as writer:
                last = min(r["steps"], len(qpos_trace) - 1)
                for t in range(last + 1):   # frames 0 .. steps - 1 from the trace, the last one the true final state
                    data.qpos[:] = final_qpos[i] if t == last and final_qpos[i] is not None else qpos_trace[t][i]
                    mujoco.mj_forward(rm, data)
                    renderer.update_scene(data, camera=CAMERA)
                    frame = renderer.render()
                    writer.append_data(caption(frame, label, font) if captions else frame)
            videos.append(path)
        renderer.close()
    return summary, rows, [], videos
