"""P1 / V1: the true final frames of PushT episodes, and uncaptioned window RGB of demos and old-policy rollouts (GPU).

PushT resets inside the step that ends an episode, so after that step the simulator already holds the next episode's start and
the true final state survives only in actual_next_observation. Three parts:

  labels  R3's saved final-policy rollouts (<run>/r3_offline/policy_rollouts.npz for every run under --r3-runs; 512 episodes
          each, end_obs = actual_next_observation at the episode's first end, end_status success / timeout). end_obs -> qpos
          (camera.qpos_from_observation) -> MuJoCo kinematics -> the observation again (block pose, end effector, arm joints),
          and the success test (position and orientation error < 0.05) on end_obs against end_status.
  frames  a live rollout of one R3 final policy (--policy-run, deterministic mean, pose seeds 0..n-1, as final_eval): at each
          episode's end the observation the last action was taken in (pre), actual_next_observation (final) and the sim state
          after the step (next: what the old video code showed as the last frame). Checks that "next" is a fresh start, that the
          success label matches "final", and that eval_pusht.true_final_qpos gives "final". Figures: success and timeout
          episodes x (pre, final, next), in the full camera view and in each reward window, captions only in the margins.
  v1      window RGB without captions for the 200 demos (every state and the true final state) and 30 old-policy rollouts
          (15 success, 15 timeout, from the first R3 run's saved rollouts), with the observation, the per-frame success test,
          the episode status, the step and the source; rendering twice gives identical pixels. Development and probes only.

  sbatch --qos=debug --gres=gpu:rtx3090:1 --mem=40G scripts/slurm/run_job.sh scripts/visual/terminal_frames.py \
      --r3-runs ~/projects/trirl_r3/experiments/runs/reward-test-version/R3_main \
      --policy-run ~/projects/trirl_r3/experiments/runs/reward-test-version/R3_main/r3_spirl_cq_hist_s20 --out results/visual/terminal_frames
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "evaluation"))

import numpy as np
import mujoco
import jax
import jax.numpy as jnp
from PIL import Image, ImageDraw

from eval_common import build_env, load_checkpoint, make_checkpoint_step
from eval_pusht import true_final_qpos
from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.batch_render import BatchRenderer
from trust_region_irl.environments.pusht_mjx.demos import demo_episodes
from trust_region_irl.environments.pusht_mjx.environment import PushT

THRESH = 0.05
FULL_VIEW = (480, 300)   # the ZED X full image (1920 x 1200) at a quarter


def goal_errors(obs):
    """Position and orientation error of observations, as PushT._goal_errors (quaternion sign canonicalised)."""
    obs = np.asarray(obs, np.float64)
    q = obs[..., 3:7] * np.where(obs[..., 3:4] < 0, -1.0, 1.0)
    return np.linalg.norm(obs[..., 0:3], axis=-1), 2 * np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), q[..., 0])


def is_success(obs):
    pos, orn = goal_errors(obs)
    return (pos < THRESH) & (orn < THRESH)


def reobserve(model, obs, goal_pos, goal_quat, arm_qadr):
    """obs -> qpos -> kinematics -> the first 17 observation entries (block pose rel. goal, end effector rel. goal, arm joints)."""
    data = mujoco.MjData(model)
    block, ee = model.body("block").id, model.body("ee_frame").id
    conj = np.asarray(goal_quat, float) * [1, -1, -1, -1]
    out = np.zeros((len(obs), 17))
    for i, q in enumerate(cam.qpos_from_observation(obs, goal_pos, goal_quat, arm_qadr, model.nq)):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        rel = np.zeros(4)
        mujoco.mju_mulQuat(rel, conj, data.xquat[block])
        out[i] = np.concatenate([data.xpos[block] - goal_pos, rel, data.xpos[ee] - goal_pos, data.qpos[arm_qadr]])
    return out


def obs_diff(a, b):
    """Per row, the largest difference of the first 17 entries, the quaternion compared up to its sign."""
    a, b = np.asarray(a, float)[:, :17].copy(), np.asarray(b, float)[:, :17].copy()
    for x in (a, b):
        x[:, 3:7] *= np.where(x[:, 3:4] < 0, -1.0, 1.0)
    return np.abs(a - b).max(axis=1)


def clipped(obs):
    """Diverged states: some entry at PushT.OBS_CLIP, so the observation no longer gives the state exactly."""
    return np.any(np.abs(np.asarray(obs)) >= PushT.OBS_CLIP - 1e-3, axis=1)


def check_labels(r3_runs, model, goal_pos, goal_quat, arm_qadr):
    files = sorted(Path(r3_runs).glob("*/r3_offline/policy_rollouts.npz"))
    if not files:
        raise SystemExit(f"no r3_offline/policy_rollouts.npz under {r3_runs}")
    per_run, worst = {}, 0.0
    for f in files:
        d = np.load(f)
        end_obs, status = d["end_obs"], d["end_status"]
        recomputed = is_success(end_obs)
        bad = clipped(end_obs)
        diffs = obs_diff(reobserve(model, end_obs, goal_pos, goal_quat, arm_qadr), end_obs)
        diff = float(diffs[~bad].max()) if (~bad).any() else 0.0
        worst = max(worst, diff)
        per_run[f.parent.parent.name] = {"episodes": int(len(status)), "success_rate": float(np.mean(status == "success")),
                                         "label_agreement": float(np.mean(recomputed == (status == "success"))),
                                         "max_reobserve_diff": diff, "clipped_end_obs": int(bad.sum())}
        print(f"[labels] {f.parent.parent.name}: {len(status)} episodes, success {np.mean(status == 'success'):.3f}, "
              f"label agreement {per_run[f.parent.parent.name]['label_agreement']:.4f}, obs -> qpos -> obs max diff {diff:.2e}", flush=True)
    return {"files": [str(f) for f in files], "per_run": per_run, "max_reobserve_diff": worst,
            "all_labels_agree": all(r["label_agreement"] == 1.0 for r in per_run.values())}, files


def live_rollout(policy_run, n):
    """The policy's final-evaluation episodes: per episode the obs before the last step, the true final obs, the sim state after
    the step (and its obs), the status and the env's own errors at the end."""
    ckpt, config = load_checkpoint(Path(policy_run) / "models" / "latest.model.zip")
    env, _ = build_env("pusht_mjx", "", n)
    keys = jnp.stack([jax.random.PRNGKey(s) for s in range(n)])
    state = jax.vmap(lambda s: env._reset(s, force_random=True))(env.reset(keys, True))
    state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=x.dtype), state)
    step = make_checkpoint_step(env, config, ckpt)
    rec = {k: [None] * n for k in ("pre", "final", "next", "prev_qpos", "post_qpos", "status", "length", "pos_err", "orient_err")}
    for _ in range(env.horizon):
        pre, prev_q = np.asarray(state.next_observation), np.asarray(state.data.qpos)
        state = step(state)
        done, term = np.asarray(state.terminated | state.truncated), np.asarray(state.terminated)
        fin, nxt, post_q = np.asarray(state.actual_next_observation), np.asarray(state.next_observation), np.asarray(state.data.qpos)
        pos_err, orn_err, length = (np.asarray(state.info[k]) for k in ("env_info/pos_err", "env_info/orient_err", "rollout/episode_length"))
        for i in np.nonzero(done)[0]:
            if rec["status"][i] is not None:
                continue
            for k, v in (("pre", pre), ("final", fin), ("next", nxt), ("prev_qpos", prev_q), ("post_qpos", post_q),
                         ("pos_err", pos_err), ("orient_err", orn_err), ("length", length)):
                rec[k][i] = v[i]
            rec["status"][i] = "success" if term[i] else "timeout"
        if all(s is not None for s in rec["status"]):
            break
    rec = {k: np.array(v) for k, v in rec.items()}
    return env, rec


def grid(rows, row_labels, col_labels, margin=150, header=28, pad=4):
    """A grid of equally sized uint8 images with the labels in the margins (none on the images)."""
    h, w = rows[0][0].shape[:2]
    canvas = Image.new("RGB", (margin + len(col_labels) * (w + pad), header + len(rows) * (h + pad)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(col_labels):
        draw.text((margin + j * (w + pad) + 4, 8), label, fill="black")
    for i, (images, label) in enumerate(zip(rows, row_labels)):
        y = header + i * (h + pad)
        for k, line in enumerate(label.split("\n")):
            draw.text((4, y + 4 + 14 * k), line, fill="black")
        for j, img in enumerate(images):
            canvas.paste(Image.fromarray(img), (margin + j * (w + pad), y))
    return canvas


def window_env(w, h, nworld):
    return PushT(render=False, impl="warp", nr_envs=nworld, camera={**cam.DEFAULTS, "window_res": (w, h)})


def episode_frames(states, end_obs, sel):
    """Frames of the selected episodes of a saved rollout: the states the actions were taken in, then the true final state."""
    ep, step_idx, obs = states
    rows = []
    for e in sel:
        m = ep == e
        order = np.argsort(step_idx[m])
        rows.append((e, np.concatenate([obs[m][order], end_obs[e][None]])))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--r3-runs", type=Path, required=True, help="folder of R3 runs, each with r3_offline/policy_rollouts.npz")
    p.add_argument("--policy-run", type=Path, required=True, help="an R3 run with models/latest.model.zip (the live rollout)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", default="196x98,224x112")
    p.add_argument("--n-live", type=int, default=128)
    p.add_argument("--n-show", type=int, default=4, help="success and timeout episodes each in the figures")
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--v1-policy-episodes", type=int, default=15, help="success and timeout episodes each in the V1 set")
    p.add_argument("--skip-v1", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    windows = [tuple(int(v) for v in w.split("x")) for w in args.windows.split(",")]
    report = {}

    # ---- labels: R3's saved rollouts, on the CPU
    probe_env = PushT(render=False, impl="jax", nr_envs=1)
    model, goal_pos, goal_quat, arm_qadr = probe_env.mj_model, np.asarray(probe_env.goal_pos, float), \
        np.asarray(probe_env.goal_quat, float), probe_env._arm_qadr_np
    report["labels"], files = check_labels(args.r3_runs, model, goal_pos, goal_quat, arm_qadr)

    # ---- frames: a live rollout of one R3 final policy
    env, rec = live_rollout(args.policy_run, args.n_live)
    succ = rec["status"] == "success"
    pos_f, orn_f = goal_errors(rec["final"])
    pos_n, orn_n = goal_errors(rec["next"])
    fixed = np.stack([true_final_qpos(env, rec["final"][i], rec["prev_qpos"][i]) for i in range(args.n_live)])
    q_final = cam.qpos_from_observation(rec["final"], goal_pos, goal_quat, arm_qadr, model.nq)
    q_next = cam.qpos_from_observation(rec["next"], goal_pos, goal_quat, arm_qadr, model.nq)
    sign = lambda q: q * np.where(q[:, 3:4] < 0, -1.0, 1.0)   # the block quaternion's sign, for comparisons
    live = {"policy_run": str(args.policy_run), "episodes": args.n_live, "success_rate": float(succ.mean()),
            "label_agreement_final": float(np.mean(is_success(rec["final"]) == succ)),
            "label_agreement_next": float(np.mean(is_success(rec["next"]) == succ)),
            "env_errors_vs_final_obs_max_diff": float(max(np.abs(pos_f - rec["pos_err"]).max(), np.abs(orn_f - rec["orient_err"]).max())),
            "next_obs_is_sim_state_max_diff": float(np.abs(sign(q_next)[:, :7] - sign(rec["post_qpos"])[:, :7]).max()),
            "true_final_qpos_vs_obs_max_diff": float(np.abs(sign(fixed) - sign(q_final)).max()),
            "final_to_next_block_distance_m": {"median": float(np.median(np.linalg.norm(rec["final"][:, :2] - rec["next"][:, :2], axis=1))),
                                               "min": float(np.min(np.linalg.norm(rec["final"][:, :2] - rec["next"][:, :2], axis=1)))},
            "pre_to_final_block_step_m": {"median": float(np.median(np.linalg.norm(rec["final"][:, :2] - rec["pre"][:, :2], axis=1))),
                                          "max": float(np.max(np.linalg.norm(rec["final"][:, :2] - rec["pre"][:, :2], axis=1)))},
            "success_eps_next_error": {"pos_median_m": float(np.median(pos_n[succ])) if succ.any() else None,
                                       "orient_median_rad": float(np.median(orn_n[succ])) if succ.any() else None},
            "lengths": {"success_median": float(np.median(rec["length"][succ])) if succ.any() else None,
                        "max": int(rec["length"].max())}}
    report["live"] = live
    print("[live] " + json.dumps(live), flush=True)

    show = list(np.nonzero(succ)[0][:args.n_show]) + list(np.nonzero(~succ)[0][:args.n_show])
    qpos_show = np.concatenate([cam.qpos_from_observation(rec["pre"][show], goal_pos, goal_quat, arm_qadr, model.nq),
                                fixed[show], rec["post_qpos"][show]])
    labels = [f"pose seed {i}\n{rec['status'][i]}, {int(rec['length'][i])} steps\npos {pos_f[i]:.3f} m\nort {orn_f[i]:.3f} rad"
              for i in show]
    cols = ["pre (obs of the last action)", "final (actual_next_observation)", "next (sim state after the step)"]
    views = [("full", {"zedx_full": FULL_VIEW})] + [(f"{w}x{h}", {"zedx_window": (w, h)}) for w, h in windows]
    for tag, res in views:
        w, h = windows[0] if tag == "full" else (int(v) for v in tag.split("x"))
        renv = window_env(w, h, len(qpos_show))
        name = next(iter(res))
        imgs = BatchRenderer(renv, len(qpos_show), resolutions=res).render_qpos(qpos_show)[name]
        if tag != "full":
            imgs = np.repeat(np.repeat(imgs, 2, axis=1), 2, axis=2)   # 2x, nearest, for viewing
        k = len(show)
        grid([[imgs[i], imgs[k + i], imgs[2 * k + i]] for i in range(k)], labels, cols).save(args.out / f"terminal_frames_{tag}.png")
        del renv

    # ---- v1: uncaptioned window RGB of the demos and old-policy rollouts
    if not args.skip_v1:
        episodes = demo_episodes()
        d = np.load(files[0])
        st = d["end_status"]
        pick = list(np.nonzero(st == "success")[0][:args.v1_policy_episodes]) + \
            list(np.nonzero(st == "timeout")[0][:args.v1_policy_episodes])
        pol = episode_frames((d["episode"], d["step"], d["states"]), d["end_obs"], pick)
        obs, ep_id, step_id, source, status, final = [], [], [], [], [], []
        for e, traj in enumerate(episodes):
            obs.append(traj); ep_id += [e] * len(traj); step_id += list(range(len(traj))); source += ["demo"] * len(traj)
            status += ["success"] * len(traj); final += [0] * (len(traj) - 1) + [1]
        for e, traj in pol:
            obs.append(traj); ep_id += [int(e)] * len(traj); step_id += list(range(len(traj))); source += ["policy"] * len(traj)
            status += [str(st[e])] * len(traj); final += [0] * (len(traj) - 1) + [1]
        obs = np.concatenate(obs).astype(np.float32)
        qpos = cam.qpos_from_observation(obs, goal_pos, goal_quat, arm_qadr, model.nq)
        v1 = {"run": str(files[0]), "frames": int(len(obs)), "demo_frames": int(sum(s == "demo" for s in source)),
              "policy_episodes": {"success": int(sum(st[pick] == "success")), "timeout": int(sum(st[pick] == "timeout"))},
              "demo_final_frames_all_success": bool(is_success(np.stack([t[-1] for t in episodes])).all()),
              "policy_final_label_agreement": float(np.mean([is_success(t[-1:])[0] == (st[e] == "success") for e, t in pol]))}
        for w, h in windows:
            renv = window_env(w, h, args.nworld)
            rend = BatchRenderer(renv, args.nworld)
            imgs = rend.render_qpos(qpos)["zedx_window"]
            again = rend.render_qpos(qpos[:args.nworld])["zedx_window"]
            v1[f"{w}x{h}_rerender_identical"] = bool(np.array_equal(imgs[:args.nworld], again))
            np.savez_compressed(args.out / f"v1_{w}x{h}.npz", images=imgs, obs=obs, episode=np.array(ep_id), step=np.array(step_id),
                                source=np.array(source), episode_status=np.array(status), is_final=np.array(final, np.int8),
                                frame_success=is_success(obs).astype(np.int8))
            fin = np.nonzero(np.array(final) == 1)[0]
            src = np.array(source)
            sheet = [imgs[i] for i in fin[src[fin] == "demo"][:8]] + [imgs[i] for i in fin[src[fin] == "policy"][:16]]
            rows = [sheet[i:i + 8] for i in range(0, len(sheet), 8)]
            rows = [r for r in rows if len(r) == 8]
            grid(rows, ["demo finals", "policy finals", "policy finals"][:len(rows)], [""] * 8, margin=100, header=6) \
                .save(args.out / f"v1_finals_{w}x{h}.png")
            print(f"[v1] {w}x{h}: {len(imgs)} frames, re-render identical {v1[f'{w}x{h}_rerender_identical']}", flush=True)
            del rend, renv, imgs
        report["v1"] = v1
        print("[v1] " + json.dumps(v1), flush=True)

    (args.out / "terminal_frames.json").write_text(json.dumps(report, indent=2))
    ok = report["labels"]["all_labels_agree"] and live["label_agreement_final"] == 1.0 and report["labels"]["max_reobserve_diff"] < 1e-4
    print(f"[done] labels agree {report['labels']['all_labels_agree']}, live final labels {live['label_agreement_final']:.3f}, "
          f"live next labels {live['label_agreement_next']:.3f}, reobserve max diff {report['labels']['max_reobserve_diff']:.2e} -> "
          f"{'PASS' if ok else 'CHECK'}", flush=True)


if __name__ == "__main__":
    main()
