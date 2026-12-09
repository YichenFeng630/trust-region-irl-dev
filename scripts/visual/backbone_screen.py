"""V2: offline screening of frozen image backbones and of the reward window for visual SPIRL (GPU, one job).

Question: which frozen backbone (and which window size) lets an MLP of the online encoder's size read the T's pose near the goal,
tell "just inside the success region" from "just outside", and do so whatever the arm does. The selection rule is written below,
before the results; the numbers are suggestions.

Windows: --windows, default 196x98 and 224x112 (multiples of DINOv2's 14-pixel patch, rendered at that size).
Candidates (frozen features, then the probes):
  dino_cls     DINOv2 ViT-S/14 CLS token, 384-d (trust_region_irl/visual/dinov2.py, JAX port checked against the official model)
  dino_pool    DINOv2 patch tokens averaged over a 2 x 4 grid of regions, 3072-d
  dino_pca     dino_pool projected on its first 256 principal components (fitted on the training images: part of the backbone)
  ae_cnn       a small conv autoencoder trained on the task's training images (no pose labels); its 256-d code
Bounds:
  sup_cnn      the same conv trunk trained to regress the pose (window_probe.py's probe), its 256-d penultimate layer; its own
               head is the upper bound of the near-goal yaw error
  rand_cnn     the same trunk at random initialisation, 256-d
Data (as window_probe.py; T pose drawn independently of the arm, arm from expert-demo frames, demos split 160 train / 40 test):
  train 60k (half near, half broad) | near 4k, broad 4k test (test-demo arms) | real: every frame of the 40 test demos
  pairs: 2 x 2 images per quad, T just inside / just outside the success region (position and orientation error < 0.05) x two
         arm poses from the last frames of test demos (the hand over the goal). Half the quads cross the boundary in position
         (radius 3-4.5 cm vs 5.5-7 cm, same yaw within +-0.035 rad), half in yaw (0.025-0.045 vs 0.055-0.075 rad, same position
         within 3.5 cm).
  goal: the true final frames of the 160 training demos (the "demo end" a goal-distance reward would chase)
Probes on standardised frozen features: an MLP 256-256-64 (the online BYOL encoder's size) + linear head to (5x, 5y, cos yaw,
sin yaw), two seeds; and ridge regression as a reference. Reported per candidate and window:
  near / broad / real-demo-phase errors (position, yaw, distance to goal; mean, median, p90)
  pairs: inside-vs-outside ranked right (by the predicted error max(pos, yaw) / 0.05, per arm), success classified right, and
         the ranking flipped by changing only the arm
  raw distance (diagnostic, not part of the qualification): the feature distance (L2 and cosine) to the mean goal embedding,
         ranked right on the pairs and flipped by the arm; and how far the features move when only the arm changes vs when only
         the T crosses the boundary
  occlusion tail: near-set errors binned by the fraction of the T hidden by the arm (renders with and without the arm)
  speed: rendering per window; DINOv2 forward (float32, bfloat16); conv trunk forward; backbone hours per 1e8 frames
Saved per window (backbones_<W>x<H>/): the PCA (mean, components), the autoencoder and the supervised CNN (flax msgpack).

Selection rule (written before the results; suggested values):
  1 window: the smallest whose sup_cnn near-goal yaw p90 <= 0.05 rad; if none, 224x112, flagged.
  2 qualify (in that window): MLP near yaw p90 <= 1.5 x sup_cnn's, near position p90 <= 2 cm, pairs ranked right >= 90 %,
    flipped by the arm <= 10 %.
  3 choose: among the qualified candidates the cheapest backbone per frame (the retraining table's GPU hours follow it); if
    ae_cnn and a DINOv2 candidate both qualify, ae_cnn.
  4 fairness: the raw-distance diagnostic is reported for every candidate; if the choice is not the best by raw distance, the
    retraining table gets a goal-distance row on the best one.

  sbatch --qos=debug --gres=gpu:1 -c 8 --mem=56G -t 03:00:00 scripts/slurm/run_job.sh scripts/visual/backbone_screen.py \
      --dinov2 results/visual/dinov2 --out results/visual/backbone_screen
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax
from PIL import Image

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.batch_render import BatchRenderer
from trust_region_irl.environments.pusht_mjx.demos import demo_episodes
from trust_region_irl.environments.pusht_mjx.environment import PushT
from trust_region_irl.visual import dinov2
from trust_region_irl.visual.cnn import AutoEncoder, PoseCNN

POS_SCALE = 5.0
THRESH = 0.05                       # the env's success threshold (position m, orientation rad)
NEAR_POS, NEAR_YAW, BROAD_POS = 0.08, 0.3, 0.25
LAST_FRAMES = 10
CANDIDATES = ("dino_cls", "dino_pool", "dino_pca", "ae_cnn")
BOUNDS = ("sup_cnn", "rand_cnn")
OCC_BINS = (0.0, 1e-9, 0.1, 0.3, 1.0001)   # fraction of the T hidden: 0, (0, 0.1], (0.1, 0.3], > 0.3
RULE = {"window_yaw_p90": 0.05, "yaw_vs_sup": 1.5, "pos_p90_m": 0.02, "pairs_right": 0.90, "arm_flip": 0.10}


# --------------------------------------------------------------------------------------------------------------- data #
def quat_yaw(yaw):
    return np.column_stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)])


def yaw_of(quat):
    return np.angle(np.exp(2j * np.arctan2(quat[..., 3], quat[..., 0])))


def scenes(rng, arm_rows, xy, yaw):
    """Observation rows: arm (and the rest) from arm_rows, the T at (xy, yaw) on the table."""
    obs = arm_rows.copy()
    obs[:, 0:2], obs[:, 2], obs[:, 3:7] = xy, 0.0, quat_yaw(yaw)
    return obs


def synthetic(rng, n, arm_obs, last_obs, near):
    pool = last_obs if near else arm_obs
    half = NEAR_POS if near else BROAD_POS
    xy = rng.uniform(-half, half, (n, 2))
    yaw = rng.uniform(-NEAR_YAW, NEAR_YAW, n) if near else rng.uniform(-np.pi, np.pi, n)
    return scenes(rng, pool[rng.integers(len(pool), size=n)], xy, yaw), xy, yaw


def pair_quads(rng, q, last_obs):
    """q quads (in_a, out_a, in_b, out_b): T just inside / just outside the success region x arms a, b. Returns obs (4q, 24),
    xy, yaw, inside (4q,) and the crossing kind per quad (0 position, 1 yaw)."""
    kind = rng.integers(2, size=q)
    xy_in, xy_out = np.zeros((q, 2)), np.zeros((q, 2))
    yaw_in, yaw_out = np.zeros(q), np.zeros(q)
    theta = rng.uniform(-np.pi, np.pi, q)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    pos = kind == 0
    r_in, r_out = rng.uniform(0.03, 0.045, q), rng.uniform(0.055, 0.07, q)
    yaw_same = rng.uniform(-0.035, 0.035, q)
    xy_in[pos], xy_out[pos] = unit[pos] * r_in[pos, None], unit[pos] * r_out[pos, None]
    yaw_in[pos] = yaw_out[pos] = yaw_same[pos]
    rot = ~pos
    r_same = rng.uniform(0.0, 0.035, q)
    sign = rng.choice([-1.0, 1.0], q)
    xy_in[rot] = xy_out[rot] = unit[rot] * r_same[rot, None]
    yaw_in[rot] = sign[rot] * rng.uniform(0.025, 0.045, rot.sum())
    yaw_out[rot] = sign[rot] * rng.uniform(0.055, 0.075, rot.sum())
    ia, ib = rng.integers(len(last_obs), size=q), rng.integers(len(last_obs), size=q)
    same = ia == ib
    ib[same] = (ib[same] + 1) % len(last_obs)
    xy = np.stack([xy_in, xy_out, xy_in, xy_out], 1).reshape(-1, 2)
    yaw = np.stack([yaw_in, yaw_out, yaw_in, yaw_out], 1).reshape(-1)
    arms = np.stack([last_obs[ia], last_obs[ia], last_obs[ib], last_obs[ib]], 1).reshape(-1, last_obs.shape[1])
    inside = np.tile([True, False, True, False], q)
    return scenes(rng, arms, xy, yaw), xy, yaw, inside, kind


def build_sets(args):
    episodes = demo_episodes()
    rng = np.random.default_rng(0)
    test_eps = sorted(rng.permutation(len(episodes))[:40].tolist())   # the window probe's split
    train_eps = [e for e in range(len(episodes)) if e not in test_eps]
    arm = {k: np.concatenate([episodes[e] for e in eps]) for k, eps in (("train", train_eps), ("test", test_eps))}
    last = {k: np.concatenate([episodes[e][-LAST_FRAMES:] for e in eps]) for k, eps in (("train", train_eps), ("test", test_eps))}
    half = args.train // 2
    tr_n, tr_b = synthetic(rng, half, arm["train"], last["train"], True), synthetic(rng, half, arm["train"], last["train"], False)
    sets = {"train": tuple(np.concatenate([a, b]) for a, b in zip(tr_n, tr_b)),
            "near": synthetic(rng, args.test, arm["test"], last["test"], True),
            "broad": synthetic(rng, args.test, arm["test"], last["test"], False)}
    real, phase = [], []
    for e in test_eps:
        n = len(episodes[e]) - 1
        real.append(episodes[e])
        phase += [0 if t == 0 else 2 if t == n else 1 if n / 3 <= t <= 2 * n / 3 else -1 for t in range(n + 1)]
    real = np.concatenate(real)
    sets["real"] = (real, real[:, 0:2], yaw_of(real[:, 3:7]))
    obs, xy, yaw, inside, kind = pair_quads(rng, args.quads, last["test"])
    sets["pairs"] = (obs, xy, yaw)
    goal = np.stack([episodes[e][-1] for e in train_eps])
    sets["goal"] = (goal, goal[:, 0:2], yaw_of(goal[:, 3:7]))
    return sets, np.array(phase), inside, kind, test_eps


# ------------------------------------------------------------------------------------------------------------- models #
class MLPProbe(nn.Module):
    @nn.compact
    def __call__(self, x):
        for f in (256, 256, 64):
            x = nn.relu(nn.Dense(f)(x))
        return nn.Dense(4)(x)


def fit(model, x, y, loss_fn, seed, steps, batch, lr=1e-3):
    """Adam (cosine decay, weight decay 1e-4) on random minibatches of device arrays x (and y)."""
    key = jax.random.PRNGKey(seed)
    params = model.init(key, x[:1])
    tx = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=1e-4)
    opt = tx.init(params)

    @jax.jit
    def step(params, opt, key, x, y):   # data as arguments: a closed-over array becomes a compile-time constant
        idx = jax.random.randint(key, (batch,), 0, x.shape[0])
        loss, grads = jax.value_and_grad(lambda p: loss_fn(model.apply(p, x[idx]), x[idx], None if y is None else y[idx]))(params)
        updates, opt = tx.update(grads, opt, params)
        return optax.apply_updates(params, updates), opt, loss

    for _ in range(steps):
        key, sub = jax.random.split(key)
        params, opt, loss = step(params, opt, sub, x, y)
    return params, float(loss)


def batched(fn, arrays, chunk=1024):
    """fn over fixed-size chunks (the last one padded, so fn compiles once per chunk size)."""
    out = []
    for s in range(0, len(arrays), chunk):
        a = arrays[s:s + chunk]
        n = len(a)
        if n < chunk:
            a = np.concatenate([a, np.repeat(a[-1:], chunk - n, axis=0)])
        out.append(np.asarray(fn(jnp.asarray(a)))[:n])
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------------------ metrics #
def targets(xy, yaw):
    return np.column_stack([xy * POS_SCALE, np.cos(yaw), np.sin(yaw)]).astype(np.float32)


def decode(pred):
    return pred[:, :2] / POS_SCALE, np.arctan2(pred[:, 3], pred[:, 2])


def stats(e):
    return {"mean": float(np.mean(e)), "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}


def pose_errors(pred, xy, yaw):
    pxy, pyaw = decode(pred)
    return np.linalg.norm(pxy - xy, axis=1), np.abs(np.angle(np.exp(1j * (pyaw - yaw)))), \
        np.abs(np.linalg.norm(pxy, axis=1) - np.linalg.norm(xy, axis=1))


def evaluate(pred, xy, yaw):
    pos, yw, dist = pose_errors(pred, xy, yaw)
    return {"n": int(len(xy)), "pos_m": stats(pos), "yaw_rad": stats(yw), "dist_m": stats(dist)}


def pair_metrics(score, inside, kind):
    """score: per image, lower = closer to success. Quads (in_a, out_a, in_b, out_b)."""
    s = score.reshape(-1, 4)
    right_a, right_b = s[:, 0] < s[:, 1], s[:, 2] < s[:, 3]
    out = {"ranked_right": float(np.mean(np.concatenate([right_a, right_b]))), "arm_flip": float(np.mean(right_a != right_b)),
           "both_right": float(np.mean(right_a & right_b))}
    for name, k in (("pos_cross", 0), ("yaw_cross", 1)):
        m = kind == k
        out[name] = {"ranked_right": float(np.mean(np.concatenate([right_a[m], right_b[m]]))),
                     "arm_flip": float(np.mean(right_a[m] != right_b[m]))}
    return out


def probe_pair_metrics(pred, inside, kind):
    pxy, pyaw = decode(pred)
    score = np.maximum(np.linalg.norm(pxy, axis=1), np.abs(pyaw)) / THRESH
    out = pair_metrics(score, inside, kind)
    out["classified_right"] = float(np.mean((score < 1.0) == inside))
    return out


def occlusion_tail(pred, xy, yaw, occ):
    pos, yw, _ = pose_errors(pred, xy, yaw)
    out = {}
    for key, lo, hi in zip(("none", "0-0.1", "0.1-0.3", ">0.3"), OCC_BINS[:-1], OCC_BINS[1:]):
        m = (occ >= lo) & (occ < hi)
        out[key] = {"n": int(m.sum()), "yaw_p90": float(np.percentile(yw[m], 90)) if m.sum() >= 10 else None,
                    "pos_p90_m": float(np.percentile(pos[m], 90)) if m.sum() >= 10 else None}
    return out


def ridge(xtr, ytr, lam=1.0):
    x = np.concatenate([xtr, np.ones((len(xtr), 1), xtr.dtype)], 1).astype(np.float64)
    w = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ ytr.astype(np.float64))
    return lambda f: np.concatenate([f, np.ones((len(f), 1), f.dtype)], 1) @ w


# -------------------------------------------------------------------------------------------------------- rendering #
def render_all(env, nworld, sets, without_robot=False):
    rend = BatchRenderer(env, nworld, without_robot=without_robot)
    goal, gq, qadr, nq = np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, env.mj_model.nq
    out = {k: rend.render_qpos(cam.qpos_from_observation(v[0], goal, gq, qadr, nq))["zedx_window"] for k, v in sets.items()}
    return out, rend


def occlusion_fraction(env, nworld, obs):
    """Fraction of the T's pixels that the arm hides: T pixels = where the arm-less render differs from the arm-less render
    with the T moved out of view; hidden = those of them where the full render differs from the arm-less one."""
    goal, gq, qadr, nq = np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, env.mj_model.nq
    q = cam.qpos_from_observation(obs, goal, gq, qadr, nq)
    q_away = q.copy()
    q_away[:, 0] += 5.0
    full = BatchRenderer(env, nworld).render_qpos(q)["zedx_window"].astype(np.int16)
    bare_r = BatchRenderer(env, nworld, without_robot=True)
    bare = bare_r.render_qpos(q)["zedx_window"].astype(np.int16)
    empty = bare_r.render_qpos(q_away)["zedx_window"].astype(np.int16)
    t_mask = np.abs(bare - empty).max(-1) > 20
    hidden = t_mask & (np.abs(full - bare).max(-1) > 20)
    return hidden.sum((1, 2)) / np.maximum(t_mask.sum((1, 2)), 1), t_mask.sum((1, 2))


def speed(fn, x, reps=5):
    fn(x).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn(x)
    out.block_until_ready()
    return reps * x.shape[0] / (time.perf_counter() - t0)


# -------------------------------------------------------------------------------------------------------------- main #
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dinov2", type=Path, required=True, help="folder with dinov2_vits14_<W>x<H>.npz (dinov2_convert.py)")
    p.add_argument("--windows", default="196x98,224x112")
    p.add_argument("--train", type=int, default=60000)
    p.add_argument("--test", type=int, default=4000)
    p.add_argument("--quads", type=int, default=2000)
    p.add_argument("--cnn-steps", type=int, default=15000)
    p.add_argument("--probe-steps", type=int, default=20000)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--nworld", type=int, default=1024)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    windows = [tuple(int(v) for v in w.split("x")) for w in args.windows.split(",")]
    t_start = time.time()
    log = lambda msg: print(f"[{(time.time() - t_start) / 60:6.1f} min] {msg}", flush=True)

    sets, phase, inside, kind, test_eps = build_sets(args)
    y_train = targets(sets["train"][1], sets["train"][2])
    log(f"sets: " + ", ".join(f"{k} {len(v[0])}" for k, v in sets.items()) + f" | quads {args.quads} "
        f"(position-crossing {int(np.sum(kind == 0))}, yaw-crossing {int(np.sum(kind == 1))}) | device {jax.devices()[0].device_kind}")
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "rule": RULE, "test_demos": test_eps,
              "device": jax.devices()[0].device_kind, "windows": {}}

    for W, H in windows:
        tag = f"{W}x{H}"
        res = {"speed": {}}
        env = PushT(render=False, impl="warp", nr_envs=args.nworld, camera={**cam.DEFAULTS, "window_res": (W, H)})
        images, rend = render_all(env, args.nworld, sets)
        goal, gq, qadr, nq = np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, env.mj_model.nq
        qb = jnp.asarray(cam.qpos_from_observation(sets["train"][0][:args.nworld], goal, gq, qadr, nq), jnp.float32)
        render_fn = lambda q: rend._rgb[0](rend.ctx, rend._render(env.mjx_model, rend._refit(env.mjx_model, rend._place(q), rend.ctx),
                                                                  rend.ctx)[0])   # kinematics, BVH refit, render, unpack
        res["speed"]["render_images_per_s"] = speed(render_fn, qb)
        occ, t_pixels = occlusion_fraction(env, args.nworld, np.concatenate([sets["near"][0], sets["pairs"][0]]))
        occ_near, occ_pairs = occ[:args.test], occ[args.test:]
        res["occlusion"] = {"near_mean": float(occ_near.mean()), "near_frac_any": float(np.mean(occ_near > 0)),
                            "near_frac_over_0.3": float(np.mean(occ_near > 0.3)), "t_pixels_median": float(np.median(t_pixels))}
        log(f"{tag}: rendered {sum(len(v) for v in images.values())} images, {res['speed']['render_images_per_s']:.0f} images/s; "
            f"near-set T hidden: any {res['occlusion']['near_frac_any']:.2f}, >30 % {res['occlusion']['near_frac_over_0.3']:.3f}; "
            f"T pixels median {res['occlusion']['t_pixels_median']:.0f}")
        # example quads for viewing
        ex = images["pairs"][:32].reshape(8, 4, H, W, 3)
        sheet = Image.new("RGB", (4 * W, 8 * H))
        for i in range(8):
            for j in range(4):
                sheet.paste(Image.fromarray(ex[i, j]), (j * W, i * H))
        sheet.save(args.out / f"pairs_{tag}.png")
        del rend, env

        x_train_dev = jnp.asarray(images["train"])
        feats = {}
        # ---- DINOv2
        params = dinov2.load_params(args.dinov2 / f"dinov2_vits14_{tag}.npz")
        cls_fn = jax.jit(lambda im: dinov2.forward(params, im)[0])
        both_fn = jax.jit(lambda im: (lambda c, pt: jnp.concatenate([c, dinov2.pooled(pt)], 1))(*dinov2.forward(params, im)))
        for k, v in images.items():
            f = batched(both_fn, v, 512)
            feats.setdefault("dino_cls", {})[k], feats.setdefault("dino_pool", {})[k] = f[:, :384], f[:, 384:]
        mu = feats["dino_pool"]["train"].mean(0)
        _, _, vt = np.linalg.svd(feats["dino_pool"]["train"][::4] - mu, full_matrices=False)   # 15k rows suffice for 256 axes
        comps = vt[:256].T
        feats["dino_pca"] = {k: (v - mu) @ comps for k, v in feats["dino_pool"].items()}
        art = args.out / f"backbones_{tag}"
        art.mkdir(exist_ok=True)
        np.savez(art / "dino_pca.npz", mean=mu.astype(np.float32), components=comps.astype(np.float32))
        b = jnp.asarray(images["train"][:1024])
        for name, dt in (("float32", jnp.float32), ("bfloat16", jnp.bfloat16)):
            fn = jax.jit(lambda im, dt=dt: dinov2.pooled(dinov2.forward(params, im, dtype=dt)[1]))
            res["speed"][f"dinov2_{name}_images_per_s"] = speed(fn, b)
        log(f"{tag}: DINOv2 features done ({res['speed']['dinov2_float32_images_per_s']:.0f} / "
            f"{res['speed']['dinov2_bfloat16_images_per_s']:.0f} images/s float32 / bfloat16)")

        # ---- supervised pose CNN (upper bound), two seeds; features of seed 0
        sup = {}
        y_dev = jnp.asarray(y_train)
        for seed in seeds:
            model = PoseCNN()
            prm, loss = fit(model, x_train_dev, y_dev, lambda pr, x, y: jnp.mean((pr - y) ** 2), seed, args.cnn_steps, 256)
            head = jax.jit(lambda im, prm=prm: model.apply(prm, im))
            sup[seed] = {k: batched(head, images[k]) for k in ("near", "broad", "real", "pairs")}
            sup[seed]["final_train_loss"] = loss
            if seed == seeds[0]:
                (art / "sup_cnn.msgpack").write_bytes(flax.serialization.to_bytes(prm))
                fe = jax.jit(lambda im, prm=prm: model.apply(prm, im, features=True))
                feats["sup_cnn"] = {k: batched(fe, v) for k, v in images.items()}
                res["speed"]["cnn_trunk_images_per_s"] = speed(fe, b)
        log(f"{tag}: supervised CNN done (loss {[sup[s]['final_train_loss'] for s in seeds]})")

        # ---- random CNN (lower bound)
        model = PoseCNN()
        prm = model.init(jax.random.PRNGKey(0), x_train_dev[:1])
        fe = jax.jit(lambda im: model.apply(prm, im, features=True))
        feats["rand_cnn"] = {k: batched(fe, v) for k, v in images.items()}

        # ---- task autoencoder (no labels)
        ae = AutoEncoder(shape=(H, W))
        prm, loss = fit(ae, x_train_dev, None, lambda rec, x, y: jnp.mean((rec - x.astype(jnp.float32) / 255.0) ** 2),
                        seeds[0], args.cnn_steps, 128)
        (art / "ae_cnn.msgpack").write_bytes(flax.serialization.to_bytes(prm))
        fe = jax.jit(lambda im: ae.apply(prm, im, features=True))
        feats["ae_cnn"] = {k: batched(fe, v) for k, v in images.items()}
        recon = np.asarray(jax.jit(lambda im: ae.apply(prm, im))(jnp.asarray(images["near"][:8])))
        Image.fromarray(np.concatenate([np.concatenate(list(images["near"][:8]), 1),
                                        np.concatenate(list((recon * 255).round().astype(np.uint8)), 1)], 0)).save(args.out / f"ae_recon_{tag}.png")
        res["ae_final_loss"] = loss
        log(f"{tag}: autoencoder done (reconstruction MSE {loss:.5f})")
        del x_train_dev

        # ---- upper bound: the supervised CNN's own head
        res["sup_cnn_head"] = {
            "near": {s: evaluate(sup[s]["near"], *sets["near"][1:]) for s in seeds},
            "broad": {s: evaluate(sup[s]["broad"], *sets["broad"][1:]) for s in seeds},
            "pairs": {s: probe_pair_metrics(sup[s]["pairs"], inside, kind) for s in seeds},
            "tail": {s: occlusion_tail(sup[s]["near"], *sets["near"][1:], occ_near) for s in seeds}}
        res["sup_yaw_p90"] = float(np.mean([res["sup_cnn_head"]["near"][s]["yaw_rad"]["p90"] for s in seeds]))
        res["sup_pos_p90_m"] = float(np.mean([res["sup_cnn_head"]["near"][s]["pos_m"]["p90"] for s in seeds]))

        # ---- probes and diagnostics per candidate
        res["candidates"] = {}
        for name in CANDIDATES + BOUNDS:
            f = feats[name]
            m, s = f["train"].mean(0), f["train"].std(0) + 1e-6
            z = {k: ((v - m) / s).astype(np.float32) for k, v in f.items()}
            r = {"dim": int(f["train"].shape[1]), "mlp": {}}
            zdev = jnp.asarray(z["train"])
            for seed in seeds:
                probe = MLPProbe()
                prm, loss = fit(probe, zdev, jnp.asarray(y_train), lambda pr, x, y: jnp.mean((pr - y) ** 2), seed, args.probe_steps, 512)
                pred = {k: np.asarray(jax.jit(probe.apply)(prm, jnp.asarray(z[k]))) for k in ("near", "broad", "real", "pairs")}
                rr = {"final_train_loss": loss, "near": evaluate(pred["near"], *sets["near"][1:]),
                      "broad": evaluate(pred["broad"], *sets["broad"][1:]),
                      "pairs": probe_pair_metrics(pred["pairs"], inside, kind),
                      "tail": occlusion_tail(pred["near"], *sets["near"][1:], occ_near)}
                for ph, code in (("real_start", 0), ("real_middle", 1), ("real_final", 2)):
                    mk = phase == code
                    rr[ph] = evaluate(pred["real"][mk], sets["real"][1][mk], sets["real"][2][mk])
                r["mlp"][seed] = rr
            del zdev
            lin = ridge(z["train"], y_train)
            r["linear"] = {"near": evaluate(lin(z["near"]), *sets["near"][1:]), "pairs": probe_pair_metrics(lin(z["pairs"]), inside, kind)}
            # raw distance to the mean goal embedding (unstandardised features), and arm-vs-T movement (standardised)
            g = f["goal"].mean(0)
            fp = f["pairs"]
            l2 = np.linalg.norm(fp - g, axis=1)
            cosd = 1 - fp @ g / (np.linalg.norm(fp, axis=1) * np.linalg.norm(g) + 1e-12)
            zp = z["pairs"].reshape(-1, 4, z["pairs"].shape[1])
            arm_move = np.linalg.norm(zp[:, 0] - zp[:, 2], axis=1)
            t_move = np.linalg.norm(zp[:, 0] - zp[:, 1], axis=1)
            r["raw_distance"] = {"l2": pair_metrics(l2, inside, kind), "cosine": pair_metrics(cosd, inside, kind),
                                 "arm_move_over_t_move_median": float(np.median(arm_move / (t_move + 1e-9)))}
            mean_over = lambda key, sub: float(np.mean([r["mlp"][sd][key][sub]["p90"] for sd in seeds]))
            r["summary"] = {"near_yaw_p90": mean_over("near", "yaw_rad"), "near_pos_p90_m": mean_over("near", "pos_m"),
                            "near_dist_p90_m": mean_over("near", "dist_m"), "broad_yaw_p90": mean_over("broad", "yaw_rad"),
                            "real_final_yaw_p90": mean_over("real_final", "yaw_rad"),
                            "pairs_ranked_right": float(np.mean([r["mlp"][sd]["pairs"]["ranked_right"] for sd in seeds])),
                            "pairs_arm_flip": float(np.mean([r["mlp"][sd]["pairs"]["arm_flip"] for sd in seeds])),
                            "pairs_classified_right": float(np.mean([r["mlp"][sd]["pairs"]["classified_right"] for sd in seeds])),
                            "linear_near_yaw_p90": r["linear"]["near"]["yaw_rad"]["p90"],
                            "raw_l2_ranked_right": r["raw_distance"]["l2"]["ranked_right"],
                            "raw_l2_arm_flip": r["raw_distance"]["l2"]["arm_flip"],
                            "raw_cos_ranked_right": r["raw_distance"]["cosine"]["ranked_right"],
                            "arm_move_over_t_move": r["raw_distance"]["arm_move_over_t_move_median"]}
            res["candidates"][name] = r
            sm = r["summary"]
            log(f"{tag} {name:9s} ({r['dim']:4d}-d) | MLP near yaw p90 {sm['near_yaw_p90']:.4f} pos p90 {sm['near_pos_p90_m'] * 100:.2f} cm | "
                f"pairs right {sm['pairs_ranked_right']:.3f} flip {sm['pairs_arm_flip']:.3f} class {sm['pairs_classified_right']:.3f} | "
                f"linear yaw p90 {sm['linear_near_yaw_p90']:.3f} | raw L2 right {sm['raw_l2_ranked_right']:.3f} flip {sm['raw_l2_arm_flip']:.3f} | "
                f"arm/T move {sm['arm_move_over_t_move']:.2f}")
        frame_cost = {"dino_cls": res["speed"]["dinov2_float32_images_per_s"], "dino_pool": res["speed"]["dinov2_float32_images_per_s"],
                      "dino_pca": res["speed"]["dinov2_float32_images_per_s"], "ae_cnn": res["speed"]["cnn_trunk_images_per_s"]}
        res["backbone_hours_per_1e8_frames"] = {k: 1e8 / v / 3600 for k, v in frame_cost.items()}
        res["render_hours_per_1e8_frames"] = 1e8 / res["speed"]["render_images_per_s"] / 3600
        log(f"{tag}: sup head near yaw p90 {res['sup_yaw_p90']:.4f}, pos p90 {res['sup_pos_p90_m'] * 100:.2f} cm | backbone h/1e8 frames "
            + ", ".join(f"{k} {v:.2f}" for k, v in res["backbone_hours_per_1e8_frames"].items()) + f" | render {res['render_hours_per_1e8_frames']:.2f}")
        report["windows"][tag] = res
        (args.out / "backbone_screen.json").write_text(json.dumps(report, indent=2))
        del images, feats

    # ---- selection, by the rule written above
    by_px = sorted(report["windows"], key=lambda t: np.prod([int(v) for v in t.split("x")]))
    ok = [t for t in by_px if report["windows"][t]["sup_yaw_p90"] <= RULE["window_yaw_p90"]]
    window = ok[0] if ok else ("224x112" if "224x112" in report["windows"] else by_px[-1])
    res = report["windows"][window]
    qual = {}
    for name in CANDIDATES:
        sm = res["candidates"][name]["summary"]
        checks = {"yaw": sm["near_yaw_p90"] <= RULE["yaw_vs_sup"] * res["sup_yaw_p90"], "pos": sm["near_pos_p90_m"] <= RULE["pos_p90_m"],
                  "pairs": sm["pairs_ranked_right"] >= RULE["pairs_right"], "flip": sm["pairs_arm_flip"] <= RULE["arm_flip"]}
        qual[name] = {"qualified": all(checks.values()), "checks": checks}
    qualified = [n for n in CANDIDATES if qual[n]["qualified"]]
    if "ae_cnn" in qualified:
        choice = "ae_cnn"
    elif qualified:
        choice = min(qualified, key=lambda n: res["backbone_hours_per_1e8_frames"][n])
    else:
        choice = None
    best_raw = max(CANDIDATES, key=lambda n: res["candidates"][n]["summary"]["raw_l2_ranked_right"])
    report["selection"] = {"window": window, "window_qualified": bool(ok), "candidates": qual, "choice": choice,
                           "best_by_raw_distance": best_raw,
                           "extra_goal_distance_row": None if choice in (None, best_raw) else best_raw}
    (args.out / "backbone_screen.json").write_text(json.dumps(report, indent=2))
    log("selection: " + json.dumps(report["selection"]))


if __name__ == "__main__":
    main()
