"""Visual PushT window probe: can the T's pose be read from the reward window, for each candidate window size?

Camera: the config default (straight across from the FR3 base, 40 deg down). Candidates: --windows, e.g. 128x64, 96x96,
192x96, 128x128 (a W x H window keeps that aspect; at 40 deg the workspace is about twice as wide as high).

Data: the demos only reach yaw ~ 0 at the end, so a probe trained and tested on them can score well near the goal by always
answering 0. Here the T's pose is drawn independently instead, with labels exact by construction, and the arm is taken from
expert-demo frames, so it occludes the T as in the demos:
  near   T within +-0.08 m and +-0.3 rad of the goal, arm from one of the last 10 frames of a demo (hand over the goal)
  broad  T anywhere within +-0.25 m, any yaw, arm from any demo frame
Arms come from 160 demos for training and the other 40 for testing (fixed split). The real demo frames of the 40 test demos are
also scored, per phase, as a check that the synthetic scenes read like the real ones.
Probe: a small CNN regresses x, y (relative to the goal) and the yaw (cos, sin) from one frame.

Choice (written before the results): the smallest window (by pixel count) whose 90th-percentile yaw error on the near test set
(mean over seeds) is below 0.05 rad, the success threshold, with the 90th-percentile position error below 0.05 m. If none
qualifies, the one with the lowest near yaw p90, flagged.

  sbatch --mem=48G scripts/slurm/run_job.sh scripts/visual/window_probe.py --out results/visual/window_probe
"""
import argparse
import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from PIL import Image

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.batch_render import BatchRenderer
from trust_region_irl.environments.pusht_mjx.demos import demo_episodes
from trust_region_irl.environments.pusht_mjx.environment import PushT

POS_SCALE = 5.0
THRESH_POS, THRESH_YAW = 0.05, 0.05
NEAR_POS, NEAR_YAW, BROAD_POS = 0.08, 0.3, 0.25
LAST_FRAMES = 10


class Probe(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        for features in (32, 64, 64, 128):
            x = nn.relu(nn.Conv(features, (3, 3), strides=(2, 2))(x))
        x = nn.relu(nn.Dense(256)(x.reshape((x.shape[0], -1))))
        return nn.Dense(4)(x)


def yaw_of(quat):
    return np.angle(np.exp(2j * np.arctan2(quat[..., 3], quat[..., 0])))


def targets(xy, yaw):
    return np.column_stack([xy * POS_SCALE, np.cos(yaw), np.sin(yaw)]).astype(np.float32)


def synthetic(rng, n, arm_obs, last_obs, near):
    """n scenes: T pose drawn as described above, arm configuration from demo observations. Returns (obs-like rows whose
    first 7 entries and arm joints define the scene, xy, yaw)."""
    pool = last_obs if near else arm_obs
    obs = pool[rng.integers(len(pool), size=n)].copy()
    half = NEAR_POS if near else BROAD_POS
    xy = rng.uniform(-half, half, (n, 2))
    yaw = rng.uniform(-NEAR_YAW, NEAR_YAW, n) if near else rng.uniform(-np.pi, np.pi, n)
    obs[:, 0:2], obs[:, 2] = xy, 0.0
    obs[:, 3:7] = np.column_stack([np.cos(yaw / 2), np.zeros(n), np.zeros(n), np.sin(yaw / 2)])
    return obs, xy, yaw


def evaluate(pred, xy, yaw):
    pos_err = np.linalg.norm(pred[:, :2] / POS_SCALE - xy, axis=1)
    yaw_err = np.abs(np.angle(np.exp(1j * (np.arctan2(pred[:, 3], pred[:, 2]) - yaw))))
    stats = lambda e: {"mean": float(e.mean()), "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}
    return {"n": len(xy), "pos_m": stats(pos_err), "yaw_rad": stats(yaw_err),
            "frac_yaw_below_thresh": float(np.mean(yaw_err < THRESH_YAW)), "frac_pos_below_thresh": float(np.mean(pos_err < THRESH_POS))}


def train(images, y, seed, steps, batch=256):
    model = Probe()
    key = jax.random.PRNGKey(seed)
    params = model.init(key, jnp.zeros((1,) + images.shape[1:], jnp.uint8))
    tx = optax.adamw(optax.cosine_decay_schedule(1e-3, steps), weight_decay=1e-4)
    opt = tx.init(params)
    x_dev, y_dev = jnp.asarray(images), jnp.asarray(y)

    @jax.jit
    def step(params, opt, key, x, y):   # the data as arguments: a closed-over array becomes a compile-time constant (host OOM)
        idx = jax.random.randint(key, (batch,), 0, x.shape[0])
        loss, grads = jax.value_and_grad(lambda p: jnp.mean((model.apply(p, x[idx]) - y[idx]) ** 2))(params)
        updates, opt = tx.update(grads, opt, params)
        return optax.apply_updates(params, updates), opt, loss

    for _ in range(steps):
        key, sub = jax.random.split(key)
        params, opt, loss = step(params, opt, sub, x_dev, y_dev)
    apply = jax.jit(model.apply)
    predict = lambda imgs: np.concatenate([np.asarray(apply(params, jnp.asarray(imgs[s:s + 1024])))
                                           for s in range(0, len(imgs), 1024)])
    return predict, float(loss)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", default="128x64,96x96,192x96,128x128")
    p.add_argument("--train", type=int, default=60000)
    p.add_argument("--test", type=int, default=4000)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--nworld", type=int, default=1024)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    windows = [tuple(int(v) for v in w.split("x")) for w in args.windows.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    episodes = demo_episodes()
    rng = np.random.default_rng(0)
    test_eps = sorted(rng.permutation(len(episodes))[:40].tolist())
    train_eps = [e for e in range(len(episodes)) if e not in test_eps]
    arm = {k: np.concatenate([episodes[e] for e in eps]) for k, eps in (("train", train_eps), ("test", test_eps))}
    last = {k: np.concatenate([episodes[e][-LAST_FRAMES:] for e in eps]) for k, eps in (("train", train_eps), ("test", test_eps))}
    half = args.train // 2
    tr_near, tr_broad = synthetic(rng, half, arm["train"], last["train"], True), synthetic(rng, half, arm["train"], last["train"], False)
    te_near, te_broad = synthetic(rng, args.test, arm["test"], last["test"], True), synthetic(rng, args.test, arm["test"], last["test"], False)
    real, phase = [], []
    for e in test_eps:
        n = len(episodes[e]) - 1
        real.append(episodes[e])
        phase += [0 if t == 0 else 2 if t == n else 1 if n / 3 <= t <= 2 * n / 3 else -1 for t in range(n + 1)]
    real, phase = np.concatenate(real), np.array(phase)
    sets = {"train": (np.concatenate([tr_near[0], tr_broad[0]]), np.concatenate([tr_near[1], tr_broad[1]]),
                      np.concatenate([tr_near[2], tr_broad[2]])),
            "near": te_near, "broad": te_broad, "real": (real, real[:, 0:2], yaw_of(real[:, 3:7]))}
    # the trivial reference on the near set: always answer the goal pose (the near distribution is centred on it)
    trivial = evaluate(np.tile([0.0, 0.0, 1.0, 0.0], (args.test, 1)), te_near[1], te_near[2])
    print(f"train {len(sets['train'][0])} | near {args.test} | broad {args.test} | real {len(real)} frames of {len(test_eps)} demos | "
          f"answer-the-goal on near: yaw p90 {trivial['yaw_rad']['p90']:.3f}, pos p90 {trivial['pos_m']['p90'] * 100:.1f} cm", flush=True)

    results = []
    for w, h in windows:
        env = PushT(render=False, impl="warp", nr_envs=args.nworld, camera={**cam.DEFAULTS, "window_res": (w, h)})
        renderer = BatchRenderer(env, args.nworld)
        goal, gq, qadr, nq = np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, env.mj_model.nq
        images = {k: renderer.render_qpos(cam.qpos_from_observation(v[0], goal, gq, qadr, nq))["zedx_window"] for k, v in sets.items()}
        tag = f"{w}x{h}"
        sample = images["near"][:16]
        tiles = Image.new("RGB", (4 * w, 4 * h))
        for i, img in enumerate(sample):
            tiles.paste(Image.fromarray(img), ((i % 4) * w, (i // 4) * h))
        tiles.save(args.out / f"near_{tag}.png")
        y_train = targets(sets["train"][1], sets["train"][2])
        for seed in seeds:
            predict, loss = train(images["train"], y_train, seed, args.steps)
            r = {"window": tag, "pixels": w * h, "seed": seed, "final_train_loss": loss}
            for k in ("near", "broad"):
                r[k] = evaluate(predict(images[k]), sets[k][1], sets[k][2])
            pred_real = predict(images["real"])
            for name, code in (("real_start", 0), ("real_middle", 1), ("real_final", 2)):
                m = phase == code
                r[name] = evaluate(pred_real[m], sets["real"][1][m], sets["real"][2][m])
            results.append(r)
            print(f"{tag} seed {seed} | near yaw p90 {r['near']['yaw_rad']['p90']:.4f} median {r['near']['yaw_rad']['median']:.4f} "
                  f"pos p90 {r['near']['pos_m']['p90'] * 100:.2f} cm | broad yaw p90 {r['broad']['yaw_rad']['p90']:.4f} | "
                  f"real start/middle/final yaw mean {r['real_start']['yaw_rad']['mean']:.3f}/{r['real_middle']['yaw_rad']['mean']:.3f}/"
                  f"{r['real_final']['yaw_rad']['mean']:.3f} | loss {loss:.5f}", flush=True)
        del images, renderer, env

    summary = {}
    for w, h in windows:
        tag = f"{w}x{h}"
        rs = [r for r in results if r["window"] == tag]
        summary[tag] = {"pixels": w * h, "near_yaw_p90": float(np.mean([r["near"]["yaw_rad"]["p90"] for r in rs])),
                        "near_pos_p90_m": float(np.mean([r["near"]["pos_m"]["p90"] for r in rs])),
                        "broad_yaw_p90": float(np.mean([r["broad"]["yaw_rad"]["p90"] for r in rs]))}
    ok = [t for t, s in sorted(summary.items(), key=lambda kv: kv[1]["pixels"])
          if s["near_yaw_p90"] < THRESH_YAW and s["near_pos_p90_m"] < THRESH_POS]
    choice = {"window": ok[0], "qualified": True} if ok else \
        {"window": min(summary, key=lambda t: summary[t]["near_yaw_p90"]), "qualified": False}
    (args.out / "window_probe.json").write_text(json.dumps({"test_demos": test_eps, "steps": args.steps, "trivial_near": trivial,
                                                            "results": results, "summary": summary, "choice": choice}, indent=2))
    for t, s in summary.items():
        print(f"{t:8s} ({s['pixels']:5d} px) | near yaw p90 {s['near_yaw_p90']:.4f} | near pos p90 {s['near_pos_p90_m'] * 100:.2f} cm | "
              f"broad yaw p90 {s['broad_yaw_p90']:.4f}")
    print("choice:", json.dumps(choice))


if __name__ == "__main__":
    main()
