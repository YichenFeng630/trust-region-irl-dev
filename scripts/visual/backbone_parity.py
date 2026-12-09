"""Backbone in the training loop (GPU): the featurizer SPIRL uses (trust_region_irl/visual/featurizers.py: JitRenderer inside jit,
the backbone at visual_matmul_precision, RL-X's global bfloat16 matmul precision set) against the backbone screen's offline
extraction of the same states (BatchRenderer outside jit, JAX's default precision, as scripts/visual/backbone_screen.py).

Per backbone: the largest absolute difference, the lowest cosine similarity per state, and the relative error of the feature
norm, on --n demo states. Pass: cosine >= 0.999 on every state (the training features are the screened features up to the
matmul rounding).

  python scripts/visual/backbone_parity.py --out results/visual/backbone_parity --window 224,112 \
      --backbones dinov2_cls:results/visual/dinov2/dinov2_vits14_224x112.npz,dinov2_pool:results/visual/dinov2/dinov2_vits14_224x112.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from ml_collections import config_dict

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.batch_render import BatchRenderer
from trust_region_irl.environments.pusht_mjx.demos import demo_episodes
from trust_region_irl.environments.pusht_mjx.environment import PushT
from trust_region_irl.visual import dinov2, featurizers, feature_table
from trust_region_irl.visual.cnn import load_encoder


def offline(name, path, pca, images):
    """The backbone screen's computation (default precision, outside the training jit)."""
    if name.startswith("dinov2"):
        params = dinov2.load_params(path)
        if name == "dinov2_cls":
            fn = jax.jit(lambda im: dinov2.forward(params, im)[0])
        else:
            fn = jax.jit(lambda im: dinov2.pooled(dinov2.forward(params, im)[1]))
    else:
        W, H = images.shape[2], images.shape[1]
        fn = jax.jit(load_encoder(path, "sup" if name == "sup_cnn" else "ae", (W, H)))
    out = np.concatenate([np.asarray(fn(jnp.asarray(images[s:s + 512]))) for s in range(0, len(images), 512)])
    if name == "dinov2_pca":
        with np.load(pca) as d:
            out = (out - d["mean"]) @ d["components"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window", default="224,112")
    p.add_argument("--backbones", required=True, help="name:path[:pca],...")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=1024)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    W, H = (int(v) for v in args.window.split(","))
    env = PushT(render=False, impl="warp", nr_envs=args.chunk, camera={**cam.DEFAULTS, "window_res": (W, H)})
    demos = np.concatenate(demo_episodes())
    obs = demos[np.random.default_rng(0).choice(len(demos), args.n, replace=False)].astype(np.float32)
    q = cam.qpos_from_observation(obs, np.asarray(env.goal_pos), np.asarray(env.goal_quat), env._arm_qadr_np, env.mj_model.nq)
    images = BatchRenderer(env, args.chunk).render_qpos(q)["zedx_window"]
    report = {"window": [W, H], "n": args.n, "backbones": {}}
    for spec in args.backbones.split(","):
        parts = spec.split(":")
        name, path = parts[0], parts[1]
        pca = parts[2] if len(parts) > 2 else ""
        ref = offline(name, path, pca, images)
        algo = config_dict.ConfigDict({"visual_backbone": name, "visual_backbone_path": path, "visual_pca_path": pca,
                                       "visual_chunk": args.chunk, "visual_matmul_precision": "tensorfloat32"})
        fz = featurizers.make(algo, env)
        with jax.default_matmul_precision("bfloat16"):   # RL-X's global setting during training
            got = np.asarray(jax.jit(lambda o: feature_table.featurize_all(fz.fn, fz.chunk, o))(jnp.asarray(obs)))
        cos = np.sum(ref * got, 1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-12)
        r = {"dim": int(ref.shape[1]), "max_abs_diff": float(np.abs(ref - got).max()), "ref_abs_mean": float(np.abs(ref).mean()),
             "min_cosine": float(cos.min()), "median_cosine": float(np.median(cos)),
             "norm_rel_err_max": float(np.max(np.abs(np.linalg.norm(got, axis=1) / np.linalg.norm(ref, axis=1) - 1)))}
        r["pass"] = r["min_cosine"] >= 0.999
        report["backbones"][name] = r
        print(f"[{name}] {json.dumps(r)}", flush=True)
    (args.out / "backbone_parity.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
