"""Featurizers of visual SPIRL (reward_type "byol-visual"): observations -> the features the discriminator reads.

Every featurizer maps a chunk of observations (chunk, obs_dim) to features (chunk, D) inside jitted code. The image ones render
the reward window from the observations (JitRenderer: exact for PushT, the observation gives the scene's qpos) and run a frozen
backbone; the policy and critic keep reading the observations.

  identity     the observation itself, no rendering, and the discriminator keeps the state version's input indices: the
               visual code path (feature table, expert features) with the state version's numbers, for the bit-exact check
  pool         the window averaged over 8 x 8 pixel blocks (a test backbone: cheap, exact to recompute)
  dinov2_cls   DINOv2 ViT-S/14 CLS token (384), trust_region_irl/visual/dinov2.py, weights from visual_backbone_path
  dinov2_pool  its patch tokens averaged over 2 x 4 regions (3072)
  dinov2_pca   dinov2_pool projected on the 256 principal components of visual_pca_path (mean, components)
  ae_cnn       the 256-d code of the task autoencoder trained by backbone_screen.py (visual_backbone_path: ae_cnn.msgpack)
  sup_cnn      the pose CNN's 256-d layer (pose labels: a reference, not a reward backbone)
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp

POOL = 8


@dataclass
class Featurizer:
    name: str
    dim: int
    chunk: int
    fn: Callable                 # (chunk, obs_dim) observations -> (chunk, dim) float32 features
    input_indices: tuple         # the discriminator's input indices into the features (() = all)
    renders: bool                # uses the Warp renderer (then the training function is jitted without the one-seed vmap)


def make(algo_config, env):
    name = str(algo_config.visual_backbone)
    chunk = int(algo_config.visual_chunk)
    obs_dim = env.single_observation_space.shape[0]
    if name == "identity":
        return Featurizer(name, obs_dim, chunk, lambda o: o, tuple(int(i) for i in env.encoder_input_indices), False)

    if getattr(env, "camera_info", None) is None:
        raise ValueError(f"visual_backbone {name} renders the reward window: build the env with --environment.camera=True")
    from trust_region_irl.environments.pusht_mjx.batch_render import JitRenderer
    renderer = JitRenderer(env, nworld=chunk)
    W, H = renderer.window

    if name == "pool":
        def backbone(images):
            x = images.astype(jnp.float32).reshape(images.shape[0], H // POOL, POOL, W // POOL, POOL, 3)
            return x.mean(axis=(2, 4)).reshape(images.shape[0], -1)
        dim = (H // POOL) * (W // POOL) * 3
    elif name in ("dinov2_cls", "dinov2_pool", "dinov2_pca"):
        from trust_region_irl.visual import dinov2
        params = dinov2.load_params(str(algo_config.visual_backbone_path))
        if tuple(params["grid"]) != (H // dinov2.PATCH, W // dinov2.PATCH):
            raise ValueError(f"{algo_config.visual_backbone_path} is for a {params['grid']} patch grid, the window is {W}x{H}")
        if name == "dinov2_cls":
            backbone, dim = (lambda images: dinov2.forward(params, images)[0]), 384
        elif name == "dinov2_pool":
            backbone, dim = (lambda images: dinov2.pooled(dinov2.forward(params, images)[1])), 3072
        else:
            with np.load(str(algo_config.visual_pca_path)) as d:
                mean, comps = jnp.asarray(d["mean"]), jnp.asarray(d["components"])
            backbone, dim = (lambda images: (dinov2.pooled(dinov2.forward(params, images)[1]) - mean) @ comps), int(comps.shape[1])
    elif name in ("ae_cnn", "sup_cnn"):
        from trust_region_irl.visual.cnn import load_encoder
        backbone, dim = load_encoder(str(algo_config.visual_backbone_path), "sup" if name == "sup_cnn" else "ae", (W, H)), 256
    else:
        raise ValueError(f"unknown visual_backbone {name!r}")
    # RL-X sets JAX's default matmul precision to bfloat16 for the whole run; the backbone runs at its own precision
    # (visual_matmul_precision, default tensorfloat32 = what the backbone screen measured), so its features do not depend on it
    precision = str(algo_config.get("visual_matmul_precision", "tensorfloat32"))
    # the tables' storage type: bfloat16 halves them (3072-d at 4096 x 128 states: 6.4 GB per table in float32); the
    # discriminator converts each minibatch back to float32
    dtype = jnp.dtype(str(algo_config.get("visual_feature_dtype", "float32")))

    def fn(obs):
        images = renderer.images(obs)
        with jax.default_matmul_precision(precision):
            return backbone(images).astype(dtype)
    return Featurizer(name, dim, chunk, fn, (), True)


# ------------------------------------------------------------------------------------------------- the export package #
PACKAGE_DIR = "visual"   # inside a checkpoint archive
FILE_KEYS = ("visual_backbone_path", "visual_pca_path")


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def camera_signature(env):
    """What fixes the reward window's pixels: camera pose, window intrinsics and resolution, goal marker (JSON-able)."""
    info = env.camera_info
    return {"cam_pos": [float(v) for v in np.ravel(info["cam_pos"])], "cam_rot": [float(v) for v in np.ravel(info["cam_rot"])],
            "window_intrinsics": [float(v) for v in info["intrinsics"]], "window_res": [int(v) for v in info["window_res"]],
            "window_half_extent": float(info["window_half_extent"]), "goal_marker": str(info["goal_marker"])}


def write_package(dest_dir, algo_config, env, featurizer):
    """Into a checkpoint folder: <dest>/visual/ with copies of the backbone files and visual.json (backbone, feature width,
    chunk, the camera signature, the files' sha256). A checkpoint then reloads with the reward it was trained with."""
    import json
    import os
    import shutil
    pkg = os.path.join(dest_dir, PACKAGE_DIR)
    os.makedirs(pkg, exist_ok=True)
    files = {}
    for key in FILE_KEYS:
        path = str(algo_config.get(key, "") or "")
        if path:
            name = f"{key[len('visual_'):-len('_path')]}{os.path.splitext(path)[1]}"
            shutil.copyfile(path, os.path.join(pkg, name))
            files[key] = {"file": name, "sha256": _sha256(path), "source": os.path.abspath(path)}
    meta = {"backbone": featurizer.name, "dim": featurizer.dim, "chunk": featurizer.chunk, "files": files,
            "camera": camera_signature(env) if featurizer.renders else None}
    with open(os.path.join(pkg, "visual.json"), "w") as f:
        json.dump(meta, f, indent=2)


def read_package(unpacked_dir, keep_dir, algo_config, explicitly_set):
    """On load: if the checkpoint has a visual package, copy its files to keep_dir (they outlive the unpacked archive), check
    their sha256 and point the config's backbone paths at them (unless set on the command line). Returns the metadata."""
    import json
    import os
    import shutil
    pkg = os.path.join(unpacked_dir, PACKAGE_DIR)
    if not os.path.exists(os.path.join(pkg, "visual.json")):
        return None
    with open(os.path.join(pkg, "visual.json")) as f:
        meta = json.load(f)
    os.makedirs(keep_dir, exist_ok=True)
    for key, entry in meta["files"].items():
        kept = os.path.join(keep_dir, entry["file"])
        shutil.copyfile(os.path.join(pkg, entry["file"]), kept)
        if _sha256(kept) != entry["sha256"]:
            raise ValueError(f"visual package: {entry['file']} does not match its sha256")
        if f"algorithm.{key}" not in explicitly_set:
            algo_config[key] = kept
    return meta


def check_package(meta, env, featurizer):
    """The env and featurizer built for a reloaded checkpoint must be the ones it was trained with."""
    if meta is None:
        return
    if (meta["backbone"], meta["dim"]) != (featurizer.name, featurizer.dim):
        raise ValueError(f"visual package: trained with {meta['backbone']} ({meta['dim']}-d), loaded as {featurizer.name} ({featurizer.dim}-d)")
    if meta["camera"] is not None:
        now = camera_signature(env)
        for key, value in meta["camera"].items():
            same = np.allclose(now[key], value, rtol=0, atol=1e-9) if isinstance(value, list) and value and isinstance(value[0], float) \
                else now[key] == value
            if not same:
                raise ValueError(f"visual package: the env's camera differs from training in {key}: {now[key]} vs {value} "
                                 "(set the same --environment.camera_* / window_* arguments as the training run)")
