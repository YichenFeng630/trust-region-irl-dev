"""Convert the official DINOv2 ViT-S/14 checkpoint for trust_region_irl/visual/dinov2.py and check the JAX forward pass
against the official PyTorch model (CPU), per window size.

For each window W x H (multiples of 14): build the official model (facebookresearch/dinov2, dinov2.hub.backbones.dinov2_vits14,
img_size 518, interpolate_offset 0.1), load the checkpoint, interpolate its positional embedding to the (H/14, W/14) patch grid
with the official code, and write <out>/dinov2_vits14_<W>x<H>.npz. Then run both models on the same images (--images: an npz
with uint8 "images", e.g. terminal_frames.py's v1_<W>x<H>.npz; else random textures) and report, for the CLS token and the
patch tokens, the largest absolute difference and the lowest cosine similarity: JAX in float32 at "highest" matmul precision
(the parity check), at the default precision (TF32 on Ampere) and with bfloat16 matmuls. Also the JAX forward speed.

  python scripts/visual/dinov2_convert.py --repo ../reference/dinov2 --weights ../reference/dinov2_weights/dinov2_vits14_pretrain.pth \
      --out results/visual/dinov2 [--windows 196x98,224x112] [--images results/visual/terminal_frames/v1_224x112.npz]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo", type=Path, required=True, help="a clone of facebookresearch/dinov2")
    p.add_argument("--weights", type=Path, required=True, help="dinov2_vits14_pretrain.pth")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", default="196x98,224x112")
    p.add_argument("--images", default="", help="npz with uint8 images (B, H, W, 3) of each window ({W}x{H} in the name is replaced)")
    p.add_argument("--n-check", type=int, default=32)
    p.add_argument("--speed-batch", type=int, default=512)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    sys.path.insert(0, str(args.repo.resolve()))
    from dinov2.hub.backbones import dinov2_vits14
    model = dinov2_vits14(pretrained=False)
    sd = torch.load(args.weights, map_location="cpu", weights_only=True)
    print("load_state_dict:", model.load_state_dict(sd), flush=True)
    model.eval()
    sd_np = {k: v.numpy() for k, v in sd.items()}

    import jax
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from trust_region_irl.visual import dinov2 as dj

    report = {"weights": str(args.weights), "repo_commit": (args.repo / ".git").exists() and
              __import__("subprocess").run(["git", "-C", str(args.repo), "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip(),
              "jax_device": str(jax.devices()[0]), "windows": {}}
    for spec in args.windows.split(","):
        W, H = (int(v) for v in spec.split("x"))
        grid = (H // dj.PATCH, W // dj.PATCH)
        n_tok = 1 + grid[0] * grid[1]
        with torch.no_grad():
            pos = model.interpolate_pos_encoding(torch.zeros(1, n_tok, model.embed_dim), H, W).numpy()   # (x, rows, cols)
        path = args.out / f"dinov2_vits14_{W}x{H}.npz"
        np.savez(path, **dj.convert_state_dict(sd_np, pos, grid))
        params = dj.load_params(path)

        if args.images:
            with np.load(args.images.replace("{W}x{H}", f"{W}x{H}")) as d:
                imgs = d["images"]
            imgs = imgs[np.random.default_rng(0).choice(len(imgs), args.n_check, replace=False)]
        else:
            rng = np.random.default_rng(0)
            base = rng.integers(0, 256, (args.n_check, H // 7 + 1, W // 7 + 1, 3)).astype(np.uint8)
            imgs = np.repeat(np.repeat(base, 7, axis=1), 7, axis=2)[:, :H, :W]
        x = torch.from_numpy(((imgs.astype(np.float32) / 255.0 - dj.IMAGENET_MEAN) / dj.IMAGENET_STD).transpose(0, 3, 1, 2).copy())
        with torch.no_grad():
            ref = model.forward_features(x)
        ref_cls, ref_patch = ref["x_norm_clstoken"].numpy(), ref["x_norm_patchtokens"].numpy().reshape(len(imgs), *grid, -1)

        def compare(cls, patch):
            cos = lambda a, b: float(np.min(np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))))
            return {"cls_max_abs": float(np.abs(cls - ref_cls).max()), "patch_max_abs": float(np.abs(patch - ref_patch).max()),
                    "cls_min_cos": cos(cls, ref_cls), "patch_min_cos": cos(patch.reshape(-1, patch.shape[-1]), ref_patch.reshape(-1, ref_patch.shape[-1])),
                    "ref_cls_abs_mean": float(np.abs(ref_cls).mean())}

        res = {"grid": grid, "n_images": len(imgs), "image_source": args.images or "random 7x7-pixel textures"}
        for name, prec, dtype in (("float32_highest", "highest", jnp.float32), ("float32_default", "default", jnp.float32),
                                  ("bfloat16", "default", jnp.bfloat16)):
            with jax.default_matmul_precision(prec):
                fn = jax.jit(lambda im, dtype=dtype: dj.forward(params, im, dtype=dtype))
                cls, patch = (np.asarray(v) for v in fn(jnp.asarray(imgs)))
            res[name] = compare(cls, patch)
            print(f"{W}x{H} {name}: " + json.dumps(res[name]), flush=True)
        for name, dtype in (("float32", jnp.float32), ("bfloat16", jnp.bfloat16)):
            fn = jax.jit(lambda im, dtype=dtype: dj.pooled(dj.forward(params, im, dtype=dtype)[1]))
            batch = jnp.asarray(np.resize(imgs, (args.speed_batch,) + imgs.shape[1:]))
            fn(batch).block_until_ready()
            t0, reps = time.perf_counter(), 5
            for _ in range(reps):
                out = fn(batch)
            out.block_until_ready()
            res[f"speed_{name}_images_per_s"] = reps * args.speed_batch / (time.perf_counter() - t0)
            print(f"{W}x{H} speed {name}: {res[f'speed_{name}_images_per_s']:.0f} images/s (batch {args.speed_batch})", flush=True)
        report["windows"][f"{W}x{H}"] = res
    (args.out / "dinov2_convert.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
