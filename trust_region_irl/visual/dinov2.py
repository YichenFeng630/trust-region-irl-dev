"""DINOv2 ViT-S/14 (Oquab et al., 2023) as a frozen image backbone in JAX: the forward pass of the official model's
forward_features (facebookresearch/dinov2, dinov2/models/vision_transformer.py), inference only.

The weights come from the official checkpoint (dinov2_vits14_pretrain.pth), converted once by scripts/visual/dinov2_convert.py
into an npz per window size. The npz holds the positional embedding already interpolated to that window's patch grid by the
official code (bicubic, interpolate_offset 0.1), so this file needs no interpolation and no PyTorch. dinov2_convert.py also
checks this forward pass against the official PyTorch model.

Input: uint8 images (B, H, W, 3), H and W multiples of 14, normalised with the ImageNet mean and std as the official transforms.
Output: the normalised CLS token (B, 384) and patch tokens (B, H/14, W/14, 384) (x_norm_clstoken, x_norm_patchtokens).

  params = load_params("results/visual/dinov2/dinov2_vits14_224x112.npz")
  cls, patches = forward(params, images)          # jit it, or call inside a jitted function
"""
import numpy as np
import jax
import jax.numpy as jnp

PATCH = 14
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
LN_EPS = 1e-6
BLOCK_KEYS = ("norm1_w", "norm1_b", "qkv_w", "qkv_b", "proj_w", "proj_b", "ls1", "norm2_w", "norm2_b", "fc1_w", "fc1_b",
              "fc2_w", "fc2_b", "ls2")


def convert_state_dict(sd, pos_embed, grid):
    """Official state dict (numpy arrays) and the interpolated positional embedding (1, 1 + h*w, C) -> the npz layout: linear
    weights transposed to (in, out), the patch conv as a (3*14*14, C) matrix, the blocks stacked along a leading axis."""
    depth = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    out = {"patch_w": sd["patch_embed.proj.weight"].reshape(sd["patch_embed.proj.weight"].shape[0], -1).T,
           "patch_b": sd["patch_embed.proj.bias"], "cls_token": sd["cls_token"].reshape(-1),
           "pos_embed": np.asarray(pos_embed).reshape(pos_embed.shape[-2], pos_embed.shape[-1]),
           "norm_w": sd["norm.weight"], "norm_b": sd["norm.bias"], "grid": np.array(grid, np.int32)}
    names = {"norm1_w": "norm1.weight", "norm1_b": "norm1.bias", "qkv_w": "attn.qkv.weight", "qkv_b": "attn.qkv.bias",
             "proj_w": "attn.proj.weight", "proj_b": "attn.proj.bias", "ls1": "ls1.gamma", "norm2_w": "norm2.weight",
             "norm2_b": "norm2.bias", "fc1_w": "mlp.fc1.weight", "fc1_b": "mlp.fc1.bias", "fc2_w": "mlp.fc2.weight",
             "fc2_b": "mlp.fc2.bias", "ls2": "ls2.gamma"}
    for key, name in names.items():
        stack = np.stack([sd[f"blocks.{i}.{name}"] for i in range(depth)])
        out[key] = np.swapaxes(stack, 1, 2) if key.endswith("_w") and stack.ndim == 3 else stack
    return {k: np.asarray(v, np.float32) if k != "grid" else v for k, v in out.items()}


def load_params(path):
    """The converted npz as a dict of device arrays; params["grid"] (h, w) stays a Python tuple."""
    with np.load(path) as d:
        params = {k: jnp.asarray(d[k]) for k in d.files if k != "grid"}
        params["grid"] = tuple(int(v) for v in d["grid"])
    return params


def _layer_norm(x, w, b):
    mu = jnp.mean(x, -1, keepdims=True)
    var = jnp.mean(jnp.square(x - mu), -1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + LN_EPS) * w + b


def forward(params, images, dtype=jnp.float32, heads=6):
    """(cls (B, C), patches (B, h, w, C)) in float32; dtype sets the matmul inputs (float32 or bfloat16), layer norms and
    softmax stay in float32."""
    h, w = params["grid"]
    B, H, W, _ = images.shape
    if (H, W) != (h * PATCH, w * PATCH):
        raise ValueError(f"images {H}x{W} do not match the converted grid {h}x{w} (x{PATCH})")
    x = (images.astype(jnp.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    # the stride-14 patch convolution as a matmul: per patch the (channel, row, column) values, as the torch weight's layout
    x = x.reshape(B, h, PATCH, w, PATCH, 3).transpose(0, 1, 3, 5, 2, 4).reshape(B, h * w, 3 * PATCH * PATCH)
    mm = lambda a, m: jnp.dot(a.astype(dtype), m.astype(dtype), preferred_element_type=jnp.float32)
    x = mm(x, params["patch_w"]) + params["patch_b"]
    C = x.shape[-1]
    x = jnp.concatenate([jnp.broadcast_to(params["cls_token"], (B, 1, C)), x], axis=1) + params["pos_embed"]
    N, hd = x.shape[1], C // heads

    def block(x, p):
        y = _layer_norm(x, p["norm1_w"], p["norm1_b"])
        qkv = (mm(y, p["qkv_w"]) + p["qkv_b"]).reshape(B, N, 3, heads, hd)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]                     # (B, N, heads, hd)
        att = jnp.einsum("bqhd,bkhd->bhqk", q.astype(dtype), k.astype(dtype), preferred_element_type=jnp.float32) * hd ** -0.5
        att = jax.nn.softmax(att, axis=-1)
        o = jnp.einsum("bhqk,bkhd->bqhd", att.astype(dtype), v.astype(dtype), preferred_element_type=jnp.float32)
        x = x + p["ls1"] * (mm(o.reshape(B, N, C), p["proj_w"]) + p["proj_b"])
        y = _layer_norm(x, p["norm2_w"], p["norm2_b"])
        y = jax.nn.gelu(mm(y, p["fc1_w"]) + p["fc1_b"], approximate=False)
        x = x + p["ls2"] * (mm(y, p["fc2_w"]) + p["fc2_b"])
        return x, None

    x, _ = jax.lax.scan(block, x, {k: params[k] for k in BLOCK_KEYS})
    x = _layer_norm(x, params["norm_w"], params["norm_b"])
    return x[:, 0], x[:, 1:].reshape(B, h, w, C)


def pooled(patches, rows=2, cols=4):
    """Average of the patch tokens over a rows x cols grid of regions (edges split as evenly as possible, as torch's
    adaptive_avg_pool2d), flattened: (B, rows * cols * C)."""
    B, h, w, C = patches.shape
    r_edges = [(i * h // rows, -(-(i + 1) * h // rows)) for i in range(rows)]
    c_edges = [(j * w // cols, -(-(j + 1) * w // cols)) for j in range(cols)]
    cells = [patches[:, r0:r1, c0:c1].mean(axis=(1, 2)) for r0, r1 in r_edges for c0, c1 in c_edges]
    return jnp.stack(cells, axis=1).reshape(B, rows * cols * C)
