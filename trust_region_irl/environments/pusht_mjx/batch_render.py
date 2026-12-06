"""MJX-Warp batch rendering of the visual PushT cameras (camera.py) for a fixed number of worlds.

Warp's render context holds per-world buffers, so the number of worlds is fixed when it is created; render_qpos pads a smaller
batch. Textures need warp >= 1.12 (older versions draw the floor plain). Shadows are off.

  renderer = BatchRenderer(env, nworld=1024)                       # env: PushT built with camera=...
  images = renderer.render_qpos(qpos)["zedx_window"]               # (n, H, W, 3) uint8
"""
import copy

import numpy as np
import jax
import jax.numpy as jnp
from mujoco import mjx

from trust_region_irl.environments.pusht_mjx.camera import hide_robot


class BatchRenderer:
    def __init__(self, env, nworld, resolutions=None, depth=False, without_robot=False):
        """resolutions: {camera name: (width, height)}; default the reward window at its resolution only.
        without_robot: draw the scene without the arm (the physics is untouched; only the render context's geom filter)."""
        if env.camera_info is None:
            raise ValueError("BatchRenderer needs a PushT built with camera=...")
        m = env.mj_model
        resolutions = resolutions or {"zedx_window": tuple(env.camera_info["window_res"])}
        names = [m.camera(i).name for i in range(m.ncam)]
        self.cameras = [n for n in names if n in resolutions]   # the render context orders its cameras by camera id
        if len(self.cameras) != len(resolutions):
            raise ValueError(f"unknown cameras: {set(resolutions) - set(names)}")
        render_model = hide_robot(copy.deepcopy(m)) if without_robot else m
        self.env, self.nworld, self.depth = env, int(nworld), depth
        self.context = mjx.create_render_context(render_model, nworld=self.nworld,
                                                 cam_res=[tuple(resolutions[n]) for n in self.cameras],
                                                 cam_active=[n in resolutions for n in names],
                                                 # lists: mujoco_warp expands a bare True but not a bare False
                                                 render_rgb=[True] * len(self.cameras),
                                                 render_depth=[bool(depth)] * len(self.cameras),
                                                 use_textures=True, use_shadows=False)
        self.ctx = self.context.pytree()   # keep self.context alive: it owns the Warp buffers
        mx = env.mjx_model

        def place(q):
            d = env.mjx_data.replace(qpos=q, qvel=jnp.zeros(m.nv, jnp.float32), mocap_pos=env.mocap_pos,
                                     mocap_quat=env.mocap_quat)
            return mjx.forward(mx, d)

        self._place = jax.jit(jax.vmap(place))
        self._refit = jax.jit(jax.vmap(mjx.refit_bvh, in_axes=(None, 0, None)))
        self._render = jax.jit(jax.vmap(mjx.render, in_axes=(None, 0, None)))
        # not jitted: get_rgb/get_depth look the camera's buffer offset up in the Python-side context (as MuJoCo's own example)
        self._rgb = [jax.vmap(lambda ctx, x, i=i: mjx.get_rgb(ctx, i, x), in_axes=(None, 0)) for i in range(len(self.cameras))]
        self._depth = [jax.vmap(lambda ctx, x, i=i: mjx.get_depth(ctx, i, x, 10.0), in_axes=(None, 0))
                       for i in range(len(self.cameras))]

    def render_data(self, data):
        """Images of a batch of nworld MJX data (after forward/kinematics): {camera: (nworld, H, W, 3) uint8}, and
        {camera + "_depth": (nworld, H, W) float32 metres along the ray} if depth (0 where the ray hits nothing)."""
        data = self._refit(self.env.mjx_model, data, self.ctx)
        rgb, depth = self._render(self.env.mjx_model, data, self.ctx)
        out = {}
        for i, name in enumerate(self.cameras):
            img = np.asarray(self._rgb[i](self.ctx, rgb))
            out[name] = (np.clip(img, 0.0, 1.0) * 255).round().astype(np.uint8)
            if self.depth:
                out[name + "_depth"] = np.asarray(self._depth[i](self.ctx, depth)).reshape(img.shape[:3]) * 10.0
        return out

    def render_qpos(self, qpos):
        """Images of any number of qpos (static scenes: velocities zero, goal mocap set), nworld at a time, written into
        arrays allocated once (no copies of the whole set)."""
        qpos = np.asarray(qpos, np.float32)
        result = None
        for start in range(0, len(qpos), self.nworld):
            q = qpos[start:start + self.nworld]
            n = len(q)
            if n < self.nworld:
                q = np.concatenate([q, np.repeat(q[-1:], self.nworld - n, axis=0)])
            out = self.render_data(self._place(jnp.asarray(q)))
            if result is None:
                result = {k: np.empty((len(qpos),) + v.shape[1:], v.dtype) for k, v in out.items()}
            for k, v in out.items():
                result[k][start:start + n] = v[:n]
        return result
