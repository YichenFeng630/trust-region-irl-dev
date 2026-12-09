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


def qpos_from_observation_jax(obs, goal_pos, goal_quat, arm_qadr, nq):
    """camera.qpos_from_observation in JAX (traceable): obs (..., obs_dim) -> qpos (..., nq)."""
    w0, x0, y0, z0 = (goal_quat[i] for i in range(4))
    w1, x1, y1, z1 = (obs[..., 3 + i] for i in range(4))
    quat = jnp.stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                      w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1], axis=-1)
    qpos = jnp.zeros(obs.shape[:-1] + (nq,), obs.dtype)
    qpos = qpos.at[..., 0:3].set(goal_pos + obs[..., 0:3]).at[..., 3:7].set(quat)
    return qpos.at[..., arm_qadr].set(obs[..., 10:10 + len(arm_qadr)])


class JitRenderer(BatchRenderer):
    """Rendering of the reward window from observations inside jitted code (the training function's jit / scan / vmap):
    obs -> qpos (exact, qpos_from_observation_jax) -> kinematics -> BVH refit -> MJX-Warp render -> uint8.

    The render context holds nworld worlds, so images() takes exactly nworld observations (or nworld in total over nested vmap
    axes, which the Warp FFI flattens, e.g. an outer vmap over one seed); map() runs a function of the images over any multiple
    of nworld observations, one chunk after the other (lax.map), so only nworld images exist at a time.

      r = JitRenderer(env, nworld=1024)
      feats = r.map(states, lambda images: backbone(images))       # inside jit; states (k * 1024, obs_dim)
    """

    def __init__(self, env, nworld=1024, without_robot=False):
        super().__init__(env, nworld, without_robot=without_robot)
        if self.cameras != ["zedx_window"]:
            raise ValueError("JitRenderer renders the reward window only")
        self.window = tuple(env.camera_info["window_res"])   # (width, height)
        self._goal_pos = jnp.asarray(env.goal_pos, jnp.float32)
        self._goal_quat = jnp.asarray(env.goal_quat, jnp.float32)
        self._arm_qadr = np.asarray(env._arm_qadr_np)
        m, mx, nv = env.mj_model, env.mjx_model, env.mj_model.nv
        # Kinematics is all the renderer needs per frame (geom poses), except the camera and light poses, which only the full
        # forward computes (camlight; MJX has no Warp camlight). Both cameras and every light hang on the world body, so
        # their poses are constant: take them once from a full forward and keep them in the template.
        if np.any(m.cam_bodyid != 0) or np.any(m.light_bodyid != 0) or np.any(m.light_mode != 0) or np.any(m.cam_mode != 0):
            raise ValueError("JitRenderer assumes fixed cameras and lights on the world body")
        d0 = self._place(jnp.repeat(jnp.asarray(m.qpos0, jnp.float32)[None], self.nworld, axis=0))
        template = env.mjx_data.replace(cam_xpos=d0.cam_xpos[0], cam_xmat=d0.cam_xmat[0], mocap_pos=env.mocap_pos,
                                        mocap_quat=env.mocap_quat)
        template = template.tree_replace({"_impl.light_xpos": d0._impl.light_xpos[0], "_impl.light_xdir": d0._impl.light_xdir[0]})

        def place(q):
            return mjx.kinematics(mx, template.replace(qpos=q, qvel=jnp.zeros(nv, jnp.float32)))

        self._place_kin = jax.vmap(place)
        # the window's pixels in the packed render output (static offsets: no lookups at trace time)
        self._rgb_adr = int(np.asarray(self.context.rgb_adr.numpy())[0])
        res = np.asarray(self.context.cam_res.numpy())[0]
        if tuple(int(v) for v in res) != self.window:
            raise ValueError(f"render context resolution {res} != window {self.window}")

    def images(self, obs):
        """(nworld, obs_dim) observations -> (nworld, H, W, 3) uint8. Traceable."""
        q = qpos_from_observation_jax(obs.astype(jnp.float32), self._goal_pos, self._goal_quat, self._arm_qadr, self.env.mj_model.nq)
        mx = self.env.mjx_model
        data = jax.vmap(mjx.refit_bvh, in_axes=(None, 0, None))(mx, self._place_kin(q), self.ctx)
        rgb, _ = jax.vmap(mjx.render, in_axes=(None, 0, None))(mx, data, self.ctx)
        w, h = self.window
        packed = rgb[:, self._rgb_adr:self._rgb_adr + w * h]   # uint32 ABGR, as mjx.get_rgb unpacks it
        img = jnp.stack([(packed >> 16) & 0xFF, (packed >> 8) & 0xFF, packed & 0xFF], axis=-1)
        return img.astype(jnp.uint8).reshape(-1, h, w, 3)

    def map(self, obs, fn):
        """fn(images) for every chunk of nworld observations of obs (n * nworld, obs_dim), results concatenated. Traceable."""
        n = obs.shape[0]
        if n % self.nworld:
            raise ValueError(f"{n} observations are not a multiple of nworld = {self.nworld}")
        out = jax.lax.map(lambda o: fn(self.images(o)), obs.reshape((n // self.nworld, self.nworld) + obs.shape[1:]))
        return jax.tree_util.tree_map(lambda x: x.reshape((n,) + x.shape[2:]), out)
