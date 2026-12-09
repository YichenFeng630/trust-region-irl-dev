"""A fixed ZED X-style camera for visual PushT. It only adds rendering; the physics model is unchanged.

One camera stands on a tripod at the table edge opposite the FR3 base and looks obliquely down at the goal. Two MuJoCo
cameras share its pose:
  zedx_full    the whole left image of a ZED X (rectified pinhole, nominal intrinsics), for viewing and videos
  zedx_window  the window around the goal that a visual reward reads, window_res = (width, height) pixels. A crop of a pinhole
               image is itself a pinhole camera with the same focal length and a shifted principal point. Rendering this
               camera at window_res therefore gives the full image cropped to the window and resized, without rendering the
               rest. The window is the smallest rectangle of aspect width:height that contains the workspace box (goal +-
               window_half_extent horizontally, table top to the T's top face) in the full image, kept inside the full image
               when it fits (info["inside_full_image"]; a real camera sees nothing outside it). Seen from 40 deg the box is
               about twice as wide as high, so a square window spends about half its pixels on the background. The window
               is independent of the lens up to the pixel count, because the camera pose fixes the perspective.
Intrinsics are given in the OpenCV convention (pixel centres at integers, as in ZED SDK calibration files). set_intrinsics
converts them to MuJoCo's (cam_sensorsize, cam_intrinsic), which both the OpenGL renderer and MJX-Warp read.

goal_marker: the scene's goal is a 3-D T box with alpha 0.1. The OpenGL renderer blends it; MJX-Warp ignores alpha and would draw
an opaque green T over the block whenever it is near the goal. In the camera model it is therefore either
  flat    a 1 mm thick opaque T on the table top, like a printed target (the block covers it when it is on it)
  hidden  moved to geom group 3, which neither renderer draws by default.
Both are visual geoms (contype = conaffinity = 0), so the physics is identical either way.
"""
import warnings

import numpy as np
import mujoco

# ZED X with the 2.2 mm lens, left camera at HD1200: a nominal rectified pinhole from the datasheet's 80 deg vertical field of
# view (square pixels, principal point at the centre). Replace it with the unit's calibration file once a real camera is used.
ZEDX_RES = (1920, 1200)
ZEDX_VFOV_DEG = 80.0
_F = (ZEDX_RES[1] / 2) / np.tan(np.radians(ZEDX_VFOV_DEG / 2))
ZEDX_INTRINSICS = (_F, _F, (ZEDX_RES[0] - 1) / 2, (ZEDX_RES[1] - 1) / 2)   # fx, fy, cx, cy in pixels (OpenCV)

T_HEIGHT = 0.05            # the T block's height (scene: box half sizes z = 0.025)
MARKER_THICKNESS = 0.001   # goal_marker "flat"
MARKER_RGBA = (0.20, 0.62, 0.30, 1.0)
GOAL_GEOMS = ("goal_bottom", "goal_top")
CAMERA_NAMES = ("zedx_full", "zedx_window")

DEFAULTS = dict(distance=0.55, height=0.487, azimuth_deg=0.0, intrinsics=ZEDX_INTRINSICS, full_res=ZEDX_RES,
                window_half_extent=0.35, window_res=(192, 96), goal_marker="flat")


def _floats(value, n, name):
    """A tuple of n floats from a tuple/list or a comma-separated string (the CLI form)."""
    vals = tuple(float(v) for v in (value.split(",") if isinstance(value, str) else value))
    if len(vals) != n:
        raise ValueError(f"{name}: expected {n} numbers, got {value!r}")
    return vals


def camera_kwargs(env_config):
    """The camera settings from an environment config, or None if the camera is off (env_config.camera False, the default)."""
    if not getattr(env_config, "camera", False):
        return None
    intrinsics = getattr(env_config, "camera_intrinsics", "")
    return dict(distance=float(env_config.camera_distance), height=float(env_config.camera_height),
                azimuth_deg=float(env_config.camera_azimuth_deg),
                intrinsics=_floats(intrinsics, 4, "camera_intrinsics") if intrinsics else ZEDX_INTRINSICS,
                full_res=tuple(int(v) for v in _floats(env_config.camera_full_res, 2, "camera_full_res")),
                window_half_extent=float(env_config.window_half_extent), window_res=window_size(env_config.window_res),
                goal_marker=str(env_config.camera_goal_marker))


def look_at(pos, target):
    """World rotation of a MuJoCo camera at pos looking at target, image x horizontal. Columns: the camera's x (right),
    y (up) and z (backward) axes; MuJoCo cameras look along -z."""
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.stack([right, up, -forward], axis=1)


def project(points, cam_pos, cam_rot, intrinsics):
    """Pixel coordinates (u, v) of world points in a pinhole camera; edge convention: the image spans [0, W] x [0, H] and pixel
    (i, j) covers [i, i + 1] x [j, j + 1]. Also returns the depth along the optical axis (positive in front)."""
    fx, fy, cx, cy = intrinsics
    p = (np.asarray(points, float) - cam_pos) @ cam_rot        # camera frame: x right, y up, z backward
    depth = -p[..., 2]
    u = fx * p[..., 0] / depth + cx + 0.5
    v = -fy * p[..., 1] / depth + cy + 0.5
    return np.stack([u, v], axis=-1), depth


def workspace_box(goal_pos, half_extent, table_top):
    """The 8 corners of the region the window must show: goal +- half_extent horizontally, table top to the T's top face."""
    g = np.asarray(goal_pos, float)
    return np.array([[g[0] + sx * half_extent, g[1] + sy * half_extent, z]
                     for sx in (-1, 1) for sy in (-1, 1) for z in (table_top, table_top + T_HEIGHT)])


def _place(lo, hi, side, size):
    """Start of a window of length `side` that contains [lo, hi]: centred on it, but shifted to stay inside [0, size] when
    that is possible without cutting [lo, hi]."""
    a, b = hi - side, lo                       # the starts that keep [lo, hi] inside the window
    if side <= size and max(a, 0.0) <= min(b, size - side):
        a, b = max(a, 0.0), min(b, size - side)
    return min(max((lo + hi - side) / 2, a), b)


def window_size(value):
    """(width, height) from an int (square), a "W,H" / "N" string or a pair."""
    if isinstance(value, str):
        vals = [int(v) for v in value.split(",")]
    elif np.ndim(value) == 0:
        vals = [int(value)]
    else:
        vals = [int(v) for v in value]
    if len(vals) == 1:
        vals = vals * 2
    if len(vals) != 2 or min(vals) <= 0:
        raise ValueError(f"window_res: expected N or W,H, got {value!r}")
    return tuple(vals)


def window_from_full(full_intrinsics, full_res, cam_pos, cam_rot, box, window_res):
    """The window as a crop of the full image: the smallest rectangle of the window's aspect that contains the projected box,
    inside the full image when possible (edge-convention pixels: left, top, width, height), and the window camera's OpenCV
    intrinsics at window_res = (width, height)."""
    uv, depth = project(box, cam_pos, cam_rot, full_intrinsics)
    if np.any(depth <= 0):
        raise ValueError("camera: part of the workspace is behind the camera")
    (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
    w, h = window_size(window_res)
    width = max(u1 - u0, (v1 - v0) * w / h)
    height = width * h / w
    left, top = _place(u0, u1, width, full_res[0]), _place(v0, v1, height, full_res[1])
    s = w / width
    fx, fy, cx, cy = full_intrinsics
    win = (fx * s, fy * s, (cx + 0.5 - left) * s - 0.5, (cy + 0.5 - top) * s - 0.5)
    inside = left >= 0 and top >= 0 and left + width <= full_res[0] and top + height <= full_res[1]
    return dict(crop=(float(left), float(top), float(width), float(height)), intrinsics=tuple(float(x) for x in win),
                inside_full_image=bool(inside))


def set_intrinsics(model, cam_id, intrinsics, res):
    """Write OpenCV intrinsics (pixels) into a compiled model's camera, in pixel length units: sensor size = resolution.
    MuJoCo's frustum (mjv and MJX-Warp compute_ray): x from -(W/2 - cx_m)/fx to (W/2 + cx_m)/fx, y from (H/2 - cy_m)/fy (top)
    to -(H/2 + cy_m)/fy (bottom), so the edge-convention principal point is (W/2 - cx_m, H/2 - cy_m)."""
    fx, fy, cx, cy = intrinsics
    w, h = res
    model.cam_sensorsize[cam_id] = (w, h)
    model.cam_intrinsic[cam_id] = (fx, fy, w / 2 - (cx + 0.5), h / 2 - (cy + 0.5))
    model.cam_resolution[cam_id] = (w, h)


def _scene_frames(xml_path):
    """Goal position, robot base position and table top height of the scene, from the unmodified model."""
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ground = m.geom("ground").id
    return (d.xpos[m.body("goal").id].copy(), d.xpos[m.body("base").id].copy(),
            float(d.geom_xpos[ground][2] + m.geom_size[ground][2]))


def build_camera_model(xml_path, distance, height, azimuth_deg, intrinsics, full_res, window_half_extent, window_res, goal_marker):
    """The scene with the two cameras added and the goal marker set for rendering. Returns (MjModel, info).

    The camera stands on the side of the goal away from the FR3 base, `distance` m from the goal horizontally and `height` m
    above the table top, rotated by azimuth_deg about the vertical through the goal (0: straight across from the base,
    positive: counter-clockwise seen from above). It looks at the goal."""
    if goal_marker not in ("flat", "hidden"):
        raise ValueError(f"camera_goal_marker must be flat or hidden, got {goal_marker!r}")
    goal, base, table_top = _scene_frames(xml_path)
    away = (goal - base)[:2] / np.linalg.norm((goal - base)[:2])
    a = np.radians(azimuth_deg)
    direction = np.array([away[0] * np.cos(a) - away[1] * np.sin(a), away[0] * np.sin(a) + away[1] * np.cos(a)])
    cam_pos = np.array([goal[0] + distance * direction[0], goal[1] + distance * direction[1], table_top + height])
    cam_rot = look_at(cam_pos, goal)
    window = window_from_full(intrinsics, full_res, cam_pos, cam_rot, workspace_box(goal, window_half_extent, table_top), window_res)
    if not window["inside_full_image"]:
        warnings.warn(f"camera: the window {window['crop']} leaves the {tuple(full_res)} image; a real camera at this pose "
                      "does not see all of it (move the camera back or up, or shrink window_half_extent)")

    spec = mujoco.MjSpec.from_file(xml_path)
    for geom in spec.geoms:
        if geom.name in GOAL_GEOMS:
            if goal_marker == "flat":   # the goal body is at the T's centre height with identity orientation
                geom.size = [geom.size[0], geom.size[1], MARKER_THICKNESS / 2]
                geom.pos = [geom.pos[0], geom.pos[1], table_top + MARKER_THICKNESS / 2 - goal[2]]
                geom.rgba = list(MARKER_RGBA)
            else:
                geom.group = 3
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, cam_rot.flatten())
    for name in CAMERA_NAMES:
        spec.worldbody.add_camera(name=name, pos=cam_pos.tolist(), quat=quat.tolist())
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, int(full_res[0]))
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, int(full_res[1]))
    model = spec.compile()

    ids = {name: model.camera(name).id for name in CAMERA_NAMES}
    set_intrinsics(model, ids["zedx_full"], intrinsics, full_res)
    set_intrinsics(model, ids["zedx_window"], window["intrinsics"], window_size(window_res))
    depression = np.degrees(np.arctan2(cam_pos[2] - goal[2], distance))
    info = dict(cam_pos=cam_pos, cam_rot=cam_rot, goal_pos=goal, table_top=table_top, depression_deg=float(depression),
                full_intrinsics=tuple(float(x) for x in intrinsics), full_res=tuple(int(x) for x in full_res),
                window_res=window_size(window_res), window_half_extent=float(window_half_extent), goal_marker=goal_marker,
                camera_ids=ids, **window)
    return model, info


def qpos_from_observation(obs, goal_pos, goal_quat, arm_qadr, nq):
    """PushT (FR3 or ViperX): the qpos that renders an observation exactly. obs[0:3], obs[3:7] are the block's position and
    quaternion relative to the goal and obs[10:10 + n] the n arm joints (FR3 7, ViperX 5); the block's free joint is qpos[0:7]
    and sits at its body origin, so its qpos is the body pose. Other joints (none on the FR3) are left at 0. Works on single or
    batched (..., obs_dim) observations. Diverged states (obs clipped at OBS_CLIP) are not exact."""
    obs = np.asarray(obs, float)
    arm_qadr = np.asarray(arm_qadr)
    qpos = np.zeros(obs.shape[:-1] + (nq,))
    qpos[..., 0:3] = np.asarray(goal_pos) + obs[..., 0:3]
    w0, x0, y0, z0 = np.asarray(goal_quat, float)
    w1, x1, y1, z1 = np.moveaxis(obs[..., 3:7], -1, 0)
    qpos[..., 3:7] = np.stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                               w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1], axis=-1)
    qpos[..., arm_qadr] = obs[..., 10:10 + len(arm_qadr)]
    return qpos


HIDDEN_GROUP = 5   # neither the OpenGL renderer (default geom groups 0-2) nor MJX-Warp (enabled_geom_groups [0, 1, 2]) draws it


def robot_geom_ids(model):
    """Geoms of the FR3 (every body under "base", the pusher included)."""
    base = model.body("base").id
    return np.nonzero(model.body_rootid[model.geom_bodyid] == base)[0]


def hide_robot(model):
    """Move the robot's geoms to a group no renderer draws, in place: renders the scene as if the arm were not there (for the
    visible fraction of the T, and as a no-occlusion reference). Only the renderers' geom filter reads geom_group."""
    model.geom_group[robot_geom_ids(model)] = HIDDEN_GROUP
    return model
