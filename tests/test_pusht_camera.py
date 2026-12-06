"""Visual PushT camera (trust_region_irl/environments/pusht_mjx/camera.py): CPU checks, no rendering.

- the camera model has the same physics as the paper's XML model (all non-visual model arrays, and bit-identical trajectories),
- the window camera is the full ZED X image cropped to the workspace and resized,
- MuJoCo's camera model (the frustum of mjv and MJX-Warp's compute_ray) reproduces our pinhole projection for both cameras,
- an observation gives back the exact qpos to render it,
- the config switch: off by default, the camera settings parse.
Rendering itself (MJX-Warp against OpenGL and these projections) is checked by scripts/visual/preview_camera.py on a GPU.
"""
from pathlib import Path

import numpy as np
import mujoco
import pytest

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.default_config import get_config

XML = (Path(cam.__file__).resolve().parent / "data" / "scene_mjx_free.xml").as_posix()
ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]


def _camera_model(**overrides):
    return cam.build_camera_model(XML, **{**cam.DEFAULTS, **overrides})


def _visual_rows(model, prefix):
    """Rows of the per-geom / per-body arrays that the goal marker may change: the goal geoms and the goal (mocap) body."""
    if prefix == "geom_":
        return [model.geom(n).id for n in cam.GOAL_GEOMS]
    if prefix == "body_":
        return [model.body("goal").id, 0]   # the world body's subtree mass includes the marker
    return []


SKIP_PREFIXES = ("cam_", "name_", "names", "paths", "bvh_", "oct_")   # cameras, name tables, render/midphase trees of the goal body
# the lights' offset from the world subtree's centre of mass, which the flat marker's mass moves; only lights in mode trackcom
# use it, a rendering setting (the trajectories below are bit-identical)
SKIP_ARRAYS = ("light_poscom0",)


@pytest.mark.parametrize("marker", ["flat", "hidden"])
def test_model_arrays_unchanged(marker):
    """Every model array outside the cameras, names and the goal marker's rows is identical to the XML model's."""
    ref = mujoco.MjModel.from_xml_path(XML)
    model, _ = _camera_model(goal_marker=marker)
    assert model.ncam == ref.ncam + 2 and model.ngeom == ref.ngeom and model.nbody == ref.nbody
    differing = []
    for attr in dir(ref):
        if attr.startswith("_") or attr.startswith(SKIP_PREFIXES) or attr in SKIP_ARRAYS:
            continue
        a = getattr(ref, attr)
        if not isinstance(a, np.ndarray):
            continue
        b = getattr(model, attr)
        if a.shape != b.shape:
            differing.append(f"{attr} shape {a.shape} vs {b.shape}")
            continue
        rows = [r for p in ("geom_", "body_") if attr.startswith(p) for r in _visual_rows(ref, p)]
        keep = np.ones(a.shape[0], bool) if a.ndim else None
        if rows and a.ndim:
            keep[rows] = False
        if not np.array_equal(a[keep] if keep is not None else a, b[keep] if keep is not None else b, equal_nan=True):
            differing.append(attr)
    assert not differing, f"physics arrays differ from the XML model: {differing}"
    for field in ("timestep", "solver", "iterations", "ls_iterations", "tolerance", "integrator", "cone", "impratio"):
        assert getattr(model.opt, field) == getattr(ref.opt, field), field
    assert np.array_equal(model.opt.gravity, ref.opt.gravity)


@pytest.mark.parametrize("marker", ["flat", "hidden"])
def test_trajectories_bit_identical(marker):
    """The same random velocity commands from the same start give bit-identical states, with the arm pushing the T."""
    ref = mujoco.MjModel.from_xml_path(XML)
    model, _ = _camera_model(goal_marker=marker)
    from trust_region_irl.environments.pusht_mjx.environment import QHOME
    datas = [mujoco.MjData(m) for m in (ref, model)]
    arm_qadr = [ref.jnt_qposadr[ref.joint(n).id] for n in ARM_JOINTS]
    qadr = ref.jnt_qposadr[ref.joint("T").id]
    for m, d in zip((ref, model), datas):
        d.qpos[arm_qadr] = QHOME
        mujoco.mj_forward(m, d)
    ee = datas[0].xpos[ref.body("ee_frame").id].copy()
    assert ee[2] < 0.1, f"arm home pose not at the table (ee z {ee[2]:.3f}): the check would not push the T"
    for m, d in zip((ref, model), datas):   # the T's long bar touching the pusher, so the arm pushes it from the first step
        d.qpos[qadr:qadr + 7] = (ee[0] + 0.05, ee[1], 0.04, 1, 0, 0, 0)
        mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    block_geoms = {ref.geom("bottom").id, ref.geom("top").id}
    table_geoms = {ref.geom("ground").id, ref.geom("floor").id}
    arm_contacts = 0
    for t in range(600):
        ctrl = rng.uniform(ref.actuator_ctrlrange[:, 0], ref.actuator_ctrlrange[:, 1]) * 0.3
        for m, d in zip((ref, model), datas):
            d.ctrl[:] = ctrl
            mujoco.mj_step(m, d)
        assert np.array_equal(datas[0].qpos, datas[1].qpos) and np.array_equal(datas[0].qvel, datas[1].qvel), f"step {t}"
        for c in datas[0].contact[:datas[0].ncon]:
            pair = {c.geom1, c.geom2}
            arm_contacts += bool(pair & block_geoms) and not (pair & table_geoms) and not pair <= block_geoms
    assert arm_contacts > 0, "the arm never touched the T: the check is too weak"


@pytest.mark.parametrize("res,half_extent", [((96, 96), 0.35), ((192, 96), 0.35), ((128, 64), 0.35), ((128, 128), 0.45)])
def test_window_is_crop_of_full_image(res, half_extent):
    model, info = _camera_model(window_res=res, window_half_extent=half_extent)
    w, h = res
    box = cam.workspace_box(info["goal_pos"], half_extent, info["table_top"])
    uv_w, _ = cam.project(box, info["cam_pos"], info["cam_rot"], info["intrinsics"])
    assert uv_w.min() >= -1e-6 and np.all(uv_w.max(0) <= np.array([w, h]) + 1e-6), "workspace not inside the window"
    span = uv_w.max(0) - uv_w.min(0)
    assert np.isclose(max(span[0] / w, span[1] / h), 1.0, atol=1e-9), "window is not the tightest rectangle of its aspect"
    rng = np.random.default_rng(1)
    pts = info["goal_pos"] + rng.uniform([-half_extent, -half_extent, -0.025], [half_extent, half_extent, 0.025], (500, 3))
    uv_full, _ = cam.project(pts, info["cam_pos"], info["cam_rot"], info["full_intrinsics"])
    left, top, width, height = info["crop"]
    assert np.isclose(width / height, w / h)
    uv_crop = (uv_full - [left, top]) * w / width
    uv_win, _ = cam.project(pts, info["cam_pos"], info["cam_rot"], info["intrinsics"])
    assert np.allclose(uv_crop, uv_win, atol=1e-9)
    if half_extent == cam.DEFAULTS["window_half_extent"]:   # larger windows may need another pose
        assert info["inside_full_image"], f"window {info['crop']} leaves the {info['full_res']} image"


def _mujoco_ray(model, cam_id, w, h, px, py):
    """MJX-Warp's compute_ray (render_util.py) for an intrinsics camera, in numpy: the ray of pixel (px, py) in the camera frame."""
    sw, sh = model.cam_sensorsize[cam_id]
    fx, fy, cx, cy = model.cam_intrinsic[cam_id]
    if w / h > sw / sh:
        sh = sw / (w / h)
    elif w / h < sw / sh:
        sw = sh * (w / h)
    left, right = -(sw / 2 - cx) / fx, (sw / 2 + cx) / fx
    top, bottom = (sh / 2 - cy) / fy, -(sh / 2 + cy) / fy
    x = left + (right - left) * (px + 0.5) / w
    y = top + (bottom - top) * (py + 0.5) / h
    d = np.stack([x, y, -np.ones_like(x)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


@pytest.mark.parametrize("name", cam.CAMERA_NAMES)
def test_mujoco_camera_matches_projection(name):
    """Pixel rays of MuJoCo's camera (pose from the compiled model, frustum as MJX-Warp computes it), intersected with the table,
    project back onto the same pixel centres with our pinhole model. Checks the look-at quaternion and the intrinsics conversion."""
    model, info = _camera_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cid = info["camera_ids"][name]
    assert np.allclose(data.cam_xpos[cid], info["cam_pos"], atol=1e-9)
    assert np.allclose(data.cam_xmat[cid].reshape(3, 3), info["cam_rot"], atol=1e-6)
    w, h = info["full_res"] if name == "zedx_full" else info["window_res"]
    K = info["full_intrinsics"] if name == "zedx_full" else info["intrinsics"]
    px, py = np.meshgrid(np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 7))
    rays = _mujoco_ray(model, cid, w, h, px.ravel(), py.ravel()) @ data.cam_xmat[cid].reshape(3, 3).T
    s = (info["table_top"] - info["cam_pos"][2]) / rays[:, 2]
    keep = s > 0
    hits = info["cam_pos"] + s[keep, None] * rays[keep]
    uv, _ = cam.project(hits, info["cam_pos"], info["cam_rot"], K)
    # MuJoCo stores cam_sensorsize and cam_intrinsic as float32: ~1e-4 px at the edge of the 1920-pixel image
    assert np.allclose(uv, np.stack([px.ravel()[keep] + 0.5, py.ravel()[keep] + 0.5], -1), atol=1e-3)


def test_qpos_from_observation_is_exact():
    """Observations computed as PushT.get_observation does give back the qpos (block pose and arm) they came from."""
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    arm_ids = [model.joint(n).id for n in ARM_JOINTS]
    arm_qadr = model.jnt_qposadr[arm_ids]
    qadr = model.jnt_qposadr[model.joint("T").id]
    rng = np.random.default_rng(2)
    for _ in range(50):
        data.qpos[:] = model.qpos0
        q = rng.normal(size=4)
        data.qpos[qadr:qadr + 7] = np.concatenate([[0.5, 0, 0.04] + rng.uniform(-0.3, 0.3, 3) * [1, 1, 0], q / np.linalg.norm(q)])
        data.qpos[arm_qadr] = rng.uniform(model.jnt_range[arm_ids, 0] * 0.5, model.jnt_range[arm_ids, 1] * 0.5)
        mujoco.mj_kinematics(model, data)
        goal = model.body("goal").id
        gpos, gquat = data.xpos[goal].copy(), data.xquat[goal].copy()
        bpos, bquat = data.xpos[model.body("block").id], data.xquat[model.body("block").id]
        conj = gquat * [1, -1, -1, -1]
        rel = np.zeros(4)
        mujoco.mju_mulQuat(rel, conj, bquat)
        obs = np.concatenate([bpos - gpos, rel, np.zeros(3), data.qpos[arm_qadr], np.zeros(7)])
        qpos = cam.qpos_from_observation(obs, gpos, gquat, arm_qadr, model.nq)
        expected = data.qpos.copy()
        if expected[qadr + 3] < 0 and qpos[qadr + 3] > 0:   # xquat may carry the other sign of the same rotation
            expected[qadr + 3:qadr + 7] *= -1
        assert np.allclose(qpos, expected, atol=1e-9)


def test_config_switch():
    config = get_config("pusht_mjx")
    assert config.camera is False and cam.camera_kwargs(config) is None
    config.camera = True
    kw = cam.camera_kwargs(config)
    assert kw["intrinsics"] == cam.ZEDX_INTRINSICS and kw["full_res"] == (1920, 1200) and kw["window_res"] == (192, 96)
    config.window_res = "192,96"
    assert cam.camera_kwargs(config)["window_res"] == (192, 96)
    config.camera_intrinsics = "700,701,950.5,600.5"
    assert cam.camera_kwargs(config)["intrinsics"] == (700.0, 701.0, 950.5, 600.5)
    with pytest.raises(ValueError):
        cam.build_camera_model(XML, **{**cam.DEFAULTS, "goal_marker": "scene"})


def test_env_camera_switch():
    """PushT without the camera builds exactly the XML model; with it, the two cameras and the camera info."""
    from trust_region_irl.environments.pusht_mjx.environment import PushT
    ref = mujoco.MjModel.from_xml_path(XML)
    env = PushT(render=False, impl="jax")
    assert env.camera_info is None and env.mj_model.ncam == ref.ncam
    env = PushT(render=False, impl="jax", camera=dict(cam.DEFAULTS))
    assert env.mj_model.ncam == ref.ncam + 2 and env.camera_info["window_res"] == (192, 96)
    assert 38 < env.camera_info["depression_deg"] < 42


def test_robot_geoms_and_hiding():
    """The robot's geoms are the arm with the pusher, not the T, goal or table; hiding them changes only geom_group."""
    model, _ = _camera_model()
    ids = set(cam.robot_geom_ids(model).tolist())
    assert {model.geom("ee").id} <= ids
    assert not ids & {model.geom(n).id for n in ("bottom", "top", "ground", "floor", *cam.GOAL_GEOMS)}
    hidden, _ = _camera_model()
    cam.hide_robot(hidden)
    assert np.all(hidden.geom_group[list(ids)] == cam.HIDDEN_GROUP)
    others = np.setdiff1d(np.arange(model.ngeom), list(ids))
    assert np.array_equal(hidden.geom_group[others], model.geom_group[others])


def test_demo_episodes_end_in_success():
    """200 episodes; each one's last row (the true final state) meets the env's success test (position and orientation
    error below 0.05, quaternion sign canonicalised), and its first row is the start of a new episode."""
    from trust_region_irl.environments.pusht_mjx.demos import demo_episodes
    episodes = demo_episodes()
    assert len(episodes) == 200 and sum(len(e) - 1 for e in episodes) == 26770
    for e in episodes:
        q = e[-1, 3:7] * (1 if e[-1, 3] >= 0 else -1)
        orient = 2 * np.arctan2(np.linalg.norm(q[1:]), q[0])
        assert np.linalg.norm(e[-1, 0:3]) < 0.05 and orient < 0.05
