"""PushT with a Trossen ViperX 300s instead of the FR3 (MJX): a copy of pusht_mjx/environment.py where only the robot parts
and the board size change; the task (T, goal, action, rewards, success, episode logic) is pusht_mjx's.

  * Robot: ViperX 300s (MuJoCo Menagerie, BSD-3) with 5 velocity-controlled joints (waist, shoulder, elbow, forearm_roll,
    wrist_angle; wrist_rotate fixed) holding the FR3 env's pusher (stick + 1.5 cm sphere "ee", same contact parameters).
  * 2-D action in [-1, 1] -> *MAX_SPEED = planar pusher velocity (vx, vy). Each substep, as pusht_mjx's IK, from the current
    state, with the analytic IK (ViperXPusherIK: pusher at a point at the fixed height Z_HOLD, pointing straight down):
    p = (current pusher xy, Z_HOLD); qd_ref = (IK(p + v dt) - IK(p)) / dt (the exact joint velocities for v); the velocity
    actuators (kv 12) get  (kv + joint damping) / kv * qd_ref + IK_GAIN * (IK(p) - q) + frictionloss / kv * tanh(qd_ref / 0.05),
    i.e. the joints follow a PD law kp (IK(p) - q) + kd (qd_ref - qd) (kp = IK_GAIN * kv = 150, kd = kv = 12) with the joint
    damping and dry friction compensated: 98.6-100.7% of the commanded speed, the height within 1.1 mm while moving, and
    ~2.3 mm height jitter under MTP-like command jumps (pusht_mjx's FR3: ~1.9 mm). Joint armature 0.195, as the FR3. The
    pusher moves only in the horizontal plane at a fixed height.
  * 20-dim observation, pusht_mjx's in the same order with the ViperX's joints: block_pos_rel_goal(3)
    + block_quat_rel_goal(4) + ee_pos_rel_goal(3) + arm_qpos(5) + arm_qvel(5). Entries 0-6 (the T's pose, what the
    embodiment-free rewards read) mean exactly what they mean in pusht_mjx.
  * Reach and board: the ViperX reaches ~0.585 m from its base at table height with the pusher vertical; its base stands
    at x = 0.185, so the 0.42 x 0.42 m square around the goal is reachable everywhere (checked by IK on a 2 cm grid).
    Start poses are pusht_mjx's sampler (disk of 0.2 m around the goal, any angle, clear of the pusher) plus: the T
    outline, with room for the pusher around it, must lie in that reachable square, so every start is solvable. The table
    (0.52 x 0.62 m; pusht_mjx: 0.8 x 0.8 m) ends at the base on the near side and reaches 0.1 m past the square on the
    other sides, so a T pushed out of the square stays on it (there the robot may not reach it); a T pushed off the table
    ends the episode as a failure.

Control runs at 20 Hz; the model timestep is 0.025 s -> 2 sim substeps per
control step, and the IK is recomputed each substep (as in pusht_mjx).
"""
from copy import deepcopy
from pathlib import Path
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

try:   # Data fields MJX-warp shares across worlds (contact buffers, sizes); they must not be selected per world
    from mujoco.mjx.warp.types import DATA_NON_VMAP as _WARP_SHARED
except ImportError:
    _WARP_SHARED = set()


def _select_state(pred, a, b):
    """where(pred, a, b) over two States, keeping b's world-shared MJX-warp fields (identical to lax.cond for impl='jax')."""
    def sel(path, x, y):
        name = jax.tree_util.keystr(path).split(".")[-1]
        return y if name in _WARP_SHARED else jnp.where(pred, x, y)
    return jax.tree_util.tree_map_with_path(sel, a, b)
import mujoco.mjx._src.support as mjx_support
import mujoco.mjx._src.math as mjx_math
from scipy.spatial.transform import Rotation as R

from trust_region_irl.environments.pusht_viperx.state import State
from trust_region_irl.environments.pusht_viperx.box_space import BoxSpace
from trust_region_irl.environments.pusht_viperx.viewer import MujocoViewer


ARM_JOINT_NAMES = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle"]   # wrist_rotate is fixed in the model


class ViperXPusherIK:
    """Analytic IK of the ViperX pusher at a fixed height, pointing straight down (also used by experiments/mtp_transfer).

    With forearm_roll = 0 the shoulder, elbow and wrist_angle joints all pitch about parallel horizontal axes, so the arm is
    planar in the vertical plane through the waist axis: waist = heading to the target; the wrist joint sits `tool` above the
    pusher tip (the gripper and pusher point straight down); shoulder and elbow are a two-link solve from the shoulder axis
    to the wrist (elbow up); wrist_angle turns the gripper straight down. The link geometry is read from the model.
    solve(target, xp) returns the 5 joint angles (waist, shoulder, elbow, forearm_roll = 0, wrist_angle), xp = np or jnp;
    targets out of reach give the stretched arm towards them.
    """

    def __init__(self, mj_model):
        pos = lambda name: np.array(mj_model.body(name).pos, dtype=np.float64)
        up, fa1, fa2 = pos("upper_forearm_link"), pos("lower_forearm_link"), pos("wrist_link")
        gr, pu, ee = pos("gripper_link"), pos("pusher"), pos("ee_frame")
        assert np.allclose([up[1], fa1[1], fa1[2], fa2[1], fa2[2], gr[1], gr[2], pu[1], pu[2], ee[0], ee[1]], 0.0), "the arm must be planar"
        self.base_xy = pos("base_link")[0:2]
        self.h0 = pos("base_link")[2] + pos("shoulder_link")[2] + pos("upper_arm_link")[2]   # shoulder axis height
        self.ux, self.uz = up[0], up[2]                       # shoulder -> elbow, in the upper arm frame
        self.L1 = float(np.hypot(self.ux, self.uz))
        self.beta1 = float(np.arctan2(-self.uz, self.ux))     # its downward pitch at shoulder = 0
        self.L2 = fa1[0] + fa2[0]                             # elbow -> wrist
        self.tool = gr[0] + pu[0] + ee[2]                     # wrist -> pusher tip (sphere centre), along the gripper's x axis

    def solve(self, target, xp=np):
        dx, dy = target[0] - self.base_xy[0], target[1] - self.base_xy[1]
        waist = xp.arctan2(dy, dx)
        dr = xp.sqrt(dx * dx + dy * dy)
        dz = target[2] + self.tool - self.h0                  # wrist joint relative to the shoulder axis
        c = xp.clip((dr * dr + dz * dz - self.L1 ** 2 - self.L2 ** 2) / (2.0 * self.L1 * self.L2), -1.0, 1.0)
        delta = -xp.arccos(c)                                 # elbow up
        a = xp.arctan2(dz, dr) - xp.arctan2(self.L2 * xp.sin(delta), self.L1 + self.L2 * xp.cos(delta))
        upper = -a                                            # downward pitch of shoulder -> elbow
        fore = -(a + delta)                                   # downward pitch of elbow -> wrist
        shoulder = upper - self.beta1
        elbow = fore - shoulder
        wrist = 0.5 * np.pi - fore                            # gripper x axis straight down
        return xp.stack([waist, shoulder, elbow, xp.zeros_like(waist), wrist])

    def tip(self, q, xp=np):
        """Forward kinematics of the pusher tip (sphere centre) from the joint angles (forearm_roll taken as 0, as commanded):
        the current tip, consistent with q (MuJoCo's xpos after a step still describes the state before it)."""
        waist, shoulder, elbow, wrist = q[0], q[1], q[2], q[4]
        upper, fore = shoulder + self.beta1, shoulder + elbow
        grip = fore + wrist
        r = self.L1 * xp.cos(upper) + self.L2 * xp.cos(fore) + self.tool * xp.cos(grip)
        z = self.h0 - self.L1 * xp.sin(upper) - self.L2 * xp.sin(fore) - self.tool * xp.sin(grip)
        return xp.stack([self.base_xy[0] + r * xp.cos(waist), self.base_xy[1] + r * xp.sin(waist), z])


# ----------------------------- quat helpers (port of hydrax.utils.utils) ---- #
def _quat_normalize(q, eps=1e-8):
    n = jnp.linalg.norm(q)
    return jnp.where(n < eps, jnp.array([1.0, 0.0, 0.0, 0.0]), q / jnp.maximum(n, eps))


def _quat_conj(q):
    w, x, y, z = q
    return jnp.array([w, -x, -y, -z])


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return jnp.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _quat_to_rotvec(qe, eps=1e-8):
    w, x, y, z = qe
    w = jnp.clip(w, -1.0, 1.0)
    angle = 2.0 * jnp.arccos(w)
    s = jnp.sqrt(jnp.maximum(1.0 - w * w, 0.0))
    s_safe = jnp.where(s < eps, 1.0, s)  # avoid the untaken-branch x/0 NaN (autodiff-safe)
    axis = jnp.where(s < eps, jnp.array([1.0, 0.0, 0.0]), jnp.array([x, y, z]) / s_safe)
    return angle * axis


def _quat_error_body(qd, q):
    """Right-invariant error q_e = qd * q^{-1} as a rotation vector."""
    qd = _quat_normalize(qd)
    q = _quat_normalize(q)
    qe = _quat_mul(qd, _quat_conj(q))
    return _quat_to_rotvec(jnp.where(qe[0] < 0.0, -qe, qe))


class PushTViperX:
    # pre-calculated block poses and orientation that are randomly generated while not spawning in the same location as for the end-effector
    # pusht_mjx's presets, two moved towards the goal so the T fits the smaller board (0.40, -0.10 -> 0.42, -0.08; 0.50, -0.15 -> 0.50, -0.12)
    preset_block_poses = jnp.array([[0.60, -0.10,  jnp.pi / 2],
                                     [0.60,  0.10, -jnp.pi / 2],
                                     [0.42, -0.08,  jnp.pi],
                                     [0.62,  0.00,  jnp.pi],
                                     [0.50, -0.12,  jnp.pi / 4],
                                     [0.38,  0.00, -jnp.pi / 2]], dtype=jnp.float32)

    GOAL_POS_EE = np.array([0.45, 0.1, 0.035])
    TOOL_DOWN = np.array([0.0, 0.0, -1.0])   # the pusher axis (ee_frame z, stick -> sphere) is held pointing straight down
    # feedback gain (1/s) onto the IK's configuration (height, tilt, roll errors): kp / kd of the PD law the velocity servos
    # realise (kp 150, kd = kv = 12; see the module docstring). Higher (stiffer) servos let the pusher jitter more under
    # MTP-like command jumps; correcting the whole error in one substep (1/dt = 40/s) made the arm oscillate
    IK_GAIN = 12.5
    MAX_SPEED = 0.35
    CONTROL_FREQ = 20
    # Spawn area: the square around the goal that the pusher reaches everywhere (see the module docstring); the table is larger
    REACH_HALF_SIZE = 0.21     # m, half side of the reachable square around the goal (checked by IK on a 2 cm grid)
    PUSHER_MARGIN = 0.025      # m kept free around a spawned T inside that square: the pusher sphere (0.015) gets behind it
    Z_HOLD = 0.045  # ee height the IK servos toward
    # --- numerical-stability guards (prevent MJX divergence at large nr_envs) ---
    OBS_CLIP = 10.0       # clip observation magnitudes so a diverged env can't
                          # feed huge values into the discriminator/critic
                          # (expert obs absmax is 3.33, ~3x headroom)
    ERR_CLIP = 5.0        # cap pos/orient error (keeps reward finite/bounded)
    DIVERGE_BOUND = 1.0   # block farther than this (m) from goal -> end episode
                          # (~0.57 m table; 1.0 catches off-table blocks early)

    # Singularity Threshold to truncate if the eigenvalue is lesser
    SINGULARITY_THRESHOLD = 0.05

    def __init__(self, render, horizon=250, reward_style="mtp_cost",
                 success_threshold=0.1, feature_fn="base", random_TPos = False,
                 impl="jax", nr_envs=64, contacts_per_env=64, ls_iterations=None, friction=0.0):
        self.random_TPos = random_TPos
        self.horizon = horizon
        self.reward_style = reward_style
        self.success_threshold = success_threshold
        self.feature_fn = feature_fn

        xml_path = (Path(__file__).resolve().parent / "data" / "scene_mjx_free.xml").as_posix()
        self.mj_model = mujoco.MjModel.from_xml_path(xml_path)
        # friction > 0: the T-block and table sliding friction (XML: block 0.5, table 0.6; MuJoCo uses the larger of the two
        # geoms, so both are set). 0 = keep the XML values. The paper's transfer runs use 0.05 (slippery: the source policy drops from 86% to 43% success)
        self.friction = float(friction)
        if self.friction > 0:
            for name in ("bottom", "top", "ground"):
                self.mj_model.geom_friction[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, name), 0] = self.friction
        self.mj_model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        self.mj_data = mujoco.MjData(self.mj_model)
        self.impl = impl   # MJX backend: "jax" (jax.numpy physics) or "warp" (MuJoCo Warp kernels, MuJoCo >= 3.6 for rendering too)
        if ls_iterations is not None:
            self.mj_model.opt.ls_iterations = ls_iterations
        if impl == "warp":
            self.mjx_model = mjx.put_model(self.mj_model, impl="warp")
            o = getattr(self.mjx_model.opt, "_impl", None)
            if hasattr(o, "warn_overflow"):   # MuJoCo >= 4: silence per-step solver/linesearch iteration-limit prints, keep buffer-overflow warnings
                self.mjx_model = self.mjx_model.replace(opt=self.mjx_model.opt.replace(_impl=o.replace(warn_overflow=o.warn_overflow & ~((1 << 9) | (1 << 10)))))
            # warp keeps ONE contact pool shared by all worlds: size it for every env, else contacts are silently dropped
            import inspect
            mk = inspect.signature(mjx.make_data).parameters
            kw = {"naconmax" if "naconmax" in mk else "nconmax": contacts_per_env * nr_envs, "njmax": self.mj_model.njmax if self.mj_model.njmax > 0 else 1200}   # constraint rows per world, from the XML <size njmax>
            if "naccdmax" in mk:   # convex-collision (CCD) buffer: MJX defaults it to ONE world's size, which overflows with many envs
                kw["naccdmax"] = contacts_per_env * nr_envs
            self.mjx_data = mjx.make_data(self.mj_model, impl="warp", **kw)
        else:
            self.mjx_model = mjx.put_model(self.mj_model)
            self.mjx_data = mjx.make_data(self.mjx_model)

        # 20 Hz control; model timestep 0.025 s -> 2 sim steps per control step
        self.nr_intermediate_steps = max(
            round((1.0 / self.CONTROL_FREQ) / self.mj_model.opt.timestep), 1)

        # indices
        self.ee_body_id = self.mj_model.body("ee_frame").id
        self.block_body_id = self.mj_model.body("block").id
        self.goal_body_id = self.mj_model.body("goal").id
        # MTP cost terms (reward_style "mtp_cost"): the expert planner's sensors are body framepos/framequat, i.e. the inertial frames
        self.block_iquat = jnp.array(self.mj_model.body_iquat[self.block_body_id], dtype=jnp.float32)
        self.goal_iquat = jnp.array(self.mj_model.body_iquat[self.goal_body_id], dtype=jnp.float32)
        self.t_site_ids = jnp.array([self.mj_model.site(n).id for n in ("T_1", "T_2", "T_3")])
        arm_joint_ids = [self.mj_model.joint(n).id for n in ARM_JOINT_NAMES]
        self.arm_qadr = jnp.array(self.mj_model.jnt_qposadr[arm_joint_ids])   # qpos addr (5,)
        self.arm_dofadr = jnp.array(self.mj_model.jnt_dofadr[arm_joint_ids])  # dof addr (5,)
        self._arm_qadr_np = np.array(self.mj_model.jnt_qposadr[arm_joint_ids])
        self._arm_dofadr_np = np.array(self.mj_model.jnt_dofadr[arm_joint_ids])
        self.joint_limits = self.mj_model.jnt_range[arm_joint_ids]  # (5, 2)
        self.ik = ViperXPusherIK(self.mj_model)   # analytic pusher IK (fixed height, pointing down)
        # velocity-servo damping compensation per joint: (kv + joint damping) / kv
        _kv = self.mj_model.actuator_gainprm[:, 0]
        _damping = self.mj_model.dof_damping[self.mj_model.jnt_dofadr[self.mj_model.actuator_trnid[:, 0]]]
        self.damping_comp = jnp.array((_kv + _damping) / _kv, dtype=jnp.float32)
        # dry-friction compensation per joint (frictionloss / kv; only the elbow has much: 1.74 N m), smoothed by tanh
        self.friction_comp = jnp.array(self.mj_model.dof_frictionloss[self.mj_model.jnt_dofadr[self.mj_model.actuator_trnid[:, 0]]] / _kv, dtype=jnp.float32)
        # Per-joint IK velocity cap = the velocity-actuator ctrlrange (±3.14 rad/s for every ViperX joint).
        # Element-wise clamp before mjx (anti-flailing) that actually binds, unlike a single scalar cap.
        self.joint_vel_limits = jnp.array(self.mj_model.actuator_ctrlrange[:, 1], dtype=jnp.float32)  # (5,)

        # Goal pose + mocap. The goal is a mocap body; mjx does NOT auto-fill
        # mocap_pos/quat and (in mjx 3.2.7) does NOT compute framepos/framequat
        # sensors with a reftype. So we set the goal mocap explicitly on reset and
        # compute block/ee pose relative to the goal from body kinematics (xpos/xquat).
        _gd = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, _gd)
        self.goal_pos = jnp.array(_gd.xpos[self.goal_body_id], dtype=jnp.float32)
        self.goal_quat = jnp.array(_gd.xquat[self.goal_body_id], dtype=jnp.float32)
        self.mocap_pos = jnp.array(_gd.mocap_pos, dtype=jnp.float32)
        self.mocap_quat = jnp.array(_gd.mocap_quat, dtype=jnp.float32)

        # table (body "ground"): world-frame centre and half extents in x and y (its geom is yawed, so size is rotated)
        gid = self.mj_model.geom("ground").id
        g_half = np.abs(_gd.geom_xmat[gid].reshape(3, 3)) @ self.mj_model.geom_size[gid]
        self.board_center = jnp.array(_gd.geom_xpos[gid][0:2], dtype=jnp.float32)
        self.board_half = jnp.array(g_half[0:2], dtype=jnp.float32)
        reach_lo = np.asarray(self.goal_pos[0:2]) - self.REACH_HALF_SIZE
        reach_hi = np.asarray(self.goal_pos[0:2]) + self.REACH_HALF_SIZE
        assert np.all(reach_lo >= np.asarray(self.board_center) - g_half[0:2] - 1e-6) and np.all(reach_hi <= np.asarray(self.board_center) + g_half[0:2] + 1e-6), \
            "the reachable spawn square must lie on the table"

        # precompute the fixed initial qpos (block pose + IK'd arm) once on CPU
        self.initial_qpos = jnp.array(self._compute_initial_qpos(), dtype=jnp.float32)
        self.initial_qvel = jnp.zeros(self.mjx_model.nv, dtype=jnp.float32)

        # 2-D normalised action, 20-dim observation
        self.single_action_space = BoxSpace(
            low=jnp.array([-1.0, -1.0]), high=jnp.array([1.0, 1.0]),
            shape=(2,), dtype=jnp.float32)
        self.single_observation_space = BoxSpace(
            low=-jnp.inf, high=jnp.inf, shape=(10 + 2 * len(ARM_JOINT_NAMES),), dtype=jnp.float32)
        # obs = block pos (3), block quat (4), ee pos rel goal (3), arm joint pos (5) and vel (5); the reward sees the T's pose only (the first 7), as in pusht_mjx
        self.encoder_input_indices = tuple(range(0, 7))
        self.encoder_quat_index = 3   # the block quaternion (wxyz) starts at entry 3 of the encoder input (canonical_quat)
        if self.feature_fn == "state_action":
            feature_dim = self.single_observation_space.shape[0] + self.single_action_space.shape[0]
        elif self.feature_fn == "base":
            feature_dim = 4  # [-pos_err, -orient_err, -ee_block_dist, -ctrl]
        elif self.feature_fn == "base_rbf":
            feature_dim = 7  # [-pos_err, -orient_err, -ee_block, pos_bump_tight, pos_bump_wide, ori_bump, goal_bump]
        else:
            feature_dim = self.single_observation_space.shape[0]
        self.single_features_shape = BoxSpace(
            low=-jnp.inf, high=jnp.inf, shape=(feature_dim,), dtype=jnp.float32)

        self.viewer = None
        if render:
            dt = self.mj_model.opt.timestep * self.nr_intermediate_steps
            self.viewer = MujocoViewer(self.mj_model, dt, nr_presets=len(self.preset_block_poses))
            c_model = deepcopy(self.mj_model)
            c_data = mujoco.MjData(c_model)
            mujoco.mj_step(c_model, c_data, 1)
            self.light_xdir = c_data.light_xdir
            self.light_xpos = c_data.light_xpos
            del c_model, c_data

    # ----------------------------------------------------------------- setup #
    def _compute_initial_qpos(self):
        """The fixed start (as pusht_mjx: block at preset 0, pusher at GOAL_POS_EE), the arm from the analytic IK."""
        m, d = self.mj_model, mujoco.MjData(self.mj_model)
        # fixed block pose (free joint qpos[0:7])
        d.qpos[0] = self.preset_block_poses[0][0]
        d.qpos[1] = self.preset_block_poses[0][1]
        d.qpos[2] = 0.045
        half = self.preset_block_poses[0][2] * 0.5
        d.qpos[3:7] = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])  # wxyz, z-rot
        d.qpos[self._arm_qadr_np] = self.ik.solve(np.asarray(self.GOAL_POS_EE, dtype=np.float64))
        return d.qpos.copy()

    # ------------------------------------------------------------- dynamics #
    def _differential_ik(self, data, vel_xy):
        """Planar pusher velocity (m/s) -> the 5 joint-velocity commands, as pusht_mjx's IK from the current state (see the
        module docstring): the analytic IK's exact joint velocities for vel_xy plus a pull onto its configuration at the held
        height and pointing down, as a PD law through the velocity servos. The current pusher xy comes from the joint angles
        (ViperXPusherIK.tip), since data.xpos lags one substep behind qpos after mjx.step."""
        dt = self.mj_model.opt.timestep
        q = data.qpos[self.arm_qadr]
        p = jnp.concatenate([self.ik.tip(q, jnp)[0:2], jnp.array([self.Z_HOLD])])   # current pusher xy, at the held height
        q_p = self.ik.solve(p, jnp)
        q_next = self.ik.solve(p + jnp.concatenate([vel_xy * dt, jnp.zeros(1)]), jnp)
        qd_ref = (q_next - q_p) / dt   # the exact joint velocities for vel_xy
        # PD law through the velocity servos: feedforward (damping-compensated) + feedback onto the IK's configuration + friction
        dq = self.damping_comp * qd_ref + self.IK_GAIN * (q_p - q) + self.friction_comp * jnp.tanh(qd_ref / 0.05)
        dq = jnp.nan_to_num(dq, nan=0.0, posinf=0.0, neginf=0.0)
        # scale the whole vector by one factor so joint ratios (hence ee direction) are preserved under the velocity cap
        scale = jnp.minimum(1.0, jnp.min(self.joint_vel_limits / (jnp.abs(dq) + 1e-9)))
        return dq * scale

    @partial(jax.vmap, in_axes=(None, 0, None))
    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key, eval_mode):
        data = self.mjx_data
        next_observation = jnp.zeros(self.single_observation_space.shape, dtype=jnp.float32)
        info = {
            "rollout/episode_return": 0.0,
            "rollout/episode_length": 0,
            "rollout/is_success": 0.0,
            "rollout/task_score": 0.0,
            "env_info/pos_err": 0.0,
            "env_info/orient_err": 0.0,
            "env_info/success_step_rate": 0.0,
            "env_info/reward_dist": 0.0,
            "env_info/reward_orient": 0.0,
            "env_info/reward_ctrl": 0.0,
            "env_info/diverged": 0.0,
            "env_info/off_board": 0.0,
        }
        info_episode_store = {"episode_return": 0.0, "episode_length": 0}
        state = State(data, next_observation, next_observation, 0.0, False, False,
                      info, info_episode_store, key, jnp.float32(self.success_threshold))
        return self._reset(state)

    @partial(jax.vmap, in_axes=(None, 0, None))
    @partial(jax.jit, static_argnums=(0,))
    def reset_to_preset(self, state, preset_idx):
        """Reset every env to block preset `preset_idx`, keeping the state's pytree structure (used by render)."""
        return self._reset(state, preset_idx)

    @partial(jax.vmap, in_axes=(None, 0))
    @partial(jax.jit, static_argnums=(0,))
    def reset_to_random(self, state):
        """Reset every env to a random safe T pose, even if random_TPos is off (used by render, key T)."""
        return self._reset(state, force_random=True)

    @partial(jax.jit, static_argnums=(0,), static_argnames=("force_random",))
    def _reset(self, state, preset_idx=None, force_random=False):
        if preset_idx is not None or self.random_TPos or force_random:
            key = state.key

            if preset_idx is not None:
                # Fixed preset pose (used by the viewer / render)
                block_xy = self.preset_block_poses[preset_idx][0:2]
                block_angle = self.preset_block_poses[preset_idx][2]

            else:
                SPAWN_RADIUS = 0.20  # m, maximum distance of the T origin from the goal
                EE_SPHERE_RADIUS = 0.015 # m, geom "ee" on body ee_frame
                EE_CLEARANCE = 0.02 # m, minimum gap between the T surface and the end-effector sphere
                MAX_TRIES = 64 # redraws before falling back to a known-safe pose (pusht_mjx: 32; the board check rejects more draws)

                # T in its own frame: centres and half sizes of the "bottom" and "top" boxes (scene_mjx_free.xml)
                t_box_centres = jnp.array([[0.0, 0.0], [0.075, 0.0]], dtype=jnp.float32)
                t_box_half_sizes = jnp.array([[0.05, 0.025], [0.025, 0.06]], dtype=jnp.float32)

                ee_xy = jnp.array(self.GOAL_POS_EE[0:2], dtype=jnp.float32)
                goal_xy = self.goal_pos[0:2]
                min_distance = EE_SPHERE_RADIUS + EE_CLEARANCE

                def ee_to_t_distance(xy, angle):
                    # Distance in the table plane from the end-effector centre to the T surface (0 if inside)
                    d = ee_xy - xy
                    c, s = jnp.cos(angle), jnp.sin(angle)
                    p = jnp.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])  # end effector in the T frame
                    outside = jnp.maximum(jnp.abs(p - t_box_centres) - t_box_half_sizes, 0.0)
                    return jnp.min(jnp.linalg.norm(outside, axis=-1))

                def draw(key):
                    key, k_r, k_phi, k_angle = jax.random.split(key, 4)
                    rho = SPAWN_RADIUS * jnp.sqrt(jax.random.uniform(k_r))  # sqrt -> uniform over the disk area
                    phi = jax.random.uniform(k_phi, minval=0.0, maxval=2 * jnp.pi)
                    xy = goal_xy + rho * jnp.array([jnp.cos(phi), jnp.sin(phi)])
                    angle = jax.random.uniform(k_angle, minval=0.0, maxval=2 * jnp.pi)
                    return key, xy, angle

                def t_corners(xy, angle):
                    # the 8 corners of the T's two boxes in the table plane
                    c, s = jnp.cos(angle), jnp.sin(angle)
                    rot = jnp.array([[c, -s], [s, c]])
                    signs = jnp.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
                    local = (t_box_centres[:, None, :] + signs[None] * t_box_half_sizes[:, None, :]).reshape(-1, 2)
                    return xy + local @ rot.T

                def in_reach(xy, angle):
                    # the T, with PUSHER_MARGIN around it, lies in the reachable square around the goal (so the start is solvable)
                    rel = jnp.abs(t_corners(xy, angle) - goal_xy)
                    return jnp.all(rel <= self.REACH_HALF_SIZE - self.PUSHER_MARGIN)

                def valid(xy, angle):
                    return (ee_to_t_distance(xy, angle) >= min_distance) & in_reach(xy, angle)

                def unsafe(carry):
                    _, xy, angle, tries = carry
                    return (~valid(xy, angle)) & (tries < MAX_TRIES)

                def redraw(carry):
                    key, _, _, tries = carry
                    key, xy, angle = draw(key)
                    return key, xy, angle, tries + 1

                key, block_xy, block_angle = draw(key)
                key, block_xy, block_angle, _ = jax.lax.while_loop(unsafe, redraw, (key, block_xy, block_angle, 0))

                # Fallback if every try was unsafe: preset 0 (the dataset start pose), known to be safe (and on the board)
                safe = valid(block_xy, block_angle)
                block_xy = jnp.where(safe, block_xy, self.preset_block_poses[0][0:2])
                block_angle = jnp.where(safe, block_angle, self.preset_block_poses[0][2])

            half_angle = block_angle * 0.5
            block_quat = jnp.array([jnp.cos(half_angle), 0.0, 0.0, jnp.sin(half_angle)])
            block_z = 0.045
            block_qpos = jnp.concatenate([block_xy, jnp.array([block_z]), block_quat])
            qpos = self.initial_qpos.at[0:7].set(block_qpos)

            data = self.mjx_data
            data = data.replace(qpos=qpos, qvel=self.initial_qvel,
                                ctrl=jnp.zeros(self.mjx_model.nu),
                                mocap_pos=self.mocap_pos, mocap_quat=self.mocap_quat)

        else:
            key = state.key
            data = self.mjx_data
            data = data.replace(qpos=self.initial_qpos, qvel=self.initial_qvel,
                                ctrl=jnp.zeros(self.mjx_model.nu),
                                mocap_pos=self.mocap_pos, mocap_quat=self.mocap_quat)

        data = mjx.forward(self.mjx_model, data)

        next_observation = self.get_observation(data)
        info = dict(state.info)
        return state.replace(
            key=key,
            data=data,
            next_observation=next_observation,
            actual_next_observation=next_observation,
            reward=0.0, terminated=False, truncated=False,
            info=info,
            info_episode_store={"episode_return": 0.0, "episode_length": 0},
        )

    @partial(jax.vmap, in_axes=(None, 0, 0))
    @partial(jax.jit, static_argnums=(0,))
    def step(self, state, action):
        return self._step(state, action)

    @partial(jax.jit, static_argnums=(0,))
    def _step(self, state, action):
        vel_xy = jnp.clip(action, -1.0, 1.0) * self.MAX_SPEED

        def substep(data, _):
            dq= self._differential_ik(data, vel_xy)
            data = mjx.step(self.mjx_model, data.replace(ctrl=dq))
            return data, None

        data, _ = jax.lax.scan(substep, state.data, xs=(), length=self.nr_intermediate_steps)

        # after mjx.step, xpos/xquat still describe the pre-integration state; refresh
        # them so obs/reward match the post-step qpos (as in the expert data). The IK
        # keeps using the stale kinematics, like the generator's mj_step + sensordata.
        obs_data = mjx.kinematics(self.mjx_model, data)

        state.info_episode_store["episode_length"] += 1
        next_observation = self.get_observation(obs_data)
        reward, r_info = self.get_reward(obs_data, action, state.success_threshold)
        terminated = r_info["env_info/success_step_rate"] > 0.5
        # divergence guard: block left a sane region (huge-finite) or state went
        # NaN -> end the episode so it resets instead of accumulating garbage.
        # (NaN > bound is False, so explicit isnan checks are needed; qvel/xpos can
        #  go NaN a step before qpos, so cover qvel too.)
        block_pos_raw = obs_data.xpos[self.block_body_id] - self.goal_pos
        diverged = (jnp.nan_to_num(jnp.linalg.norm(block_pos_raw), nan=jnp.inf) > self.DIVERGE_BOUND) \
            | jnp.any(jnp.isnan(data.qpos)) | jnp.any(jnp.isnan(data.qvel))
        at_horizon = state.info_episode_store["episode_length"] >= self.horizon
        # pushed off the table (its origin past an edge): ends the episode and counts as a failure (logged, unlike a divergence)
        block_on_board_xy = jnp.abs(obs_data.xpos[self.block_body_id][0:2] - self.board_center)
        off_board = jnp.any(block_on_board_xy > self.board_half) & ~diverged
        state.info["env_info/off_board"] = off_board.astype(jnp.float32)

        truncated = at_horizon | diverged | off_board
        done = terminated | truncated

        state.info.update(r_info)
        state.info["env_info/diverged"] = diverged.astype(jnp.float32)
        state.info_episode_store["episode_return"] += reward
        # Log episode aggregates ONLY for genuine completions (success or horizon),
        # NOT divergence-resets -- otherwise short blow-up returns pollute the means
        # (the -7e9-style artifact). Auto-reset below still uses the full `done`.
        log_done = terminated | at_horizon | off_board
        state.info["rollout/episode_return"] = jnp.where(log_done, state.info_episode_store["episode_return"], state.info["rollout/episode_return"])
        state.info["rollout/episode_length"] = jnp.where(log_done, state.info_episode_store["episode_length"], state.info["rollout/episode_length"])
        state.info["rollout/is_success"] = jnp.where(log_done, terminated.astype(jnp.float32), state.info["rollout/is_success"])
        # task score for choosing best.model (higher is better): success, ties broken by the final position + orientation error (m + rad)
        state.info["rollout/task_score"] = jnp.where(log_done, terminated.astype(jnp.float32) - 0.1 * (r_info["env_info/pos_err"] + r_info["env_info/orient_err"]), state.info["rollout/task_score"])

        def when_done(_):
            start_state = self._reset(state)
            return start_state.replace(
                actual_next_observation=next_observation,
                reward=reward, terminated=terminated, truncated=truncated)

        def when_not_done(_):
            return state.replace(
                data=data,
                next_observation=next_observation,
                actual_next_observation=next_observation,
                reward=reward, terminated=terminated, truncated=truncated)

        # per-field select instead of lax.cond: under vmap cond becomes a select over every leaf, which would batch MJX-warp's world-shared Data fields
        return _select_state(done, when_done(None), when_not_done(None))

    # --------------------------------------------------------- observation #
    def _block_rel_goal(self, data):
        """Block pose relative to the goal, from body kinematics (version-robust).

        The goal frame is axis-aligned (identity quat), so the relative position
        is just the world difference; the relative quat is conj(goal)*block.
        """
        block_pos = data.xpos[self.block_body_id] - self.goal_pos
        block_quat = _quat_mul(_quat_conj(self.goal_quat), data.xquat[self.block_body_id])
        return block_pos, block_quat

    def get_observation(self, data):
        block_pos, block_quat = self._block_rel_goal(data)
        ee_rel = data.xpos[self.ee_body_id] - self.goal_pos
        arm_q = data.qpos[self.arm_qadr]
        arm_v = data.qvel[self.arm_dofadr]
        obs = jnp.concatenate([block_pos, block_quat, ee_rel, arm_q, arm_v])
        # nan_to_num + clip: a diverged env stays bounded so it can't poison the
        # discriminator/critic (expert obs are all < ~3, so clipping never alters them).
        obs = jnp.nan_to_num(obs, nan=0.0, posinf=self.OBS_CLIP, neginf=-self.OBS_CLIP)
        return jnp.clip(obs, -self.OBS_CLIP, self.OBS_CLIP)

    def _goal_errors(self, data):
        block_pos, block_quat = self._block_rel_goal(data)
        block_quat = jnp.where(block_quat[0] < 0.0, -block_quat, block_quat)
        pos_err = jnp.linalg.norm(block_pos)
        orn_err = jnp.linalg.norm(_quat_to_rotvec(block_quat))
        # NaN/huge -> max error (a diverged state is a failure, not a success), bounded
        pos_err = jnp.clip(jnp.nan_to_num(pos_err, nan=self.ERR_CLIP, posinf=self.ERR_CLIP), 0.0, self.ERR_CLIP)
        orn_err = jnp.clip(jnp.nan_to_num(orn_err, nan=jnp.pi, posinf=jnp.pi), 0.0, jnp.pi)
        return pos_err, orn_err

    def mtp_cost(self, data):
        """MTP's running cost for PushT (hydrax pusht_franka_eval.py, block_type "free", reward_path "error"), from the same sensors:
        30 |block - goal| + 3 * rotation angle(block, goal) + 0.005 * sum_i |ee - T_i|, with body framepos/framequat = inertial frames."""
        pos_cost = jnp.linalg.norm(data.xipos[self.block_body_id] - data.xipos[self.goal_body_id])
        block_q = mjx_math.quat_mul(data.xquat[self.block_body_id], self.block_iquat)
        goal_q = mjx_math.quat_mul(data.xquat[self.goal_body_id], self.goal_iquat)
        block_q = jnp.where(block_q[0] < 0, -block_q, block_q)
        goal_q = jnp.where(goal_q[0] < 0, -goal_q, goal_q)
        orient_cost = jnp.linalg.norm(mjx_math.quat_sub(block_q, goal_q))
        ee_block_cost = jnp.sum(jnp.linalg.norm(data.xipos[self.ee_body_id][None] - data.site_xpos[self.t_site_ids], axis=-1))
        return 30.0 * pos_cost + 3.0 * orient_cost + 0.005 * ee_block_cost

    def get_reward(self, data, action, success_threshold):
        # success_threshold comes from the state (not self.success_threshold), so the training loop can change it
        pos_err, orn_err = self._goal_errors(data)
        is_success = ((pos_err < success_threshold) & (orn_err < success_threshold)).astype(jnp.float32)

        reward_dist = -pos_err
        reward_orient = -orn_err
        reward_ctrl = -jnp.sum(jnp.square(action))
        if self.reward_style == "mtp_cost":   # paper: the return is the negative of the expert planner's (MTP) cost
            reward = -self.mtp_cost(data)
        elif self.reward_style == "sparse":
            reward = jnp.where(is_success > 0.5, 1.0, 0.0)
        else:
            reward = -(pos_err + orn_err)
        # explicit bounded neginf (default is ~-3.4e38) so a future reward-sign
        # change can't reintroduce a huge-negative leak into the critic
        if self.reward_style == "mtp_cost":   # a diverged (NaN) state gets a large cost, not 0
            reward = jnp.nan_to_num(reward, nan=-1000.0, posinf=0.0, neginf=-1000.0)
        else:
            reward = jnp.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=-10.0)

        info = {
            "env_info/pos_err": pos_err,
            "env_info/orient_err": orn_err,
            "env_info/success_step_rate": is_success,
            "env_info/reward_dist": reward_dist,
            "env_info/reward_orient": reward_orient,
            "env_info/reward_ctrl": reward_ctrl,
        }
        return reward, info

    def render(self, state):
        # Apply a block preset (or random pose, key T) picked in the viewer, and re-apply it whenever an episode auto-resets.
        preset = self.viewer.preset
        random_pose = self.viewer.random_pose
        new_episode = int(np.asarray(state.info_episode_store["episode_length"])[0]) == 0
        if self.viewer.preset_changed or ((preset is not None or random_pose) and new_episode):
            self.viewer.preset_changed = False
            if random_pose:
                state = self.reset_to_random(state)
            else:
                # None falls back to the env's own choice (random pose if random_TPos, else the default pose)
                state = self.reset_to_preset(state, None if preset is None else jnp.int32(preset))
        env_id = 0
        data = mjx.get_data(self.mj_model, state.data)[env_id]
        data.light_xdir = self.light_xdir
        data.light_xpos = self.light_xpos
        self.viewer.render(data)
        return state

    def close(self):
        if self.viewer:
            self.viewer.close()

    def feature_from_transition(self, observation, action, eps=1e-4):
        observation = jnp.asarray(observation, dtype=jnp.float32)
        action = jnp.asarray(action, dtype=jnp.float32)
        squeeze_output = observation.ndim == 1
        if squeeze_output:
            observation = observation[None, :]
            action = action[None, :]

        if self.feature_fn == "base_rbf":
            # Engineered features that make matching the expert REQUIRE reaching the
            # goal (not just matching its average distance). The broad "-err" terms
            # pull toward the goal; the goal-centered Gaussian "bumps" are peaked at
            # the goal -> high for the expert (which arrives) and ~0 for a policy
            # parked partway, AND steep near the goal (a real finishing gradient).
            block_pos = observation[:, 0:3]
            w = observation[:, 3]
            ee_rel = observation[:, 7:10]
            pos_err = jnp.linalg.norm(block_pos, axis=-1)
            orient_err = 1.0 - jnp.clip(w * w, 0.0, 1.0)          # sin^2(theta/2): 0 aligned, 0.5 at 90deg, 1 at 180deg
            ee_block = jnp.linalg.norm(ee_rel - block_pos, axis=-1)
            pos_bump_tight = jnp.exp(-(pos_err / 0.04) ** 2)      # ~1 only when essentially placed
            pos_bump_wide = jnp.exp(-(pos_err / 0.12) ** 2)
            ori_bump = jnp.exp(-(orient_err / 0.15) ** 2)
            goal_bump = jnp.exp(-(((pos_err + orient_err)) / 0.10) ** 2)  # smooth success proxy
            features = jnp.stack([-pos_err, -orient_err, -ee_block,
                                  pos_bump_tight, pos_bump_wide, ori_bump, goal_bump], axis=-1)
        elif self.feature_fn == "state_action":
            features = jnp.concatenate([observation, action], axis=-1)

        elif self.feature_fn == "base_without_ctrl":
            block_pos = observation[:, 0:3]            # block pos rel goal
            w = observation[:, 3]                      # block quat w (rel goal)
            ee_rel = observation[:, 7:10]              # ee pos rel goal
            pos_err = jnp.linalg.norm(block_pos, axis=-1)
            orient_err = 1.0 - jnp.clip(w * w, 0.0, 1.0)        # sin^2(theta/2); 0 = aligned
            ee_block = jnp.linalg.norm(ee_rel - block_pos, axis=-1)  # ee-to-block dist (contact)
            features = jnp.stack([-pos_err, -orient_err, -ee_block], axis=-1)

        elif self.feature_fn == "base":
            # Engineered, goal-relevant features so the LINEAR reward r=theta^T phi
            # can express the task (a linear reward over raw block coords cannot).
            # All are negative "rewards" (higher = better), mirroring point_maze.
            block_pos = observation[:, 0:3]            # block pos rel goal
            w = observation[:, 3]                      # block quat w (rel goal)
            ee_rel = observation[:, 7:10]              # ee pos rel goal
            pos_err = jnp.linalg.norm(block_pos, axis=-1)
            orient_err = 1.0 - jnp.clip(w * w, 0.0, 1.0)        # sin^2(theta/2); 0 = aligned
            ee_block = jnp.linalg.norm(ee_rel - block_pos, axis=-1)  # ee-to-block dist (contact)
            ctrl = jnp.sum(jnp.square(action), axis=-1)
            features = jnp.stack([-pos_err, -orient_err, -ee_block, -ctrl], axis=-1)

        elif self.feature_fn == "pos_ort":
            block_pos = observation[:, 0:3]  # block pos rel goal
            w = observation[:, 3]  # block quat w (rel goal)
            pos_err = jnp.linalg.norm(block_pos, axis=-1).reshape(-1, 1)
            orient_err = (1.0 - jnp.clip(w * w, 0.0, 1.0)).reshape(-1, 1)  # sin^2(theta/2); 0 = aligned
            features = jnp.concatenate([-pos_err, -orient_err], axis=-1)
        else:
            features = observation

        if squeeze_output:
            return features[0]
        return features
