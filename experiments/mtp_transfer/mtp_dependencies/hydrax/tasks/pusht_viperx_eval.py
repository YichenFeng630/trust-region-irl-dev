"""PushT for MTP with the Trossen ViperX 300s instead of the FR3: the scene of the pusht_viperx environment
(trust_region_irl/environments/pusht_viperx/data/scene_mjx_free.xml; same T, goal, sensors and look, smaller table, the
5-joint ViperX with the FR3 env's pusher) and its controller. MTP's control is the planar pusher velocity (vx, vy); the
env's controller (PushTViperX._differential_ik) maps it to joint-velocity commands with the analytic IK (ViperXPusherIK: pusher
at a point at the fixed height Z_HOLD, pointing straight down): a PD law through the velocity servos, feedforward
qd_ref = (IK(p + v dt) - IK(p)) / dt (damping- and friction-compensated) plus IK_GAIN * (IK(p) - q), p = current pusher xy
at Z_HOLD; dt = how long the command is held (planner rollouts: task.dt = 3 physics steps; execution: 1 physics step). The cost (MTP's own or a learned reward) and
everything else are PushTFranka's.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from hydrax.tasks.pusht_franka_eval import PushTFranka

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from trust_region_irl.environments.pusht_viperx.environment import ViperXPusherIK, PushTViperX as PushTViperXEnv

VIPERX_SCENE = REPO / "trust_region_irl" / "environments" / "pusht_viperx" / "data" / "scene_mjx_free.xml"


class PushTViperX(PushTFranka):
    ARM_JOINT_NAMES = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle")
    RENDER_TASK = "pusht_viperx"
    Z_HOLD = PushTViperXEnv.Z_HOLD   # 0.045 m, as the env
    IK_GAIN = PushTViperXEnv.IK_GAIN   # 12.5/s, as the env

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ik = ViperXPusherIK(self.mj_model)
        self.joint_vel_limits = np.asarray(self.mj_model.actuator_ctrlrange[:, 1], dtype=np.float64)   # velocity-actuator ctrlrange
        kv = self.mj_model.actuator_gainprm[:, 0]   # velocity-servo damping compensation, as the env: (kv + damping) / kv
        dofs = self.mj_model.jnt_dofadr[self.mj_model.actuator_trnid[:, 0]]
        self.damping_comp = (kv + self.mj_model.dof_damping[dofs]) / kv
        self.friction_comp = self.mj_model.dof_frictionloss[dofs] / kv   # dry-friction compensation, as the env

    def free_scene_path(self):
        return VIPERX_SCENE.as_posix()

    def initial_arm_qpos(self, mj_data):
        """The pusher tip at goal_pos_ee, pointing straight down (analytic IK, as the env's start pose)."""
        return self.ik.solve(np.asarray(self.goal_pos_ee, dtype=np.float64))

    def _dq(self, q, vel_xy, dt, xp):
        """The env's controller (PushTViperX._differential_ik) for a command held dt seconds: xp = jnp (planner) or np.
        The current pusher xy comes from the joint angles (ViperXPusherIK.tip), as in the env."""
        p = xp.concatenate([self.ik.tip(q, xp)[0:2], xp.asarray([self.Z_HOLD])])   # current pusher xy, at the held height
        q_p = self.ik.solve(p, xp)
        q_next = self.ik.solve(p + xp.concatenate([vel_xy * dt, xp.zeros(1)]), xp)
        qd_ref = (q_next - q_p) / dt
        dq = xp.asarray(self.damping_comp) * qd_ref + self.IK_GAIN * (q_p - q) + xp.asarray(self.friction_comp) * xp.tanh(qd_ref / 0.05)
        dq = xp.nan_to_num(dq, nan=0.0, posinf=0.0, neginf=0.0)
        limits = xp.asarray(self.joint_vel_limits)
        return dq * xp.minimum(1.0, xp.min(limits / (xp.abs(dq) + 1e-9)))

    def make_control_mapper(self):
        """The planner's IK (in the sampled rollouts, a command is held for task.dt), on MJX data."""
        qadr, dt = jnp.asarray(self.actuator_joint_idxs), float(self.dt)

        @jax.jit
        def mapper(data, control_xy):
            return self._dq(data.qpos[qadr], control_xy, dt, jnp)
        return mapper

    def execution_ik(self, model, data, u):
        """The executed IK (recomputed every physics step), on MuJoCo data."""
        return self._dq(data.qpos[self.actuator_joint_idxs], np.asarray(u, dtype=np.float64), float(model.opt.timestep), np)
