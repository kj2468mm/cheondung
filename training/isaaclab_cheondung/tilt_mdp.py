"""Body-pose (tilt) task for Cheondung: command, rewards and privileged observations.

The robot stands on all four feet and follows a body pose command [roll, pitch, yaw, height offset] like the
old IK tilt mode of the phone controller (m = 1: roll +-20 deg, pitch +-14 deg, yaw +-21 deg, height +-30 mm,
roll / pitch reach full scale in 0.125 s, yaw in 0.3 s, and return to 0 at the same rate when released).

Angles are body angles relative to the stance: roll / pitch relative to gravity, yaw relative to the heading of
the feet (front-feet midpoint minus rear-feet midpoint, averaged with the left-right axis), height = base origin
above the ground minus the standing height.

Yaw fix (TY1, 2026-11-26): the first run never turned the body (yaw error ~20 deg at +-21 deg command, also
against the feet) because (1) the stance reward measured the feet in the base yaw frame, so a body yaw over
planted feet looked like displaced feet (21 deg -> stance reward 1.0 -> 0.03, as large as the whole yaw reward),
(2) the yaw reward std 0.1 rad gave no gradient beyond ~10 deg, (3) the yaw reference was the heading at the
episode start, which drifts after every step and is not observable. Now yaw is measured against the feet (a
function of the joint angles while the feet are planted), the stance reward uses the feet frame, and the yaw
reward has a wide plus a fine term.

TY2 (2026-12-01, KJ): on the robot the tilt policy turned too much or too little for the same command. The command
term TiltIKCommand also runs the old IK tilt mode (tilt_ik.py: same foot targets, leg IK and pose_follow filter
tau 0.05 s / 400 mm/s as can_do_lg_sync_clean.py) and gives its joint angles as a reference
(q_ref = default + IK(command) - IK(0)); rewards track_ik_joints_exp / track_ik_joint_vel_exp make the policy
reproduce the IK response. The IK angles are the training-frame angles (checked against rl_odo forward kinematics).

With the feet planted the whole pose is a function of the joint angles, so the policy needs no
extra sensor: its observations are the walking policy's terms with this 4-value command in place of the
velocity command.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .tilt_ik import follow as ik_follow
from .tilt_ik import ik_q
from .tilt_ik import tilt_targets as ik_tilt_targets

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

STANDING_HEIGHT = 0.245  # base origin above the ground in the CAD standing pose [m] (as flat_env_cfg)


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def feet_heading(feet_xy: torch.Tensor) -> torch.Tensor:
    """Heading of the stance from foot xy positions [N, 4, 2] in the order FL, FR, RL, RR.

    Mean of the unit front-minus-rear vector and the unit left-minus-right vector turned by -90 deg, so one
    lifted foot changes it little.
    """
    fwd = 0.5 * (feet_xy[:, 0] + feet_xy[:, 1]) - 0.5 * (feet_xy[:, 2] + feet_xy[:, 3])
    lat = 0.5 * (feet_xy[:, 0] + feet_xy[:, 2]) - 0.5 * (feet_xy[:, 1] + feet_xy[:, 3])
    lat_fwd = torch.stack((lat[:, 1], -lat[:, 0]), dim=1)
    v = fwd / fwd.norm(dim=1, keepdim=True).clamp_min(1e-6) + lat_fwd / lat_fwd.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.atan2(v[:, 1], v[:, 0])


class TiltCommand(CommandTerm):
    """Pose command [roll, pitch, yaw, height] with controller-like rate limits.

    Every resample draws a new target; the command moves toward it at the controller slew rates, so the policy
    sees the same ramps as on the robot. Target shares per resample: ``rel_zero_envs`` all zero (finger
    released), otherwise each axis is drawn uniformly from its range and set to 0 with ``axis_zero_prob``.
    The yaw reference (base heading) and the xy anchor are stored at every episode reset.
    """

    cfg: "TiltCommandCfg"

    def __init__(self, cfg: "TiltCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        self.cmd = torch.zeros(n, 4, device=dev)
        self.target = torch.zeros(n, 4, device=dev)
        self.yaw_ref = torch.zeros(n, device=dev)
        self.xy_ref = torch.zeros(n, 2, device=dev)
        self.feet_ids = None
        if cfg.feet_body_names:
            self.feet_ids, _ = self.robot.find_bodies(list(cfg.feet_body_names), preserve_order=True)
        r = cfg.ranges
        self._hi = torch.tensor([r.roll, r.pitch, r.yaw, r.height], device=dev)
        self._rate = torch.tensor(
            [r.roll / cfg.full_time_rp, r.pitch / cfg.full_time_rp, r.yaw / cfg.full_time_yaw,
             r.height / cfg.full_time_height],
            device=dev,
        ) / cfg.range_scale  # slew rates of the controller ranges
        for k in ("err_tilt", "err_yaw", "err_height"):
            self.metrics[k] = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        return "TiltCommand: [roll, pitch, yaw, height] body pose with controller slew rates"

    @property
    def command(self) -> torch.Tensor:
        return self.cmd

    # --- helpers used by the rewards -------------------------------------------------------------------
    def base_yaw(self) -> torch.Tensor:
        _, _, yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w.torch)
        return yaw

    def target_gravity_b(self) -> torch.Tensor:
        """Projected gravity of a body at the commanded roll / pitch (yaw does not change it)."""
        r, p = self.cmd[:, 0], self.cmd[:, 1]
        return torch.stack((torch.sin(p), -torch.cos(p) * torch.sin(r), -torch.cos(p) * torch.cos(r)), dim=1)

    def feet_yaw(self) -> torch.Tensor:
        """Heading of the feet (falls back to the episode-start heading when no feet are configured)."""
        if self.feet_ids is None:
            return self.yaw_ref
        return feet_heading(self.robot.data.body_pos_w.torch[:, self.feet_ids, :2])

    def yaw_error(self) -> torch.Tensor:
        """Body yaw relative to the feet minus the commanded yaw."""
        return _wrap(self.base_yaw() - self.feet_yaw() - self.cmd[:, 2])

    def height_error(self) -> torch.Tensor:
        z = self.robot.data.root_pos_w.torch[:, 2] - self._env.scene.env_origins[:, 2]
        return z - (STANDING_HEIGHT + self.cmd[:, 3])

    def tilt_error(self) -> torch.Tensor:
        g = self.robot.data.projected_gravity_b.torch
        cos = torch.clamp(torch.sum(g * self.target_gravity_b(), dim=1), -1.0, 1.0)
        return torch.acos(cos)

    # --- CommandTerm interface ---------------------------------------------------------------------------
    def _ids(self, env_ids) -> torch.Tensor:
        """env_ids as an index tensor (the managers pass None, a slice, a list or a tensor)."""
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids if isinstance(env_ids, slice) else slice(None)]
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        env_ids = self._ids(env_ids)
        self.cmd[env_ids] = 0.0
        self.yaw_ref[env_ids] = self.base_yaw()[env_ids]
        self.xy_ref[env_ids] = self.robot.data.root_pos_w.torch[env_ids, :2]
        return super().reset(env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = self._ids(env_ids)
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device
        t = (torch.rand(n, 4, device=dev) * 2.0 - 1.0) * self._hi
        t = torch.where(torch.rand(n, 4, device=dev) < self.cfg.axis_zero_prob, torch.zeros_like(t), t)
        zero = torch.rand(n, device=dev) < self.cfg.rel_zero_envs
        t[zero] = 0.0
        self.target[env_ids] = t

    def _update_command(self):
        step = self._rate * self._env.step_dt
        d = torch.clamp(self.target - self.cmd, -step, step)
        self.cmd += d

    def _update_metrics(self):
        dt = self._env.step_dt
        k = dt / max(self.cfg.resampling_time_range[1], dt)
        self.metrics["err_tilt"] += (self.tilt_error() - self.metrics["err_tilt"]) * k
        self.metrics["err_yaw"] += (torch.abs(self.yaw_error()) - self.metrics["err_yaw"]) * k
        self.metrics["err_height"] += (torch.abs(self.height_error()) - self.metrics["err_height"]) * k


@configclass
class TiltCommandCfg(CommandTermCfg):
    """Configuration of :class:`TiltCommand` (ranges in rad and m)."""

    class_type: type = TiltCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0, 4.0)
    range_scale: float = 1.1  # training range = controller range x this

    @configclass
    class Ranges:
        roll: float = math.radians(20.0) * 1.1
        pitch: float = math.radians(14.0) * 1.1
        yaw: float = math.radians(21.0) * 1.1
        height: float = 0.030 * 1.1

    ranges: Ranges = Ranges()
    full_time_rp: float = 0.125  # controller TILT_FULL [s]
    full_time_yaw: float = 0.3  # controller YAW_FULL [s]
    full_time_height: float = 0.3  # the controller slider has no rate limit; 0.3 s keeps the target reachable
    rel_zero_envs: float = 0.25
    axis_zero_prob: float = 0.3
    feet_body_names: list | None = None  # robot foot bodies FL, FR, RL, RR: yaw is measured against them


class TiltIKCommand(TiltCommand):
    """TY2: TiltCommand plus the joint angles the old IK tilt mode would send for the current command.

    The IK foot targets follow the command through the IK code's pose_follow filter; q_ref = default joint
    angles + IK(filtered feet) - IK(neutral feet), qd_ref its rate. Both are reset to the default pose.
    """

    cfg: "TiltIKCommandCfg"

    def __init__(self, cfg: "TiltIKCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.joint_ids, _ = self.robot.find_joints(list(cfg.joint_names), preserve_order=True)
        self._feet0 = ik_tilt_targets(torch.zeros(1, 4, device=dev))      # [1, 4, 3] mm
        self._q0 = ik_q(self._feet0)                                        # [1, 12]
        self.feet_f = self._feet0.repeat(n, 1, 1)
        self.q_ref = self.q_default().clone()
        self.qd_ref = torch.zeros_like(self.q_ref)
        self.metrics["err_ik"] = torch.zeros(n, device=dev)

    def q_default(self) -> torch.Tensor:
        return self.robot.data.default_joint_pos.torch[:, self.joint_ids]

    def ik_joint_error(self) -> torch.Tensor:
        """Mean |joint angle - IK reference| over the 12 joints [rad]."""
        return (self.robot.data.joint_pos.torch[:, self.joint_ids] - self.q_ref).abs().mean(dim=1)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = self._ids(env_ids)
        self.feet_f[ids] = self._feet0
        self.q_ref[ids] = self.q_default()[ids]
        self.qd_ref[ids] = 0.0
        return super().reset(env_ids)

    def _update_command(self):
        super()._update_command()
        dt = self._env.step_dt
        self.feet_f = ik_follow(self.feet_f, ik_tilt_targets(self.cmd), dt)
        q = self.q_default() + ik_q(self.feet_f) - self._q0
        self.qd_ref = (q - self.q_ref) / dt
        self.q_ref = q

    def _update_metrics(self):
        super()._update_metrics()
        dt = self._env.step_dt
        k = dt / max(self.cfg.resampling_time_range[1], dt)
        self.metrics["err_ik"] += (self.ik_joint_error() - self.metrics["err_ik"]) * k


@configclass
class TiltIKCommandCfg(TiltCommandCfg):
    """Configuration of :class:`TiltIKCommand` (TY2)."""

    class_type: type = TiltIKCommand
    joint_names: list | None = None  # the 12 actuated joints in the policy order (ACTUATED_JOINTS)


def _term(env: ManagerBasedRLEnv, command_name: str) -> TiltCommand:
    return env.command_manager.get_term(command_name)


# --- rewards ----------------------------------------------------------------------------------------------
def track_tilt_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """exp(-(angle between body and commanded up axis)^2 / std^2)."""
    return torch.exp(-torch.square(_term(env, command_name).tilt_error()) / std**2)


def track_tilt_yaw_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    return torch.exp(-torch.square(_term(env, command_name).yaw_error()) / std**2)


def track_tilt_height_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    return torch.exp(-torch.square(_term(env, command_name).height_error()) / std**2)


def track_ik_joints_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """TY2: exp(-mean over the 12 joints (q - q_ref)^2 / std^2), q_ref = old IK tilt joint angles."""
    term = _term(env, command_name)
    e = term.robot.data.joint_pos.torch[:, term.joint_ids] - term.q_ref
    return torch.exp(-torch.mean(torch.square(e), dim=1) / std**2)


def track_ik_joint_vel_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """TY2: exp(-mean (qd - qd_ref)^2 / std^2): move at the IK pose speed, no overshoot."""
    term = _term(env, command_name)
    e = term.robot.data.joint_vel.torch[:, term.joint_ids] - term.qd_ref
    return torch.exp(-torch.mean(torch.square(e), dim=1) / std**2)


def hold_xy_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Base origin stays over the stance point it had at the episode start (pose about the base origin)."""
    term = _term(env, command_name)
    d = term.robot.data.root_pos_w.torch[:, :2] - term.xy_ref
    return torch.exp(-torch.sum(torch.square(d), dim=1) / std**2)


def base_lin_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    v = env.scene[asset_cfg.name].data.root_lin_vel_b.torch[:, :2]
    return torch.sum(torch.square(v), dim=1)


def feet_off_ground_calm(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, vel_std: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Number of feet off the ground, weighted by how calm the base is: exp(-|v_xy|^2 / vel_std^2).

    A push that moves the base may be absorbed with a step (cost ~0 while the base moves); once the base is calm
    all four feet should be down again.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    air = (sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] <= 0.0).float().sum(dim=1)
    v = env.scene[asset_cfg.name].data.root_lin_vel_b.torch[:, :2]
    return air * torch.exp(-torch.sum(torch.square(v), dim=1) / vel_std**2)


# nominal footprint: contact-sphere centres relative to the base origin in the CAD standing pose [m]
# (hips at x +-0.1508, foot 27.5 mm behind the hip, leg planes at y +-0.1337), order FL, FR, RL, RR
STANCE_XY = ((0.1233, 0.1337), (0.1233, -0.1337), (-0.1783, 0.1337), (-0.1783, -0.1337))
FOOT_SPHERE_CENTER = (0.0265, 0.0, -0.0974)  # in the foot link frame (as rewards.py)


def stance_return_exp(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float) -> torch.Tensor:
    """exp(-mean over feet |foot xy - nominal footprint|^2 / std^2), feet relative to the base origin in the
    frame of the feet heading (feet_heading).

    Rotating the body (roll, pitch and yaw) about its origin with planted feet leaves this unchanged, so it does
    not fight the pose command; after a step it pulls the feet back to the standing footprint.
    (Before TY1 the base yaw frame was used, which penalized a commanded body yaw like displaced feet.)
    """
    asset = env.scene[asset_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    off = torch.tensor(FOOT_SPHERE_CENTER, device=env.device).expand(pos.shape)
    tip = pos + math_utils.quat_apply(quat.reshape(-1, 4), off.reshape(-1, 3)).reshape(pos.shape)
    rel = tip[:, :, :2] - asset.data.root_pos_w.torch[:, None, :2]
    h = feet_heading(tip[:, :, :2])
    c, s = torch.cos(h)[:, None], torch.sin(h)[:, None]
    rel_f = torch.stack((c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]), dim=-1)
    nom = torch.tensor(STANCE_XY, device=env.device)
    err = torch.sum(torch.square(rel_f - nom), dim=2).mean(dim=1)
    return torch.exp(-err / std**2)


# --- privileged observations (teacher actor / critic only) -------------------------------------------------
def feet_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    return (sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0).float()


def tilt_pose_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """[tilt angle error, yaw error, height error, xy offset] (state the policy only sees through the joints)."""
    term = _term(env, command_name)
    d = term.robot.data.root_pos_w.torch[:, :2] - term.xy_ref
    return torch.cat(
        (term.tilt_error().unsqueeze(1), term.yaw_error().unsqueeze(1), term.height_error().unsqueeze(1), d), dim=1
    )


def push_force_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 while a force pulse is acting (disturbances.impulse_push state), else 0."""
    st = env.__dict__.get("_cheondung_impulse")
    if st is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return st["active"].float().unsqueeze(1)
