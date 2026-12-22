"""Observation terms for Cheondung sim-to-real."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from ... import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def projected_gravity_biased(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), max_angle: float = 0.05
) -> torch.Tensor:
    """Projected gravity seen through an IMU with a constant mounting / calibration tilt.

    Per env a roll and a pitch offset ~ U(-max_angle, max_angle) [rad] is drawn at every episode start and
    held for the episode; the gravity vector is rotated by it (the real robot showed a 2..6 deg standing
    offset). Several observation groups may call this in one step: the offsets are drawn once per step.
    """
    g = mdp.projected_gravity(env, asset_cfg)
    n = g.shape[0]
    st = env.__dict__.get("_cheondung_gbias")
    if st is None or st["ang"].shape[0] != n:
        st = {
            "ang": (torch.rand(n, 2, device=g.device) * 2.0 - 1.0) * max_angle,
            "step": torch.full((n,), -1, dtype=torch.long, device=g.device),
        }
        env.__dict__["_cheondung_gbias"] = st
    new = (env.episode_length_buf == 0) & (st["step"] != env.common_step_counter)
    if new.any():
        k = int(new.sum())
        st["ang"][new] = (torch.rand(k, 2, device=g.device) * 2.0 - 1.0) * max_angle
        st["step"][new] = env.common_step_counter
    r, p = st["ang"][:, 0], st["ang"][:, 1]
    gx, gy, gz = g[:, 0], g[:, 1], g[:, 2]
    # rotate about x by r, then about y by p
    cr, sr = torch.cos(r), torch.sin(r)
    gy, gz = cr * gy - sr * gz, sr * gy + cr * gz
    cp, sp = torch.cos(p), torch.sin(p)
    gx, gz = cp * gx + sp * gz, -sp * gx + cp * gz
    return torch.stack((gx, gy, gz), dim=-1)


def joint_pos_rel_motor_side(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Joint positions relative to the default pose as the robot's motor-side encoders report them.

    Replaces mdp.joint_pos_rel in the actor groups. Each CheondungMotor maps the link angle to what its encoder
    sees (backlash gap: the motor sits at its target while the link hangs in the gap; homing offset), see
    CheondungMotor.observed_joint_pos. Joints of other actuator types are passed through unchanged.
    """
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch.clone()
    cache = env.__dict__.setdefault("_cheondung_act_ids", {})
    names = list(asset.joint_names)
    for key, act in asset.actuators.items():
        fn = getattr(act, "observed_joint_pos", None)
        if fn is None:
            continue
        ids = cache.get(key)
        if ids is None:
            ids = torch.tensor([names.index(nm) for nm in act._joint_names], dtype=torch.long, device=q.device)
            cache[key] = ids
        q[:, ids] = fn(q[:, ids])
    return (q - asset.data.default_joint_pos.torch)[:, asset_cfg.joint_ids]


def joint_vel_rel_motor_side(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Joint velocities as the robot's motor-side encoders report them (CheondungMotor.observed_joint_vel:
    inside the backlash gap the motor's speed, not the link's). Replaces mdp.joint_vel_rel in the actor groups;
    equals it for actuators without the option encoder_vel."""
    asset = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel.torch.clone()
    cache = env.__dict__.setdefault("_cheondung_act_ids", {})
    names = list(asset.joint_names)
    for key, act in asset.actuators.items():
        fn = getattr(act, "observed_joint_vel", None)
        if fn is None:
            continue
        ids = cache.get(key)
        if ids is None:
            ids = torch.tensor([names.index(nm) for nm in act._joint_names], dtype=torch.long, device=qd.device)
            cache[key] = ids
        qd[:, ids] = fn(qd[:, ids])
    return (qd - asset.data.default_joint_vel.torch)[:, asset_cfg.joint_ids]
