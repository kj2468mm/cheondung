"""Reset term that keeps the parallelogram mimic joints consistent with the knee."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

LEGS = ("FL", "FR", "RL", "RR")
# mimic joint -> multiplier on the knee joint (must match the URDF <mimic> tags)
MIMIC = {"crank": 1.0, "rodBE": -1.0, "rodCF": 1.0, "foot": -1.0}


def reset_cheondung_joints(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    position_range: tuple[float, float],
    velocity_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Offset roll/hip/knee around the default pose and set the mimic joints to match the knee."""
    asset = env.scene[asset_cfg.name]
    # env_ids is a slice on the first reset
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    names = list(asset.joint_names)
    idx = {n: i for i, n in enumerate(names)}
    act = [idx[f"{g}_{j}_joint"] for g in LEGS for j in ("roll", "hip", "knee")]

    pos = asset.data.default_joint_pos.torch[env_ids].clone()
    vel = asset.data.default_joint_vel.torch[env_ids].clone()
    pos[:, act] += math_utils.sample_uniform(*position_range, (len(env_ids), len(act)), pos.device)
    vel[:, act] += math_utils.sample_uniform(*velocity_range, (len(env_ids), len(act)), vel.device)
    lim = asset.data.soft_joint_pos_limits.torch[env_ids]
    pos[:, act] = torch.max(torch.min(pos[:, act], lim[:, act, 1]), lim[:, act, 0])

    for g in LEGS:
        k = idx[f"{g}_knee_joint"]
        for name, mult in MIMIC.items():
            j = idx[f"{g}_{name}_joint"]
            pos[:, j] = mult * pos[:, k]
            vel[:, j] = mult * vel[:, k]

    asset.write_joint_position_to_sim_index(position=pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=vel, env_ids=env_ids)


def randomize_rotor_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale_range: tuple[float, float] = (0.75, 1.25),
    other_scale_range: tuple[float, float] | None = None,
):
    """Scale the reflected rotor inertia per env and motor, keeping the coupled hip / knee pair consistent.

    The knee motor sits on the hip axis, so its rotor inertia J_k loads the hip joint too (see actuators.py). With one
    factor per motor (s_h for the hip rotor, s_k for the knee rotor):
        hip armature = J_h_own * s_h + J_k * s_k,    knee armature = J_k * s_k
    and the actuator's rotor_coupling term gets J_k * s_k (set_knee_rotor_inertia). Use this instead of
    randomize_joint_parameters(armature...) when rotor_coupling is on: independent factors on the two joint armatures
    can leave the hip with almost no inertia of its own, where the explicit cross term stops converging.
    Other actuator groups (roll): armature * s, with s from other_scale_range when given (else scale_range).
    """
    asset = env.scene[asset_cfg.name]
    dev = asset.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None else torch.as_tensor(env_ids, device=dev)
    base = asset.data.default_joint_armature.torch
    all_j = torch.arange(base.shape[1], device=dev)
    lo, hi = scale_range
    for act in asset.actuators.values():
        j = all_j[act.joint_indices] if isinstance(act.joint_indices, slice) else torch.as_tensor(act.joint_indices, device=dev)
        b = base[ids][:, j]
        coupled = getattr(act, "_coupled", False)
        a_lo, a_hi = (lo, hi) if coupled or other_scale_range is None else other_scale_range
        s = a_lo + (a_hi - a_lo) * torch.rand(b.shape, device=dev)
        if coupled:
            h, k = act._hip_idx, act._knee_idx
            new = b.clone()
            new[:, k] = b[:, k] * s[:, k]
            new[:, h] = (b[:, h] - b[:, k]) * s[:, h] + new[:, k]
            act.set_knee_rotor_inertia(new[:, k], ids)
        else:
            new = b * s
        asset.write_joint_armature_to_sim_index(armature=new, joint_ids=j, env_ids=ids)
