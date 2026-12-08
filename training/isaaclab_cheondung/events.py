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
