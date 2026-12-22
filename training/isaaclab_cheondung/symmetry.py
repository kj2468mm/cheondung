# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry of the Cheondung observation and action space (for the rsl_rl symmetry extension).

The robot is mirrored about its x-z plane: FL <-> FR and RL <-> RR. All roll joints turn about +x and all hip / knee
joints about +y on both sides (cheondung.urdf), and the default pose is all zeros, so the mirror image of a joint
vector is the leg swap with the roll joints negated. Each transform is a column permutation and a sign per column:
``out[:, i] = sign[i] * x[:, perm[i]]``.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]

# joint order of the actions and of the joint observation terms (preserve_order=True in the env cfg)
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("roll", "hip", "knee")
_LEG_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
_NEGATED_JOINTS = ("roll",)

# mirror signs of the 3-vector terms: polar vectors flip y, axial vectors flip x and z
_VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),  # (vx, vy, yaw rate)
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
# height scan: GridPatternCfg(resolution=0.1, size=[1.0, 0.6]), ordering "xy" -> (7 rows in y, 11 columns in x)
_HEIGHT_SCAN_SHAPE = (7, 11)


def _joint_permutation() -> tuple[list[int], list[float]]:
    """Source joint index and sign of each joint for the left-right mirror."""
    names = [f"{leg}_{joint}" for leg in LEGS for joint in JOINTS]
    perm = [names.index(f"{_LEG_SWAP[leg]}_{joint}") for leg in LEGS for joint in JOINTS]
    sign = [-1.0 if joint in _NEGATED_JOINTS else 1.0 for _ in LEGS for joint in JOINTS]
    return perm, sign


def _frame_symmetry(term: str) -> tuple[list[int], list[float]]:
    """Permutation and signs of one frame (no history) of an observation term."""
    if term in _VECTOR_SIGNS:
        return [0, 1, 2], list(_VECTOR_SIGNS[term])
    if term in _JOINT_TERMS:
        return _joint_permutation()
    if term == "height_scan":
        rows, cols = _HEIGHT_SCAN_SHAPE
        perm = torch.arange(rows * cols).view(rows, cols).flip(dims=[0]).flatten().tolist()
        return perm, [1.0] * (rows * cols)
    raise ValueError(f"No left-right symmetry defined for the observation term '{term}'.")


@functools.cache
def _group_symmetry(terms: tuple[tuple[str, int], ...], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Permutation and signs of a concatenated observation group; ``terms`` = (name, flattened size) in order.

    A term with history is stored as (history, frame) flattened, oldest frame first, so the frame transform is
    repeated for every history step.
    """
    perm: list[int] = []
    sign: list[float] = []
    for name, size in terms:
        frame_perm, frame_sign = _frame_symmetry(name)
        frame = len(frame_perm)
        if size % frame != 0:
            raise ValueError(f"Observation term '{name}' has size {size}, not a multiple of its frame size {frame}.")
        for _ in range(size // frame):
            start = len(perm)
            perm.extend(start + i for i in frame_perm)
            sign.extend(frame_sign)
    return torch.tensor(perm, dtype=torch.long, device=device), torch.tensor(sign, device=device)


def _group_terms(env: ManagerBasedRLEnv, group: str) -> tuple[tuple[str, int], ...]:
    """(term name, flattened size) of each term of an observation group, in the concatenation order."""
    manager = env.observation_manager
    names = manager.active_terms[group]
    dims = manager.group_obs_term_dim[group]
    return tuple((name, math.prod(dim)) for name, dim in zip(names, dims))


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """Left-right mirror image of an action (or joint) tensor of shape (N, 12)."""
    perm, sign = _joint_permutation()
    perm_t = torch.tensor(perm, dtype=torch.long, device=actions.device)
    sign_t = torch.tensor(sign, device=actions.device, dtype=actions.dtype)
    return actions[:, perm_t] * sign_t


def mirror_group_obs(env: ManagerBasedRLEnv, group: str, obs: torch.Tensor) -> torch.Tensor:
    """Left-right mirror image of a concatenated observation group tensor of shape (N, D)."""
    perm, sign = _group_symmetry(_group_terms(env, group), str(obs.device))
    if perm.numel() != obs.shape[1]:
        raise ValueError(f"Observation group '{group}' has {obs.shape[1]} columns, symmetry covers {perm.numel()}.")
    return obs[:, perm] * sign.to(obs.dtype)


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Augment observations and actions with their left-right mirror image.

    The returned batches have twice the input batch size: the original samples first, then the mirrored samples.

    Args:
        env: The environment instance (wrapped or not).
        obs: The observation tensor dictionary (all groups are mirrored). Defaults to None.
        actions: The actions tensor. Defaults to None.

    Returns:
        Augmented observations and actions, or None where the respective input was None.
    """
    if obs is None and actions is None:
        return None, None
    base_env = env.unwrapped

    obs_aug = None
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            obs_aug[group][batch_size:] = mirror_group_obs(base_env, group, obs[group])

    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, mirror_actions(actions)], dim=0)

    return obs_aug, actions_aug
