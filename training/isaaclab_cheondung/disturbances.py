"""External disturbances for Cheondung: short force pulses at random points and a push curriculum."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _uniform(lo: float, hi: float, n: int, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, device=device)


def _impulse_state(env: ManagerBasedRLEnv, interval_range: tuple[float, float]) -> dict:
    st = env.__dict__.get("_cheondung_impulse")
    if st is None:
        n, dev = env.num_envs, env.device
        st = {
            "countdown": _uniform(interval_range[0], interval_range[1], n, dev),
            "remaining": torch.zeros(n, device=dev),
            "active": torch.zeros(n, dtype=torch.bool, device=dev),
        }
        env.__dict__["_cheondung_impulse"] = st
    return st


def _write_force(asset, body_ids, env_ids: torch.Tensor, forces: torch.Tensor, positions: torch.Tensor):
    asset.permanent_wrench_composer.set_forces_and_torques_index(
        forces=forces,
        torques=torch.zeros_like(forces),
        positions=positions,
        body_ids=body_ids,
        env_ids=env_ids,
        is_global=False,
    )


def impulse_push(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    force_xy: float,
    force_z: float,
    scale: float,
    duration_range: tuple[float, float],
    interval_range: tuple[float, float],
    pos_range: dict[str, tuple[float, float]],
):
    """Force pulses on one body: random direction, magnitude, duration and application point.

    Register with ``mode="interval"`` and ``interval_range_s=(0.0, 0.0)`` so it runs every policy step;
    per-env timers live in ``env._cheondung_impulse``. Pair with :func:`impulse_push_reset` (mode "reset").

    * horizontal force: direction uniform in the body xy plane, magnitude U(0, force_xy * scale)
    * vertical force: U(-force_z * scale, force_z * scale)
    * application point: uniform in ``pos_range`` (body link frame), converted to an offset from the CoM
    * duration U(duration_range), next pulse after U(interval_range) seconds
    * ``scale`` in [0, 1] is set by the curriculum; scale = 0 disables new pulses
    """
    st = _impulse_state(env, interval_range)
    n_all, dev, dt = env.num_envs, env.device, env.step_dt
    st["countdown"] -= dt
    st["remaining"] -= dt
    end = st["active"] & (st["remaining"] <= 0.0)
    due = st["countdown"] <= 0.0
    st["countdown"] = torch.where(due, _uniform(interval_range[0], interval_range[1], n_all, dev), st["countdown"])
    start = due & (scale > 0.0)
    changed = end | start
    if not bool(changed.any()):
        return
    ids = changed.nonzero(as_tuple=False).squeeze(-1)
    n = ids.numel()
    s = start[ids]

    asset = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    b = 0 if isinstance(body_ids, slice) else body_ids[0]

    # force in the body frame
    ang = _uniform(0.0, 2.0 * math.pi, n, dev)
    mag = _uniform(0.0, force_xy * scale, n, dev)
    fz = _uniform(-force_z * scale, force_z * scale, n, dev)
    force = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang), fz], dim=1)
    force = torch.where(s.unsqueeze(1), force, torch.zeros_like(force))

    # application point: link frame -> offset from the CoM (body frame)
    p = torch.stack([_uniform(*pos_range[k], n, dev) for k in ("x", "y", "z")], dim=1)
    pos = p - asset.data.body_com_pos_b.torch[ids, b]

    _write_force(asset, body_ids, ids, force.unsqueeze(1), pos.unsqueeze(1))
    st["active"][ids] = s
    st["remaining"][ids] = torch.where(
        s, _uniform(duration_range[0], duration_range[1], n, dev), torch.zeros(n, device=dev)
    )


def impulse_push_reset(
    env: ManagerBasedRLEnv,
    env_ids,
    asset_cfg: SceneEntityCfg,
    interval_range: tuple[float, float],
):
    """Clear any running pulse and restart the timer for the reset envs (mode "reset")."""
    st = _impulse_state(env, interval_range)
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids if isinstance(env_ids, slice) else slice(None)]
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    st["countdown"][env_ids] = _uniform(interval_range[0], interval_range[1], n, env.device)
    st["remaining"][env_ids] = 0.0
    st["active"][env_ids] = False
    asset = env.scene[asset_cfg.name]
    nb = asset.num_bodies if isinstance(asset_cfg.body_ids, slice) else len(asset_cfg.body_ids)
    zeros = torch.zeros(n, nb, 3, device=env.device)
    _write_force(asset, asset_cfg.body_ids, env_ids, zeros, zeros.clone())


def push_curriculum(
    env: ManagerBasedRLEnv,
    env_ids,
    impulse_term: str = "impulse_push",
    push_term: str = "push_robot",
    termination_term: str = "base_contact",
    step: float = 0.05,
    fall_low: float = 0.05,
    fall_high: float = 0.15,
    window: int = 4096,
    push_vel: tuple[float, float] = (0.5, 1.0),
    push_ang_max: float = 0.5,
    max_scale: float = 1.0,
    init_scale: float = 0.0,
) -> dict[str, float]:
    """Raise the disturbance scale while falls are rare, lower it when they are frequent.

    Every ``window`` resets the fall rate (share of resets caused by ``termination_term``) is checked:
    below ``fall_low`` -> scale += step, above ``fall_high`` -> scale -= step, scale in [0, max_scale].
    The scale drives the impulse force magnitude and the velocity push range
    (linear push_vel[0] -> push_vel[1] m/s, angular 0 -> push_ang_max rad/s).
    ``init_scale`` is the starting scale (the curriculum state is not saved in checkpoints, so a resumed
    run starts here).
    """
    st = env.__dict__.setdefault(
        "_cheondung_push_curriculum", {"scale": min(init_scale, max_scale), "falls": 0, "resets": 0, "fall_rate": 0.0}
    )
    if env.common_step_counter > 0 and env_ids is not None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        st["falls"] += int(env.termination_manager.get_term(termination_term)[env_ids].sum().item())
        st["resets"] += int(len(env_ids))
        if st["resets"] >= window:
            st["fall_rate"] = st["falls"] / st["resets"]
            if st["fall_rate"] < fall_low:
                st["scale"] = min(max_scale, st["scale"] + step)
            elif st["fall_rate"] > fall_high:
                st["scale"] = max(0.0, st["scale"] - step)
            st["falls"], st["resets"] = 0, 0

    s = st["scale"]
    terms = [name for names in env.event_manager.active_terms.values() for name in names]
    if impulse_term in terms:
        cfg = env.event_manager.get_term_cfg(impulse_term)
        cfg.params["scale"] = s
        env.event_manager.set_term_cfg(impulse_term, cfg)
    if push_term in terms:
        v = push_vel[0] + (push_vel[1] - push_vel[0]) * s
        a = push_ang_max * s
        cfg = env.event_manager.get_term_cfg(push_term)
        cfg.params["velocity_range"] = {
            "x": (-v, v),
            "y": (-v, v),
            "roll": (-a, a),
            "pitch": (-a, a),
            "yaw": (-a, a),
        }
        env.event_manager.set_term_cfg(push_term, cfg)
    return {"scale": s, "fall_rate": st["fall_rate"]}
