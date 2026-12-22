"""Velocity command for Cheondung with dedicated shares of turn-in-place and sideways commands."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class CheondungVelocityCommand(UniformVelocityCommand):
    """Uniform SE(2) velocity command plus pure yaw-rate commands for a fraction of the envs.

    Turn envs get vx = vy = 0 and |wz| sampled from ``turn_rate_range`` with a random sign.
    Side envs (drawn from the remaining envs) get vx from ``side_vx_range``, |vy| from ``side_speed_range``
    with a random sign and wz = 0. Back envs get vx = -U(back_speed_range), vy from ``back_vy_range`` and wz = 0.
    Turn, side and back envs are never heading or standing envs.
    With ``fast_vx_max`` > 0, the other envs whose terrain tile type is in ``fast_terrain_types`` draw vx from
    (-fast_back_max, fast_vx_max) instead (fast_back_max defaults to -ranges.lin_vel_x[0]) and their backward
    commands go up to fast_back_max, so high speeds are practiced only where they can be tracked (the terrain
    curriculum compares travelled and commanded distance).
    """

    cfg: "CheondungVelocityCommandCfg"

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if (
            self.cfg.rel_turn_envs <= 0.0
            and self.cfg.rel_side_envs <= 0.0
            and self.cfg.rel_back_envs <= 0.0
            and self.cfg.fast_vx_max <= 0.0
        ):
            return
        cmd = self.vel_command_b[env_ids]
        n = cmd.shape[0]
        dev = self.device
        u = torch.rand(n, device=dev)
        turn = u < self.cfg.rel_turn_envs
        # optional per tile type factor on the side / back shares (more forward practice where it matters)
        f = torch.ones(n, device=dev)
        if self.cfg.special_terrain_scale:
            names = self._col_names()
            if names is not None:
                col_f = torch.tensor([self.cfg.special_terrain_scale.get(nm, 1.0) for nm in names], device=dev)
                f = col_f[self._env.scene.terrain.terrain_types[env_ids]]
        c1 = self.cfg.rel_turn_envs
        c2 = c1 + self.cfg.rel_side_envs * f
        c3 = c2 + self.cfg.rel_back_envs * f
        side = (u >= c1) & (u < c2)
        back = (u >= c2) & (u < c3)
        # fast forward commands on easy tiles
        fast = self._on_fast_tiles(env_ids)
        back_hi = torch.full((n,), self.cfg.back_speed_range[1], device=dev)
        if fast is not None:
            lo = -self.cfg.fast_back_max if self.cfg.fast_back_max > 0.0 else self.cfg.ranges.lin_vel_x[0]
            hi = torch.full((n,), self.cfg.fast_vx_max, device=dev)
            if self.cfg.fast_slow_share > 0.0:
                # Flat3: part of the fast-tile envs keeps the old forward range, so slow walking stays practiced
                slow = torch.rand(n, device=dev) < self.cfg.fast_slow_share
                hi = torch.where(slow, hi.clamp(max=self.cfg.fast_slow_max), hi)
            vx_fast = lo + (hi - lo) * torch.rand(n, device=dev)
            cmd[:, 0] = torch.where(fast, vx_fast, cmd[:, 0])
            if self.cfg.fast_back_max > 0.0:
                back_hi = torch.where(fast, torch.full_like(back_hi, self.cfg.fast_back_max), back_hi)
        sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        # turn in place
        lo, hi = self.cfg.turn_rate_range
        rate = lo + (hi - lo) * torch.rand(n, device=dev)
        cmd[:, :2] = torch.where(turn.unsqueeze(1), torch.zeros_like(cmd[:, :2]), cmd[:, :2])
        cmd[:, 2] = torch.where(turn, sign * rate, cmd[:, 2])
        # sideways
        lo, hi = self.cfg.side_speed_range
        vy = sign * (lo + (hi - lo) * torch.rand(n, device=dev))
        vlo, vhi = self.cfg.side_vx_range
        vx = vlo + (vhi - vlo) * torch.rand(n, device=dev)
        cmd[:, 0] = torch.where(side, vx, cmd[:, 0])
        cmd[:, 1] = torch.where(side, vy, cmd[:, 1])
        cmd[:, 2] = torch.where(side, torch.zeros_like(cmd[:, 2]), cmd[:, 2])
        # backward
        lo = self.cfg.back_speed_range[0]
        vx_b = -(lo + (back_hi - lo) * torch.rand(n, device=dev))
        ylo, yhi = self.cfg.back_vy_range
        vy_b = ylo + (yhi - ylo) * torch.rand(n, device=dev)
        cmd[:, 0] = torch.where(back, vx_b, cmd[:, 0])
        cmd[:, 1] = torch.where(back, vy_b, cmd[:, 1])
        cmd[:, 2] = torch.where(back, torch.zeros_like(cmd[:, 2]), cmd[:, 2])
        self.vel_command_b[env_ids] = cmd
        special = turn | side | back
        self.is_heading_env[env_ids] = self.is_heading_env[env_ids] & ~special
        self.is_standing_env[env_ids] = self.is_standing_env[env_ids] & ~special

    def _col_names(self) -> list[str] | None:
        """Tile type name of every terrain column (None without a terrain generator)."""
        if getattr(self, "_col_name_list", None) is None:
            terrain = self._env.scene.terrain
            gen = getattr(terrain.cfg, "terrain_generator", None)
            if gen is None or getattr(terrain, "terrain_types", None) is None:
                return None
            keys = list(gen.sub_terrains.keys())
            props = torch.tensor([c.proportion for c in gen.sub_terrains.values()], dtype=torch.float64)
            cum = torch.cumsum(props / props.sum(), dim=0)
            self._col_name_list = [keys[int(torch.nonzero(j / gen.num_cols + 0.001 < cum)[0])] for j in range(gen.num_cols)]
        return self._col_name_list

    def _on_fast_tiles(self, env_ids: Sequence[int]) -> torch.Tensor | None:
        """Mask of the envs whose terrain tile type is in ``fast_terrain_types`` (None if not used)."""
        if self.cfg.fast_vx_max <= 0.0:
            return None
        names = self._col_names()
        if names is None:
            return None
        if getattr(self, "_fast_col_mask", None) is None:
            self._fast_col_mask = torch.tensor([nm in self.cfg.fast_terrain_types for nm in names], device=self.device)
        return self._fast_col_mask[self._env.scene.terrain.terrain_types[env_ids]]


@configclass
class CheondungVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`CheondungVelocityCommand`."""

    class_type: type = CheondungVelocityCommand
    rel_turn_envs: float = 0.0
    """Probability (per resample) of a pure turn-in-place command."""
    turn_rate_range: tuple[float, float] = (0.3, 0.8)
    """Magnitude range of the yaw rate for turn-in-place commands [rad/s]."""
    rel_side_envs: float = 0.0
    """Probability (per resample) of a sideways command."""
    side_speed_range: tuple[float, float] = (0.15, 0.6)
    """Magnitude range of vy for sideways commands [m/s]."""
    side_vx_range: tuple[float, float] = (-0.1, 0.1)
    """Range of vx for sideways commands [m/s]."""
    rel_back_envs: float = 0.0
    """Probability (per resample) of a backward command."""
    back_speed_range: tuple[float, float] = (0.15, 0.5)
    """Magnitude range of vx for backward commands [m/s]."""
    back_vy_range: tuple[float, float] = (-0.1, 0.1)
    """Range of vy for backward commands [m/s]."""
    fast_vx_max: float = 0.0
    """Upper vx limit on the tile types in ``fast_terrain_types`` (0 = off) [m/s]."""
    fast_slow_share: float = 0.0
    """Share of the fast-tile envs whose vx is drawn only up to ``fast_slow_max`` (0 = off)."""
    fast_slow_max: float = 1.0
    """Upper vx limit of that share [m/s]."""
    fast_back_max: float = 0.0
    """Backward speed limit on those tiles (0 = -ranges.lin_vel_x[0]) [m/s]."""
    fast_terrain_types: tuple[str, ...] = ("flat", "rough")
    """Terrain tile types that get the higher vx limit."""
    special_terrain_scale: dict = {}
    """Tile type -> factor on rel_side_envs and rel_back_envs there (missing types: 1.0)."""
