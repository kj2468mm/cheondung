"""Terrain generator for Cheondung: flat, rough, slopes and stairs (slopes and stairs carry a light noise overlay).

Sizes are scaled to the robot (base origin 0.245 m above the ground, body 0.57 m long):
  * stairs: step height 2 -> 12 cm, tread 30 cm (Go2 config: 2.5 -> 12 cm)
    (step_width is 0.31 because the height-field code truncates 0.3 / 0.1 = 2.999.. to 2 cells)
  * slopes: 0 -> 0.35 rise/run (about 19 deg; TPU feet with mu >= 0.4 hold up to about 22 deg)
  * rough: bump amplitude 1 -> 4 cm, grows with difficulty (the stock random terrain ignores difficulty)
  * flat: 15 % of the tiles at every level, so the flat-ground gait is not forgotten
  * pillars (perceptive tasks, 2026-12-03): square pillar tops in a pit, see PillarsTerrainCfg
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import trimesh

import isaaclab.terrains as terrain_gen
from isaaclab.terrains.height_field.hf_terrains import (
    _terrain_origin,
    pyramid_sloped_terrain,
    pyramid_stairs_terrain,
    random_uniform_terrain,
)
from isaaclab.terrains.height_field.hf_terrains_cfg import (
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfRandomUniformTerrainCfg,
)
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


def _lerp(r: tuple[float, float], difficulty: float) -> float:
    return r[0] + difficulty * (r[1] - r[0])


def _overlay_noise(hf: np.ndarray, difficulty: float, cfg) -> np.ndarray:
    """Add uniform per-cell noise of +-amp, amp interpolated from ``cfg.overlay_noise`` [m].

    With probability ``cfg.clean_prob`` the tile stays clean (sharp stair edges, smooth slopes):
    real stairs and ramps are mostly clean, and on a smooth slope only friction holds the feet.
    """
    if np.random.rand() < cfg.clean_prob:
        return hf
    amp = int(round(_lerp(cfg.overlay_noise, difficulty) / cfg.vertical_scale))
    if amp <= 0:
        return hf
    noise = np.random.randint(-amp, amp + 1, size=hf.shape)
    return (hf.astype(np.int32) + noise).astype(np.int16)


def _center_origin(hf: np.ndarray, cfg) -> np.ndarray:
    """Spawn origin at the tile center, on top of the highest cell of a 0.5 m patch (never inside a bump)."""
    cx, cy = hf.shape[0] // 2, hf.shape[1] // 2
    r = max(1, int(0.25 / cfg.horizontal_scale))
    return _terrain_origin(hf, cfg, int(hf[cx - r : cx + r + 1, cy - r : cy + r + 1].max()))


@height_field_to_mesh
def _noisy_pyramid_stairs_mesh(difficulty: float, cfg: NoisyPyramidStairsTerrainCfg):
    """Stock pyramid stairs + noise overlay (height field -> mesh)."""
    hf, _ = pyramid_stairs_terrain.__wrapped__(difficulty, cfg)
    hf = _overlay_noise(hf, difficulty, cfg)
    return hf, _center_origin(hf, cfg)


def noisy_pyramid_stairs_terrain(difficulty: float, cfg: NoisyPyramidStairsTerrainCfg):
    """Stairs with true vertical risers from 3 cm up.

    The mesh conversion only makes a face vertical when rise / cell > slope_threshold. With the generator-wide
    0.75 (kept for the slopes) a 4.5 cm step over a 10 cm cell (0.45) would become a short ramp, so the
    stairs use their own, lower threshold. Noise steps (<= 2 cm between cells, 0.2) stay sloped.
    """
    sub = copy.copy(cfg)
    sub.slope_threshold = cfg.riser_slope_threshold
    return _noisy_pyramid_stairs_mesh(difficulty, sub)


@height_field_to_mesh
def noisy_pyramid_sloped_terrain(difficulty: float, cfg: NoisyPyramidSlopedTerrainCfg):
    """Stock pyramid slope + noise overlay."""
    hf, _ = pyramid_sloped_terrain.__wrapped__(difficulty, cfg)
    hf = _overlay_noise(hf, difficulty, cfg)
    return hf, _center_origin(hf, cfg)


@height_field_to_mesh
def scaled_random_uniform_terrain(difficulty: float, cfg: ScaledRandomUniformTerrainCfg):
    """Stock random uniform terrain whose height range grows with difficulty."""
    sub = copy.copy(cfg)
    amp = max(_lerp(cfg.amplitude_range, difficulty), cfg.noise_step)
    sub.noise_range = (0.0, amp)
    hf, _ = random_uniform_terrain.__wrapped__(difficulty, sub)
    return hf, _center_origin(hf, cfg)


@configclass
class NoisyPyramidStairsTerrainCfg(HfPyramidStairsTerrainCfg):
    function: Callable = noisy_pyramid_stairs_terrain
    overlay_noise: tuple[float, float] = (0.005, 0.01)
    """Noise amplitude [m] at difficulty 0 and 1 (uniform +-amp per height-field cell)."""
    riser_slope_threshold: float = 0.3
    """Rise per cell / cell size above which the mesh face is made vertical (3 cm risers and up)."""
    clean_prob: float = 0.5
    """Probability that a tile gets no noise overlay."""


@configclass
class NoisyPyramidSlopedTerrainCfg(HfPyramidSlopedTerrainCfg):
    function: Callable = noisy_pyramid_sloped_terrain
    overlay_noise: tuple[float, float] = (0.005, 0.015)
    """Noise amplitude [m] at difficulty 0 and 1 (uniform +-amp per height-field cell)."""
    clean_prob: float = 0.5
    """Probability that a tile gets no noise overlay."""


@configclass
class ScaledRandomUniformTerrainCfg(HfRandomUniformTerrainCfg):
    function: Callable = scaled_random_uniform_terrain
    amplitude_range: tuple[float, float] = (0.01, 0.04)
    """Height range [m] of the bumps at difficulty 0 and 1."""


def make_terrains_cfg(
    step_max: float,
    slope_max: float,
    rough_max: float,
    boxes_max: float,
    clean_prob: float,
) -> terrain_gen.TerrainGeneratorCfg:
    """Terrain generator; only the hardest-level sizes and the clean-tile share differ between presets."""
    tread = 0.31  # int(0.31 / 0.1) = 3 cells = 0.30 m (0.3 / 0.1 truncates to 2 cells = 0.20 m)
    return terrain_gen.TerrainGeneratorCfg(
        size=(6.0, 6.0),  # Go2 uses 8 m; Cheondung is slower (curriculum moves up after size/2 = 3 m)
        border_width=20.0,
        num_rows=10,  # difficulty levels
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
            "rough": ScaledRandomUniformTerrainCfg(
                proportion=0.20,
                noise_range=(0.0, rough_max),
                noise_step=0.005,
                border_width=0.25,
                amplitude_range=(0.01, rough_max),
            ),
            # spawn at the bottom platform -> walks up
            "slope_up": NoisyPyramidSlopedTerrainCfg(
                proportion=0.125,
                slope_range=(0.0, slope_max),
                platform_width=2.0,
                border_width=0.25,
                inverted=True,
                clean_prob=clean_prob,
            ),
            # spawn on the top platform -> walks down
            "slope_down": NoisyPyramidSlopedTerrainCfg(
                proportion=0.125,
                slope_range=(0.0, slope_max),
                platform_width=2.0,
                border_width=0.25,
                inverted=False,
                clean_prob=clean_prob,
            ),
            "stairs_up": NoisyPyramidStairsTerrainCfg(
                proportion=0.15,
                step_height_range=(0.02, step_max),
                step_width=tread,
                platform_width=2.0,
                border_width=0.25,
                inverted=True,
                clean_prob=clean_prob,
            ),
            "stairs_down": NoisyPyramidStairsTerrainCfg(
                proportion=0.15,
                step_height_range=(0.02, step_max),
                step_width=tread,
                platform_width=2.0,
                border_width=0.25,
                inverted=False,
                clean_prob=clean_prob,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.10, grid_width=0.45, grid_height_range=(0.02, boxes_max), platform_width=2.0
            ),
        },
    )


# BASIC (stages 1-2): stairs up to 12 cm, slopes up to 19 deg (0.35), bumps 4 cm, blocks 8 cm, half the
# stair/slope tiles clean
CHEONDUNG_TERRAINS_BASIC_CFG = make_terrains_cfg(
    step_max=0.12, slope_max=0.35, rough_max=0.04, boxes_max=0.08, clean_prob=0.5
)
# ADVANCED (after BASIC): stairs up to 15 cm, slopes up to 25 deg (0.47), bumps 5 cm, blocks 10 cm,
# 30 % clean (more noisy tiles)
CHEONDUNG_TERRAINS_ADVANCED_CFG = make_terrains_cfg(
    step_max=0.15, slope_max=0.47, rough_max=0.05, boxes_max=0.10, clean_prob=0.3
)
CHEONDUNG_TERRAINS_CFG = CHEONDUNG_TERRAINS_BASIC_CFG


def pillars_terrain(difficulty: float, cfg: PillarsTerrainCfg):
    """Square pillars standing in a pit around a central start platform (perceptive tasks, KJ 2026-12-03).

    Exact boxes (mesh terrain, no height-field quantization). With difficulty the pillar top shrinks
    (top_range[1] -> top_range[0]), the gap grows (gap_range) and the top heights scatter more (+-height_jitter
    around the platform level). A missed step drops the foot into the pit (pit_depth below the platform).
    """
    top = cfg.top_range[1] - difficulty * (cfg.top_range[1] - cfg.top_range[0])
    gap = _lerp(cfg.gap_range, difficulty)
    jit = _lerp(cfg.height_jitter_range, difficulty)
    sx, sy = cfg.size
    cx, cy = 0.5 * sx, 0.5 * sy
    d = _lerp(cfg.pit_depth_range, difficulty) if cfg.pit_depth_range is not None else cfg.pit_depth
    meshes = []

    def box(ex, ey, ez, x, y, z):
        return trimesh.creation.box((ex, ey, ez), transform=trimesh.transformations.translation_matrix((x, y, z)))

    meshes.append(box(sx, sy, 0.05, cx, cy, -d - 0.025))  # pit floor
    pw = cfg.platform_width
    meshes.append(box(pw, pw, d, cx, cy, -0.5 * d))  # start platform, top at 0
    pitch = top + gap
    k = int((0.5 * min(sx, sy) - cfg.border - 0.5 * top) / pitch)
    keep = 0.5 * pw + gap + 0.5 * top  # pillar centres at least one gap away from the platform edge
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            x, y = cx + i * pitch, cy + j * pitch
            if max(abs(x - cx), abs(y - cy)) < keep:
                continue
            h = d + np.random.uniform(-jit, jit)
            meshes.append(box(top, top, h, x, y, -d + 0.5 * h))
    return meshes, np.array([cx, cy, 0.0])


@configclass
class PillarsTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function: Callable = pillars_terrain
    top_range: tuple[float, float] = (0.12, 0.32)
    """Pillar top side [m] at difficulty 1 and 0 (the top shrinks with difficulty)."""
    gap_range: tuple[float, float] = (0.06, 0.20)
    """Free gap between neighbouring pillars [m] at difficulty 0 and 1."""
    height_jitter_range: tuple[float, float] = (0.0, 0.08)
    """Pillar top height scatter +-[m] around the platform level at difficulty 0 and 1."""
    pit_depth: float = 0.40
    """Pit floor below the platform [m] (deeper than the base height: a missed step is a fall)."""
    pit_depth_range: tuple[float, float] | None = None
    """Perc1c: pit depth [m] at difficulty 0 and 1 (overrides pit_depth). A shallow pit at low levels lets a robot
    step out of a missed gap and keep learning, instead of every miss ending the episode."""
    platform_width: float = 1.2
    """Side of the start platform [m]."""
    border: float = 0.15
    """Free margin at the tile edge [m]."""
