"""Terrain generator for Cheondung: flat, rough, slopes and stairs (slopes and stairs carry a light noise overlay).

Sizes are scaled to the robot (base origin 0.245 m above the ground, body 0.57 m long):
  * stairs: step height 2 -> 12 cm, tread 30 cm (Go2 config: 2.5 -> 12 cm)
    (step_width is 0.31 because the height-field code truncates 0.3 / 0.1 = 2.999.. to 2 cells)
  * slopes: 0 -> 0.35 rise/run (about 19 deg; TPU feet with mu >= 0.4 hold up to about 22 deg)
  * rough: bump amplitude 1 -> 4 cm, grows with difficulty (the stock random terrain ignores difficulty)
  * flat: 15 % of the tiles at every level, so the flat-ground gait is not forgotten
  * pillars (perceptive tasks, 2026-12-03): square pillar tops in a pit, see PillarsTerrainCfg
  * holes (camera stage, 2026-12-10): flat ground with round / square holes too deep to sense, see HolesTerrainCfg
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


def holes_terrain(difficulty: float, cfg: HolesTerrainCfg):
    """Flat ground with round and square holes around a free start platform (camera stage, KJ 2026-12-09).

    The tile is a grid of square cells. A cell is either solid or carries one hole (round or square) somewhere
    inside it, so two holes never merge and a rim of at least ``rim`` stays between neighbours. With difficulty the
    holes get larger (hole_size_range) and more cells carry one (hole_prob_range). The hole walls are vertical and
    go down to ``depth``, which is beyond what the depth cameras measure; a floor at that depth catches anything
    that falls in. Exact triangles (mesh terrain, no height-field quantization).
    """
    sx, sy = cfg.size
    cx, cy = 0.5 * sx, 0.5 * sy
    nx, ny = max(int(round(sx / cfg.cell)), 1), max(int(round(sy / cfg.cell)), 1)
    lx, ly = sx / nx, sy / ny
    size_hi = min(_lerp(cfg.hole_size_range, difficulty), min(lx, ly) - 2.0 * cfg.rim)
    size_lo = min(cfg.hole_size_range[0], size_hi)
    prob = _lerp(cfg.hole_prob_range, difficulty)
    n = cfg.segments
    ang = 2.0 * np.pi * np.arange(n) / n
    ca, sa = np.cos(ang), np.sin(ang)
    verts: list = []
    faces: list = []

    def add(points, tris):
        base = len(verts)
        verts.extend(points)
        faces.extend([(base + a, base + b, base + c) for a, b, c in tris])

    for i in range(nx):
        for j in range(ny):
            x0, y0, x1, y1 = i * lx, j * ly, (i + 1) * lx, (j + 1) * ly
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            free = max(abs(mx - cx), abs(my - cy)) < 0.5 * cfg.platform_width + 0.5 * max(lx, ly)
            edge = i < cfg.border_cells or j < cfg.border_cells or i >= nx - cfg.border_cells or j >= ny - cfg.border_cells
            if free or edge or np.random.uniform() >= prob:
                add([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)], [(0, 1, 2), (0, 2, 3)])
                continue
            w = np.random.uniform(size_lo, size_hi)
            hx = mx + np.random.uniform(-1.0, 1.0) * max(0.5 * (lx - w) - cfg.rim, 0.0)
            hy = my + np.random.uniform(-1.0, 1.0) * max(0.5 * (ly - w) - cfg.rim, 0.0)
            if np.random.uniform() < cfg.round_share:
                rad = np.full(n, 0.5 * w)
            else:
                rad = 0.5 * w / np.maximum(np.abs(ca), np.abs(sa))  # square, corners at 45 deg (segments % 8 == 0)
            with np.errstate(divide="ignore"):
                tx = np.where(ca > 1e-9, (x1 - hx) / ca, np.where(ca < -1e-9, (x0 - hx) / ca, np.inf))
                ty = np.where(sa > 1e-9, (y1 - hy) / sa, np.where(sa < -1e-9, (y0 - hy) / sa, np.inf))
            tout = np.minimum(tx, ty)
            inner = [(hx + rad[k] * ca[k], hy + rad[k] * sa[k]) for k in range(n)]
            outer = [(hx + tout[k] * ca[k], hy + tout[k] * sa[k]) for k in range(n)]
            # top ring between the hole edge and the cell edge: vertices [inner 0..n-1, outer n..2n-1]
            tris = []
            for k in range(n):
                k2 = (k + 1) % n
                tris += [(k, n + k, n + k2), (k, n + k2, k2)]
            pts = [(x, y, 0.0) for x, y in inner] + [(x, y, 0.0) for x, y in outer]
            # the ring's outer chords cut the cell corners off: one triangle per corner puts them back
            for qx, qy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                k = int(np.floor((np.arctan2(qy - hy, qx - hx) % (2.0 * np.pi)) / (2.0 * np.pi / n))) % n
                k2 = (k + 1) % n
                ax, ay = outer[k]
                bx, by = outer[k2]
                if abs((qx - ax) * (by - ay) - (qy - ay) * (bx - ax)) > 1e-10:
                    pts.append((qx, qy, 0.0))
                    tris.append((n + k, len(pts) - 1, n + k2))
            add(pts, tris)
            # vertical wall, facing the hole axis: vertices [top 0..n-1, bottom n..2n-1]
            wall = []
            for k in range(n):
                k2 = (k + 1) % n
                wall += [(k, k2, n + k2), (k, n + k2, n + k)]
            add([(x, y, 0.0) for x, y in inner] + [(x, y, -cfg.depth) for x, y in inner], wall)

    ground = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)
    floor = trimesh.creation.box(
        (sx, sy, 0.05), transform=trimesh.transformations.translation_matrix((cx, cy, -cfg.depth - 0.025))
    )
    return [ground, floor], np.array([cx, cy, 0.0])


@configclass
class HolesTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function: Callable = holes_terrain
    hole_size_range: tuple[float, float] = (0.06, 0.20)
    """Largest hole size [m] (diameter of a round hole, side of a square one) at difficulty 0 and 1; each hole
    draws its size between hole_size_range[0] and that value. The foot sphere is 25 mm across."""
    hole_prob_range: tuple[float, float] = (0.06, 0.35)
    """Share of the cells that carry a hole at difficulty 0 and 1."""
    round_share: float = 0.5
    """Share of round holes; the rest are square."""
    cell: float = 0.30
    """Cell side [m] (one hole per cell at most)."""
    rim: float = 0.04
    """Smallest ground strip between a hole and its cell edge [m] (neighbouring holes are 2 x rim apart or more)."""
    depth: float = 1.0
    """Hole depth [m]: beyond the range the cameras measure (D405 clipped at 1.0 m, base 0.245 m above ground)."""
    platform_width: float = 1.2
    """Side of the hole-free start area in the tile centre [m]."""
    border_cells: int = 1
    """Hole-free cells along the tile edge."""
    segments: int = 16
    """Corners of a hole outline (multiple of 8, so that a square hole gets exact corners)."""
