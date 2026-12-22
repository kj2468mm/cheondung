"""Terrain curriculum based on command-tracking progress (works with frequent command resampling).

The stock ``terrain_levels_vel`` compares the straight-line distance from the spawn point with
|last command| x episode length. With commands resampled every 4..8 s the robot changes direction
2-5 times per episode, so even a perfect walker ends up much closer to its spawn point than that, and
gets demoted almost every episode. Here the robot is judged by how much of the commanded travel it
actually achieved, integrated over the whole episode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _progress_state(env: ManagerBasedRLEnv) -> dict:
    st = env.__dict__.get("_cheondung_progress")
    if st is None:
        st = {
            "cmd": torch.zeros(env.num_envs, device=env.device),  # commanded travel [m]
            "act": torch.zeros(env.num_envs, device=env.device),  # achieved travel along the command [m]
            "climb": torch.zeros(env.num_envs, device=env.device),  # highest ground under the base above the origin [m]
            "fwd": torch.zeros(env.num_envs, device=env.device),  # commanded forward travel (vx > 0 part) [m]
        }
        env.__dict__["_cheondung_progress"] = st
    return st


def track_command_progress(
    env: ManagerBasedRLEnv, env_ids, command_name: str = "base_velocity", scanner_name: str = "height_scanner"
):
    """Interval event (every policy step): integrate commanded and achieved planar travel, and keep the
    highest ground height under the base (height-scan rays within 0.15 m) relative to the env origin."""
    st = _progress_state(env)
    cmd = env.command_manager.get_command(command_name)[:, :2]
    speed = torch.linalg.norm(cmd, dim=1)
    v = env.scene["robot"].data.root_lin_vel_b.torch[:, :2]
    along = torch.sum(v * cmd, dim=1) / speed.clamp(min=1.0e-6)
    along = torch.minimum(along.clamp(min=0.0), speed)  # no credit for overspeed or going backwards
    st["cmd"] += speed * env.step_dt
    st["act"] += along * env.step_dt
    st.setdefault("fwd", torch.zeros_like(st["cmd"]))
    st["fwd"] += cmd[:, 0].clamp(min=0.0) * env.step_dt
    if scanner_name in env.scene.sensors:
        hits = env.scene.sensors[scanner_name].data.ray_hits_w.torch
        pos = env.scene["robot"].data.root_pos_w.torch
        near = (torch.linalg.norm(hits[..., :2] - pos[:, None, :2], dim=-1) < 0.15) & torch.isfinite(hits[..., 2])
        ground = torch.where(near, hits[..., 2], torch.zeros_like(hits[..., 2])).sum(dim=1) / near.sum(dim=1).clamp(min=1)
        rel = ground - env.scene.env_origins[:, 2]
        st["climb"] = torch.where(near.any(dim=1), torch.maximum(st["climb"], rel), st["climb"])


def reset_command_progress(env: ManagerBasedRLEnv, env_ids):
    """Reset event: clear the accumulators of the reset envs (runs after the curriculum)."""
    st = _progress_state(env)
    if env_ids is None or isinstance(env_ids, slice):
        st["cmd"][:] = 0.0
        st["act"][:] = 0.0
        st["climb"][:] = 0.0
        if "fwd" in st:
            st["fwd"][:] = 0.0
    else:
        st["cmd"][env_ids] = 0.0
        st["act"][env_ids] = 0.0
        st["climb"][env_ids] = 0.0
        if "fwd" in st:
            st["fwd"][env_ids] = 0.0


def _column_types(env: ManagerBasedRLEnv, st: dict):
    """Cache: sub-terrain type id per terrain column (column -> type with the generator's curriculum rule)."""
    if st.get("col_type_id") is None:
        gen = env.scene.terrain.cfg.terrain_generator
        keys = list(gen.sub_terrains.keys())
        props = torch.tensor([c.proportion for c in gen.sub_terrains.values()], dtype=torch.float64)
        cum = torch.cumsum(props / props.sum(), dim=0)
        names = [keys[int(torch.nonzero(j / gen.num_cols + 0.001 < cum)[0])] for j in range(gen.num_cols)]
        st["col_names"] = names
        st["col_type_id"] = torch.tensor([keys.index(n) for n in names], device=env.device)
        st["type_keys"] = keys
    return st["col_type_id"], st["type_keys"]


def terrain_levels_progress(
    env: ManagerBasedRLEnv,
    env_ids,
    up_ratio: float = 0.8,
    down_ratio: float = 0.5,
    min_up_distance: float = 2.0,
    min_down_distance: float = 1.0,
    relaxed_types: tuple[str, ...] = ("boxes",),
    relaxed_up_ratio: float = 0.7,
    relaxed_down_ratio: float = 0.4,
    height_types: tuple[str, ...] = ("stairs_up",),
    up_steps: float = 3.0,
    down_steps: float = 1.0,
    min_fwd_down_distance: float = 2.0,
    height_up_steps: dict | None = None,
    height_down_steps: dict | None = None,
    fwd_types: tuple[str, ...] = (),
    fwd_share: float = 0.7,
) -> dict[str, float]:
    """Terrain level update at reset.

    Default rule: move up if > up_ratio of the commanded travel (and > min_up_distance m) was achieved, move
    down if < down_ratio of it (when > min_down_distance m was commanded). Standing and turn-in-place
    episodes command almost no travel and leave the level unchanged.

    ``relaxed_types``: the same rule with relaxed_up_ratio / relaxed_down_ratio (backward and sideways
    commands on blocks reach only ~0.5..0.7 of the commanded travel even on easy levels).

    ``height_types`` (stairs_up): judged by height actually climbed, not by travel. The 2 m platform in the
    tile center gives 0.3..0.4 of the commanded travel even without climbing a single step, so a travel
    ratio rule either never promotes (0.8) or never demotes (0.3: robots parked on levels they cannot climb,
    run 2026-11-21_05-01-18). Move up if the ground under the base rose >= up_steps steps above the start,
    move down if < down_steps steps, but only when > min_fwd_down_distance m of FORWARD travel was commanded:
    the robot cannot climb stairs backwards or sideways (Z-shaped legs, +-35 deg roll range; even the
    terrain-seeing teacher climbs ~0 cm that way), so episodes dominated by backward / sideways commands
    leave the level unchanged and the level follows the forward climbing ability. Step height = middle of
    the level's range.
    Logs the mean level overall and per sub-terrain type, and the mean steps climbed per height type.

    Perc1b (2026-12-03): the step height of a height type is read from ``step_height_range``, else
    ``pit_depth_range`` (climb_up: climbing out of a pit = one "step" of the wall height), else
    ``box_height_range``; ``height_up_steps`` / ``height_down_steps`` (type -> steps) override up_steps /
    down_steps per type. ``fwd_types`` (pillars): the travel rule, but only in episodes where at least
    ``fwd_share`` of the commanded travel was forward; other episodes leave the level unchanged (sideways /
    backward walking over pillars and out of pits is not what these tiles train, and it demoted every robot
    to level 0 in Perc1).
    """
    st = _progress_state(env)
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    col_type_id, type_keys = _column_types(env, st)
    if st.get("relaxed_mask") is None:
        st["relaxed_mask"] = torch.tensor([k in relaxed_types for k in type_keys], device=env.device)
        st["height_mask"] = torch.tensor([k in height_types for k in type_keys], device=env.device)
        st["fwd_mask"] = torch.tensor([k in fwd_types for k in type_keys], device=env.device)
        lo, hi = [], []
        for k in type_keys:
            r = None
            if k in height_types:
                for attr in ("step_height_range", "pit_depth_range", "box_height_range"):
                    r = getattr(gen.sub_terrains[k], attr, None)
                    if r is not None:
                        break
            lo.append(r[0] if r is not None else 0.0)
            hi.append(r[1] if r is not None else 0.0)
        st["step_lo"] = torch.tensor(lo, device=env.device)
        st["step_hi"] = torch.tensor(hi, device=env.device)
        st["up_steps"] = torch.tensor([(height_up_steps or {}).get(k, up_steps) for k in type_keys], device=env.device)
        st["down_steps"] = torch.tensor(
            [(height_down_steps or {}).get(k, down_steps) for k in type_keys], device=env.device
        )
    t_id = col_type_id[terrain.terrain_types[env_ids]]
    relaxed = st["relaxed_mask"][t_id]
    by_height = st["height_mask"][t_id]
    cmd = st["cmd"][env_ids]
    # travel rule
    up_r = torch.where(relaxed, relaxed_up_ratio, up_ratio)
    down_r = torch.where(relaxed, relaxed_down_ratio, down_ratio)
    ratio = st["act"][env_ids] / cmd.clamp(min=1.0e-6)
    up_t = (cmd > min_up_distance) & (ratio > up_r)
    down_t = (cmd > min_down_distance) & (ratio < down_r)
    if "fwd_mask" in st:  # forward-judged types: no level change in sideways / backward dominated episodes
        judged = ~st["fwd_mask"][t_id] | (st["fwd"][env_ids] >= fwd_share * cmd)
        up_t = up_t & judged
        down_t = down_t & judged
    # height rule
    lvl = terrain.terrain_levels[env_ids].float()
    step_h = st["step_lo"][t_id] + (lvl + 0.5) / gen.num_rows * (st["step_hi"][t_id] - st["step_lo"][t_id])
    steps = st["climb"][env_ids] / step_h.clamp(min=1.0e-3)
    up_h = (cmd > min_up_distance) & (steps >= st["up_steps"][t_id])
    down_h = (st["fwd"][env_ids] > min_fwd_down_distance) & (steps < st["down_steps"][t_id])
    move_up = torch.where(by_height, up_h, up_t)
    move_down = torch.where(by_height, down_h, down_t) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    # logs
    out = {"mean": torch.mean(terrain.terrain_levels.float()).item()}
    type_of_env = col_type_id[terrain.terrain_types]
    levels = terrain.terrain_levels.float()
    for i, k in enumerate(type_keys):
        sel = type_of_env == i
        if bool(sel.any()):
            out[k] = levels[sel].mean().item()
        if k in height_types:
            done = (t_id == i) & (cmd > min_down_distance)
            if bool(done.any()):
                st[f"climb_log_{k}"] = steps[done].mean().item()
            if f"climb_log_{k}" in st:
                out[f"{k}_climb_steps"] = st[f"climb_log_{k}"]
    return out


def reward_weight_ramp(
    env: ManagerBasedRLEnv,
    env_ids,
    targets: dict,
    start_iter: float = 500.0,
    ramp_iters: float = 3000.0,
    steps_per_iter: int = 24,
    iter_offset: float = 0.0,
):
    """Move reward weights linearly from their configured values to ``targets`` (name -> weight).

    Learning iteration = env.common_step_counter / steps_per_iter + iter_offset. Nothing changes before
    ``start_iter``; the targets are reached at ``start_iter + ramp_iters``. Set ``iter_offset`` to the
    iterations already done when a run is resumed (the step counter restarts at 0). Returns the ramp fraction.
    """
    st = env.__dict__.setdefault("_cheondung_ramp", {})
    if "w0" not in st:
        st["w0"] = {k: float(env.reward_manager.get_term_cfg(k).weight) for k in targets}
    it = env.common_step_counter / steps_per_iter + iter_offset
    a = min(max((it - start_iter) / max(ramp_iters, 1.0), 0.0), 1.0)
    if st.get("a") != a:
        for k, w1 in targets.items():
            cfg = env.reward_manager.get_term_cfg(k)
            cfg.weight = st["w0"][k] + a * (w1 - st["w0"][k])
            env.reward_manager.set_term_cfg(k, cfg)
        st["a"] = a
    return a


def landing_weight_boost(
    env: ManagerBasedRLEnv,
    env_ids,
    terms: tuple[str, ...],
    track_term: str,
    max_scale: float = 3.0,
    calib_start_iter: float = 300.0,
    calib_iters: float = 150.0,
    window_iters: float = 10.0,
    scale_step: float = 0.04,
    hold_ratio: float = 0.97,
    steps_per_iter: int = 24,
):
    """Scale the weights of the landing reward terms up while the velocity tracking holds (S2R11v).

    The landing terms are small next to the tracking terms, so the gait drifts between solutions of about equal
    return. Following the two-phase schedule of "Learning Quiet Walking for a Small Home Robot" (Watanabe et al.,
    2025), the landing weights are raised only after the policy tracks its commands, and here only as long as it
    keeps doing so:

    * iterations ``calib_start_iter`` .. ``calib_start_iter + calib_iters``: the mean of ``track_term`` (reward per
      second over finished episodes) is recorded as the baseline.
    * afterwards, every ``window_iters`` iterations: if the mean of the window is at least ``hold_ratio`` x the
      baseline, the scale grows by ``scale_step`` (up to ``max_scale``), otherwise it shrinks by ``scale_step``
      (not below 1).

    All ``terms`` get weight = configured weight x scale. Returns the scale.
    """
    st = env.__dict__.setdefault("_cheondung_landing_boost", {})
    if "w0" not in st:
        st.update(w0={k: float(env.reward_manager.get_term_cfg(k).weight) for k in terms},
                  scale=1.0, sum=0.0, count=0, base_sum=0.0, base_count=0, baseline=None, window_end=None)
    it = env.common_step_counter / steps_per_iter
    if it < calib_start_iter:
        return st["scale"]
    seconds = env.episode_length_buf[env_ids].float() * env.step_dt
    valid = seconds > 1.0
    if bool(valid.any()):
        rate = env.reward_manager._episode_sums[track_term][env_ids][valid] / seconds[valid]
        st["sum"] += float(rate.sum()); st["count"] += int(valid.sum())
    if st["window_end"] is None:
        st["window_end"] = it + window_iters
    if it < st["window_end"] or st["count"] == 0:
        return st["scale"]
    mean = st["sum"] / st["count"]
    st["sum"], st["count"], st["window_end"] = 0.0, 0, it + window_iters
    if it < calib_start_iter + calib_iters + window_iters:
        st["base_sum"] += mean; st["base_count"] += 1
        st["baseline"] = st["base_sum"] / st["base_count"]
        return st["scale"]
    step = scale_step if mean >= hold_ratio * st["baseline"] else -scale_step
    scale = min(max(st["scale"] + step, 1.0), max_scale)
    if scale != st["scale"]:
        st["scale"] = scale
        for k, w0 in st["w0"].items():
            cfg = env.reward_manager.get_term_cfg(k)
            cfg.weight = w0 * scale
            env.reward_manager.set_term_cfg(k, cfg)
    return st["scale"]


def gait_metrics(env: ManagerBasedRLEnv, env_ids, feet: tuple[str, ...], window_iters: float = 10.0,
                 steps_per_iter: int = 24):
    """Log the landing statistics collected by the reward terms (see rewards._gait_stats_add); changes nothing.

    Every ``window_iters`` iterations the per-foot means of the window are published as
    Curriculum/gait_metrics/<key>_<foot>: ``down`` = downward foot speed one policy step before touchdown [m/s],
    ``fwd`` = forward foot speed over the ground at that step [m/s] (negative = pulled back), ``angle`` = approach
    angle atan2(down, fwd) of the two means [deg] (90 = straight down, above 90 = moving backward), ``apex`` = swing
    apex above the lift-off height [mm]. Training env, forward commands 0.40-0.75 m/s, all terrains: a trend
    indicator, not the same numbers as the sim log evaluation on the matched env.
    """
    st = env.__dict__.setdefault("_cheondung_gait_metrics", {"out": {}, "window_end": None})
    it = env.common_step_counter / steps_per_iter
    if st["window_end"] is None:
        st["window_end"] = it + window_iters
    stats = env.__dict__.get("_cheondung_gait_stats")
    if it < st["window_end"] or not stats:
        return st["out"]
    st["window_end"] = it + window_iters
    mean = {}
    for key, (total, count) in stats.items():
        mean[key] = (total / count.clamp(min=1.0)).tolist()
        total.zero_()
        count.zero_()
    out = {}
    for i, foot in enumerate(feet):
        name = foot.split("_")[0]
        if "down" in mean and "fwd" in mean:
            out[f"down_{name}"] = mean["down"][i]
            out[f"fwd_{name}"] = mean["fwd"][i]
            out[f"angle_{name}"] = float(torch.rad2deg(torch.atan2(torch.tensor(mean["down"][i]), torch.tensor(mean["fwd"][i]))))
        if "apex" in mean:
            out[f"apex_{name}"] = mean["apex"][i] * 1000.0
        if "impact" in mean:
            out[f"impact_{name}"] = mean["impact"][i]
    st["out"] = out
    return out
