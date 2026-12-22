"""Extra reward terms for Cheondung."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as base_mdp
import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor

# foot contact sphere in the foot link frame (link origin = pin G) [m]
FOOT_SPHERE_CENTER = (0.0265, 0.0, -0.0974)
FOOT_SPHERE_RADIUS = 0.0127


def foot_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward swinging feet for lifting the foot TIP to ``target_height`` above the ground.

    The error is weighted by the horizontal foot speed, so it only acts during the swing.
    The foot link origin is the pin G, so the tip height is computed from the contact sphere.
    """
    asset = env.scene[asset_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]  # (N, F, 3)
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]  # (N, F, 4)
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS - env.scene.env_origins[:, 2:3]
    err = torch.square(tip_z - target_height)
    speed = torch.tanh(tanh_mult * torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(err * speed, dim=1) / std)


def _is_moving(env: ManagerBasedRLEnv, command_name: str, lin_threshold: float, yaw_threshold: float) -> torch.Tensor:
    """True where the command asks for translation OR rotation (turn-in-place counts as moving)."""
    cmd = env.command_manager.get_command(command_name)
    return (torch.linalg.norm(cmd[:, :2], dim=1) > lin_threshold) | (torch.abs(cmd[:, 2]) > yaw_threshold)


def _gait_stats_add(env: ManagerBasedRLEnv, command_name: str, first: torch.Tensor, **values: torch.Tensor) -> None:
    """Accumulate per-foot values at touchdown for the ``gait_metrics`` curriculum term (logging only).

    ``first`` = (N, F) first-contact mask, ``values`` = (N, F) tensors. Only touchdowns under a straight forward
    command of 0.40-0.75 m/s are counted (the band of the sim log evaluation). Does not touch the rewards.
    """
    cmd = env.command_manager.get_command(command_name)
    band = (cmd[:, 0] >= 0.40) & (cmd[:, 0] <= 0.75) & (torch.abs(cmd[:, 1]) < 0.1) & (torch.abs(cmd[:, 2]) < 0.15)
    weight = first * band.float()[:, None]
    stats = env.__dict__.setdefault("_cheondung_gait_stats", {})
    count = weight.sum(dim=0)
    for key, value in values.items():
        entry = stats.get(key)
        if entry is None:
            entry = stats[key] = [torch.zeros_like(count), torch.zeros_like(count)]
        entry[0] += (weight * value).sum(dim=0)
        entry[1] += count


def feet_air_time_yaw(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
    max_excess: float | None = None,
) -> torch.Tensor:
    """Stock feet_air_time, but also active for turn-in-place commands (the stock term only looks at vx, vy).

    With ``max_excess`` the air time above the threshold counts only up to that value [s] (no reward for hops)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    excess = last_air_time - threshold
    if max_excess is not None:
        excess = torch.clamp(excess, max=max_excess)
    reward = torch.sum(excess * first_contact, dim=1)
    return reward * _is_moving(env, command_name, lin_threshold, yaw_threshold)


def stand_still_yaw(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    lin_threshold: float = 0.06,
    yaw_threshold: float = 0.06,
) -> torch.Tensor:
    """Joint deviation from the default pose, only when neither translation nor rotation is commanded.

    The stock stand_still term ignores the yaw command, so it penalized stepping during turn-in-place.
    """
    asset = env.scene[asset_cfg.name]
    dev = asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(dev), dim=1) * ~_is_moving(env, command_name, lin_threshold, yaw_threshold)


def foot_clearance_terrain(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """foot_clearance for uneven ground: the tip height is measured above the foot's last touchdown point.

    Each foot remembers the tip height of its last contact (``current_contact_time > 0``), so on stairs
    and slopes the target is relative to the ground the foot left, not to the tile origin.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]  # (N, F, 3)
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]  # (N, F, 4)
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS

    st = env.__dict__.get("_cheondung_foot_ground")
    if st is None:
        # map the contact sensor's foot order onto the articulation's foot order (by body name)
        names_a = [asset.body_names[i] for i in asset_cfg.body_ids]
        names_s = [sensor.body_names[i] for i in sensor_cfg.body_ids]
        perm = [sensor_cfg.body_ids[names_s.index(n)] for n in names_a]
        st = {"perm": perm, "ground": tip_z.clone()}
        env.__dict__["_cheondung_foot_ground"] = st
    in_contact = sensor.data.current_contact_time.torch[:, st["perm"]] > 0.0
    st["ground"] = torch.where(in_contact, tip_z, st["ground"])

    err = torch.square(tip_z - st["ground"] - target_height)
    speed = torch.tanh(tanh_mult * torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(err * speed, dim=1) / std)


def foot_clearance_scan(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    scanner_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
    radius: float = 0.075,
    target_gain: float = 0.0,
    target_extra_max: float = 0.0,
    hip_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """foot_clearance on terrain: tip height above the ground UNDER the foot, from the base height scan.

    hip_cfg (the four hip links, same leg order as asset_cfg): roll-free clearance (S2R10b) - the tip height
    that the hip roll adds is taken out (roll_lift_dz), so only hip pitch and knee lift earn the reward.

    Target = target_height + min(target_extra_max, target_gain * dh), dh = spread of the scan around the
    fitted ground plane (see _scan_plane): unchanged on flat ground and slopes, higher on stairs and blocks.

    Ground = highest scan hit within ``radius`` of the tip (so a swinging foot is asked to clear the next
    stair edge, both up and down stairs); if no ray is that close, the nearest ray; if the scan is
    missing (inf), the foot's last touchdown height.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    scanner = env.scene.sensors[scanner_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]  # (N, F, 3)
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]  # (N, F, 4)
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip = center.clone()
    tip[..., 2] -= FOOT_SPHERE_RADIUS

    # fallback: last touchdown height per foot (contact sensor order mapped by name)
    st = env.__dict__.get("_cheondung_foot_ground_scan")
    if st is None:
        names_a = [asset.body_names[i] for i in asset_cfg.body_ids]
        names_s = [sensor.body_names[i] for i in sensor_cfg.body_ids]
        perm = [sensor_cfg.body_ids[names_s.index(n)] for n in names_a]
        st = {"perm": perm, "ground": tip[..., 2].clone()}
        env.__dict__["_cheondung_foot_ground_scan"] = st
    in_contact = sensor.data.current_contact_time.torch[:, st["perm"]] > 0.0
    st["ground"] = torch.where(in_contact, tip[..., 2], st["ground"])

    hits = scanner.data.ray_hits_w.torch  # (N, R, 3)
    hz = hits[..., 2]
    finite = torch.isfinite(hz)
    d2 = torch.sum(torch.square(tip[:, :, None, :2] - hits[:, None, :, :2]), dim=-1)  # (N, F, R)
    d2 = torch.where(finite[:, None, :], d2, torch.full_like(d2, float("inf")))
    near = d2 < radius * radius
    hz_f = torch.where(finite, hz, torch.full_like(hz, -1.0e6))[:, None, :].expand_as(d2)
    g_near = torch.where(near, hz_f, torch.full_like(hz_f, -1.0e6)).max(dim=-1).values
    g_nearest = torch.gather(hz_f, 2, d2.argmin(dim=-1, keepdim=True)).squeeze(-1)
    ground = torch.where(near.any(dim=-1), g_near, g_nearest)
    ground = torch.where(torch.isfinite(d2.min(dim=-1).values), ground, st["ground"])

    target = torch.full_like(ground[:, :1], target_height)
    if target_gain > 0.0:
        _, dh = _scan_plane(env, scanner_cfg)
        target = target + torch.clamp(target_gain * dh, max=target_extra_max).unsqueeze(1)
    tip_z = tip[..., 2]
    if hip_cfg is not None:
        tip_z = tip_z - roll_lift_dz(env, asset, center, hip_cfg)
    err = torch.square(tip_z - ground - target)
    speed = torch.tanh(tanh_mult * torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(err * speed, dim=1) / std)


def foot_clearance_scan_tiles(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    scanner_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
    include_types: tuple,
    radius: float = 0.075,
    target_gain: float = 0.0,
    target_extra_max: float = 0.0,
    hip_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """foot_clearance_scan only on the tile types in ``include_types`` (0 elsewhere), so a stair-specific swing
    height can be asked for without changing the target on flat ground."""
    r = foot_clearance_scan(env, asset_cfg, sensor_cfg, scanner_cfg, target_height, std, tanh_mult, radius,
                            target_gain, target_extra_max, hip_cfg)
    m = _tile_mask(env, include_types)
    return r if m is None else torch.where(m, r, torch.zeros_like(r))


def roll_lift_dz(env: ManagerBasedRLEnv, asset, center: torch.Tensor, hip_cfg: SceneEntityCfg) -> torch.Tensor:
    """World z that the hip roll adds to each foot point ``center`` (N, F, 3) [m].

    The hip link origin sits on the roll axis and its frame is parallel to the base frame at roll = 0 (URDF:
    roll joint origin rpy 0, all link frames = CAD frames at q = 0). The point is expressed in the hip link frame
    and put back with the base orientation, i.e. the same leg with zero roll; dz = z(actual) - z(zero roll).
    One cycloid lobe (10 deg) outward lifts the tip about 18 mm (leg plane 84 mm outboard of the roll axis).
    """
    hp = asset.data.body_pos_w.torch[:, hip_cfg.body_ids]  # (N, F, 3)
    hq = asset.data.body_quat_w.torch[:, hip_cfg.body_ids]  # (N, F, 4)
    bq = asset.data.root_quat_w.torch[:, None, :].expand_as(hq)
    n = hp.shape[0] * hp.shape[1]
    rel = math_utils.quat_apply(math_utils.quat_conjugate(hq.reshape(n, 4)), (center - hp).reshape(n, 3))
    c0 = hp + math_utils.quat_apply(bq.reshape(n, 4), rel).reshape(hp.shape)
    return center[..., 2] - c0[..., 2]


def roll_swing_motion(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    std_vy: float = 0.15,
    std_wz: float = 0.3,
    exclude_types: tuple = (),
    vx_gain: float = 0.0,
    vx0: float = 0.5,
    vx_scale_max: float = 1.0,
) -> torch.Tensor:
    """Roll joint speed^2 of the legs in the air only (S2R10a).

    The robot at boost swings each leg's roll out and back once per step (a roll lift: one lobe outward raises the
    tip ~18 mm), while the stance roll is useful for balance. roll_mode_motion charges every roll motion and its
    x3 speed scaling (S2R9) slowed the gait; this term only charges the swing legs, so stance width and push
    recovery stay free. ``asset_cfg`` = the four roll joints FL, FR, RL, RR and ``sensor_cfg`` = the four feet in
    the same order (preserve_order). Gate exp(-(vy / std_vy)^2) x exp(-(wz / std_wz)^2): side steps and turns are
    free. vx_gain > 0: x (1 + vx_gain (|vx| - vx0)) above vx0, capped at vx_scale_max. Envs on ``exclude_types``
    (stairs, steep slopes) get 0.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    qd = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]  # (N, 4)
    air = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids] > 0.0  # (N, 4)
    cost = torch.sum(torch.square(qd) * air, dim=1)
    cmd = env.command_manager.get_command(command_name)
    cost = cost * torch.exp(-torch.square(cmd[:, 1] / std_vy)) * torch.exp(-torch.square(cmd[:, 2] / std_wz))
    if vx_gain > 0.0:
        cost = cost * torch.clamp(1.0 + vx_gain * (torch.abs(cmd[:, 0]) - vx0), min=1.0, max=vx_scale_max)
    ex = _tile_mask(env, exclude_types)
    if ex is not None:
        cost = torch.where(ex, torch.zeros_like(cost), cost)
    return cost


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio: float = 4.0, min_force: float = 2.0) -> torch.Tensor:
    """Number of feet pushing mostly sideways (|F_xy| > ratio * |F_z|): toe or shin hitting a stair riser or block."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids]  # (N, F, 3)
    fxy = torch.linalg.norm(f[..., :2], dim=-1)
    stumble = (fxy > ratio * torch.abs(f[..., 2])) & (fxy > min_force)
    return torch.sum(stumble.float(), dim=1)


def _scan_plane(env: ManagerBasedRLEnv, scanner_cfg: SceneEntityCfg, local_radius: float = 0.35):
    """Least-squares plane z = a*x + b*y + c through the base height scan (world frame), cached per step.

    Returns (normal (N, 3), dh (N,)): the unit ground normal of the fitted plane and the spread of the
    residuals (max - min) of the rays within ``local_radius`` of the base. dh is ~0 on flat ground and on
    plain slopes (the plane fits), ~step height on stairs (saw-tooth around the plane) and ~bump height on
    rough ground.
    """
    cache = env.__dict__.get("_cheondung_scan_plane")
    step = env.common_step_counter
    if cache is not None and cache["step"] == step and cache["name"] == scanner_cfg.name:
        return cache["normal"], cache["dh"]
    scanner = env.scene.sensors[scanner_cfg.name]
    hits = scanner.data.ray_hits_w.torch  # (N, R, 3)
    center = scanner.data.pos_w.torch  # (N, 3)
    finite = torch.isfinite(hits).all(dim=-1)
    zero = torch.zeros_like(hits[..., 0])
    x = torch.where(finite, hits[..., 0] - center[:, None, 0], zero)
    y = torch.where(finite, hits[..., 1] - center[:, None, 1], zero)
    z = torch.where(finite, hits[..., 2], zero)
    a_mat = torch.stack([x, y, finite.float()], dim=-1)  # rows of missing rays are all zero
    ata = torch.einsum("nri,nrj->nij", a_mat, a_mat) + 1.0e-6 * torch.eye(3, device=hits.device)
    atb = torch.einsum("nri,nr->ni", a_mat, z)
    coef = torch.linalg.solve(ata, atb)  # (N, 3): a, b, c
    res = z - (coef[:, 0:1] * x + coef[:, 1:2] * y + coef[:, 2:3])
    near = finite & (x * x + y * y < local_radius * local_radius)
    r_max = torch.where(near, res, torch.full_like(res, -1.0e6)).max(dim=1).values
    r_min = torch.where(near, res, torch.full_like(res, 1.0e6)).min(dim=1).values
    dh = torch.where(near.any(dim=1), (r_max - r_min).clamp(min=0.0), torch.zeros_like(r_max))
    normal = torch.stack([-coef[:, 0], -coef[:, 1], torch.ones_like(coef[:, 0])], dim=1)
    normal = normal / torch.linalg.norm(normal, dim=1, keepdim=True)
    env.__dict__["_cheondung_scan_plane"] = {"step": step, "name": scanner_cfg.name, "normal": normal, "dh": dh}
    return normal, dh


def feet_air_time_terrain(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    scanner_cfg: SceneEntityCfg,
    dh_full: float = 0.06,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
    max_excess: float | None = None,
) -> torch.Tensor:
    """feet_air_time_yaw scaled by 1 + min(1, dh / dh_full): unchanged on flat ground and slopes, up to 2x on
    stairs / blocks / rough ground, where longer, higher swings are needed to clear the edges."""
    base = feet_air_time_yaw(env, command_name, sensor_cfg, threshold, lin_threshold, yaw_threshold, max_excess)
    _, dh = _scan_plane(env, scanner_cfg)
    return base * (1.0 + torch.clamp(dh / dh_full, 0.0, 1.0))


def terrain_orientation_l2(
    env: ManagerBasedRLEnv,
    scanner_cfg: SceneEntityCfg,
    alpha: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    exclude_types: tuple = (),
) -> torch.Tensor:
    """Body tilt away from a target "up" direction between vertical and the ground normal.

    u_d = normalize((1 - alpha) * e_z + alpha * n), n = normal of the plane fitted to the height scan;
    penalty = |(R_b^T u_d)_xy|^2. With alpha = 0 (or on flat ground) this equals flat_orientation_l2; with
    alpha = 0.5 the body pitches about half the slope, so the uphill legs are not folded up (less room to
    lift the foot) while the downhill legs are stretched to their limit.
    Envs on tiles of ``exclude_types`` get 0 (used for an extra tilt cost off the stairs).
    """
    asset = env.scene[asset_cfg.name]
    normal, _ = _scan_plane(env, scanner_cfg)
    ez = torch.zeros_like(normal)
    ez[:, 2] = 1.0
    up = (1.0 - alpha) * ez + alpha * normal
    up = up / torch.linalg.norm(up, dim=1, keepdim=True)
    rot_inv = getattr(math_utils, "quat_apply_inverse", None) or math_utils.quat_rotate_inverse
    up_b = rot_inv(asset.data.root_quat_w.torch, up)
    pen = torch.sum(torch.square(up_b[:, :2]), dim=1)
    ex = _tile_mask(env, exclude_types)  # envs on these tile types get 0
    return pen if ex is None else pen * (~ex).float()


def _keepout_table(device) -> tuple[torch.Tensor, torch.Tensor]:
    """(4, N_HIP, N_KNEE) largest roll toward the body [rad] from leg_body_guard, and the toward-body signs (4,)."""
    from . import leg_body_guard as g

    rows = [[[g._entry(leg, i, j) for j in range(g.N_KNEE)] for i in range(g.N_HIP)] for leg in g.LEG_ORDER]
    table = torch.deg2rad(torch.tensor(rows, dtype=torch.float32, device=device))
    sign = torch.tensor([g.TOWARD_BODY[leg] for leg in g.LEG_ORDER], dtype=torch.float32, device=device)
    return table, sign


def leg_body_keepout(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum over the legs of how far [rad] the roll joint tilts the leg toward the body beyond the collision-free
    limit for the current hip / knee angle (``leg_body_guard`` table, CAD meshes, 3 deg margin included).

    The simulation has self-collisions off, so without this term the thigh / shank could pass through the body
    when a hip is raised far forward or backward while the roll tilts inward. The real robot clamps the roll
    targets with the same table (``leg_body_guard.clamp_roll_targets``), so the policy should not rely on these
    poses. ``asset_cfg`` must select the 12 actuated joints in the order FL, FR, RL, RR x (roll, hip, knee).
    """
    from . import leg_body_guard as g

    cache = env.__dict__.get("_cheondung_keepout")
    if cache is None:
        cache = _keepout_table(env.device)
        env.__dict__["_cheondung_keepout"] = cache
    table, sign = cache
    q = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids].view(-1, 4, 3)
    roll, hip, knee = q[..., 0], q[..., 1], q[..., 2]
    fh = (torch.rad2deg(hip) - g.HIP0_DEG) / g.HIP_STEP_DEG
    fk = (torch.rad2deg(knee) - g.KNEE0_DEG) / g.KNEE_STEP_DEG
    i0 = torch.clamp(torch.floor(fh).long(), 0, g.N_HIP - 1)
    j0 = torch.clamp(torch.floor(fk).long(), 0, g.N_KNEE - 1)
    i1 = torch.clamp(i0 + 1, max=g.N_HIP - 1)
    j1 = torch.clamp(j0 + 1, max=g.N_KNEE - 1)
    leg = torch.arange(4, device=q.device).expand_as(i0)
    lim = torch.minimum(
        torch.minimum(table[leg, i0, j0], table[leg, i0, j1]), torch.minimum(table[leg, i1, j0], table[leg, i1, j1])
    )
    return torch.sum(torch.clamp(sign * roll - lim, min=0.0), dim=1)


def track_lin_vel_y_exp(env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """exp(-(vy_cmd - vy)^2 / std^2) with vy in the base frame: a sharper term for the sideways axis only.

    The shared xy tracking term uses std 0.5 m/s, so a 0.3 m/s sideways command tracked at 0.15 m/s still earns
    91 % of it; with std 0.2 the same error earns 57 %.
    """
    asset = env.scene[asset_cfg.name]
    vy_cmd = env.command_manager.get_command(command_name)[:, 1]
    vy = asset.data.root_lin_vel_b.torch[:, 1]
    return torch.exp(-torch.square(vy_cmd - vy) / std**2)


def _applied_torque(asset) -> torch.Tensor:
    """Joint torques applied by the actuator models (Isaac Lab 3.0 naming, with an older fallback)."""
    act = getattr(asset, "actuators", None)
    eff = getattr(act, "applied_effort", None) if act is not None else None
    if eff is None:
        eff = asset.data.applied_torque
    return eff.torch if hasattr(eff, "torch") else eff


def _tile_mask(env: ManagerBasedRLEnv, types: tuple) -> torch.Tensor | None:
    """Per env: True if its terrain tile type is in ``types`` (None without a terrain generator or types)."""
    if not types:
        return None
    terrain = env.scene.terrain
    gen = getattr(terrain.cfg, "terrain_generator", None)
    if gen is None or getattr(terrain, "terrain_types", None) is None:
        return None
    key = ("_cheondung_tile_mask", tuple(types))
    col = env.__dict__.get(key)
    if col is None:
        keys = list(gen.sub_terrains.keys())
        props = torch.tensor([c.proportion for c in gen.sub_terrains.values()], dtype=torch.float64)
        cum = torch.cumsum(props / props.sum(), dim=0)
        names = [keys[int(torch.nonzero(j / gen.num_cols + 0.001 < cum)[0])] for j in range(gen.num_cols)]
        col = torch.tensor([nm in types for nm in names], device=env.device)
        env.__dict__[key] = col
    return col[terrain.terrain_types]


def mechanical_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, exclude_types: tuple = ()) -> torch.Tensor:
    """Sum over the joints of |torque x joint speed| [W] (positive and negative work both cost battery).

    Envs on tiles of ``exclude_types`` get 0 (climbing stairs needs the energy; the cost made the policy lift less).
    """
    asset = env.scene[asset_cfg.name]
    tau = _applied_torque(asset)[:, asset_cfg.joint_ids]
    qd = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    p = torch.sum(torch.abs(tau * qd), dim=1)
    ex = _tile_mask(env, exclude_types)
    return p if ex is None else p * (~ex).float()


def diagonal_contact_mismatch(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    min_command: float = 0.1,
    max_side_ratio: float | None = None,
    exclude_types: tuple = (),
) -> torch.Tensor:
    """Number of diagonal foot pairs (FL-RR, FR-RL) whose contact states differ, while a motion is commanded.

    ``sensor_cfg.body_names`` must list the feet in the order FL, FR, RL, RR (with preserve_order=True).
    A trot keeps both diagonal pairs in phase; a stance or a stumble that breaks the pairing costs 1 per pair.
    With ``max_side_ratio`` the term is active only for mostly forward / backward commands
    (|vx| >= min_command and |vy| <= max_side_ratio * |vx|): sideways walking and turning use other gaits.
    Envs on tiles of ``exclude_types`` get 0 (stair climbing does not keep a clean trot).
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_normal_forces_w_history.torch[:, 0, sensor_cfg.body_ids, :]
    c = torch.linalg.norm(f, dim=-1) > 1.0
    mismatch = (c[:, 0] != c[:, 3]).float() + (c[:, 1] != c[:, 2]).float()
    cmd = env.command_manager.get_command(command_name)
    if max_side_ratio is None:
        active = (torch.linalg.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > min_command
    else:
        vx, vy = torch.abs(cmd[:, 0]), torch.abs(cmd[:, 1])
        active = (vx >= min_command) & (vy <= max_side_ratio * vx)
    ex = _tile_mask(env, exclude_types)
    if ex is not None:
        active = active & ~ex
    return mismatch * active.float()


def track_lin_vel_x_exp(env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """exp(-(vx_cmd - vx)^2 / std^2) with vx in the base frame: a sharper term for the forward / backward axis.

    With the shared xy term (std 0.5 m/s) a 0.4 m/s backward command tracked at 0.2 m/s still earns 85 %;
    with std 0.2 it earns 37 %, so slow commands are tracked as carefully as fast ones.
    """
    asset = env.scene[asset_cfg.name]
    vx_cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_lin_vel_b.torch[:, 0]
    return torch.exp(-torch.square(vx_cmd - vx) / std**2)


def stance_stall(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_command: float = 0.1,
    min_yaw: float = 0.15,
    lin_err: float = 0.25,
    yaw_err: float = 0.5,
    stall_time: float = 0.25,
    max_excess: float = 1.0,
) -> torch.Tensor:
    """Time all four feet stay on the ground beyond ``stall_time`` while a step is needed [s, capped].

    A step is needed when a translation / yaw command is given, or when the body is disturbed: base velocity
    off the command by more than ``lin_err`` [m/s] or yaw rate off by more than ``yaw_err`` [rad/s]. Used as a
    penalty so the policy steps first instead of leaning / twisting the body while all feet stay planted
    (the real robot twisted in place before turning and resisted pushes without stepping).
    ``sensor_cfg.body_names`` = the four feet.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    all_down = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids].min(dim=1).values
    cmd = env.command_manager.get_command(command_name)
    v = base_mdp.base_lin_vel(env, SceneEntityCfg(asset_cfg.name))
    w = base_mdp.base_ang_vel(env, SceneEntityCfg(asset_cfg.name))
    need = (torch.linalg.norm(cmd[:, :2], dim=1) > min_command) | (torch.abs(cmd[:, 2]) > min_yaw)
    need |= torch.linalg.norm(v[:, :2] - cmd[:, :2], dim=1) > lin_err
    need |= torch.abs(w[:, 2] - cmd[:, 2]) > yaw_err
    return need.float() * torch.clamp(all_down - stall_time, min=0.0, max=max_excess)


def stand_still_calm(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    lin_threshold: float = 0.06,
    yaw_threshold: float = 0.06,
    calm_lin: float = 0.15,
    calm_yaw: float = 0.3,
) -> torch.Tensor:
    """stand_still_yaw only while the body is also calm (|v_xy| < calm_lin, |w_z| < calm_yaw).

    The plain term also fired while the robot was pushed with a zero command, so a recovery step was penalized.
    """
    asset = env.scene[asset_cfg.name]
    dev = asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    v = base_mdp.base_lin_vel(env, SceneEntityCfg(asset_cfg.name))
    w = base_mdp.base_ang_vel(env, SceneEntityCfg(asset_cfg.name))
    calm = (torch.linalg.norm(v[:, :2], dim=1) < calm_lin) & (torch.abs(w[:, 2]) < calm_yaw)
    still = ~_is_moving(env, command_name, lin_threshold, yaw_threshold)
    return torch.sum(torch.abs(dev), dim=1) * (still & calm)


# Roll joint motion modes, rows over (FL, FR, RL, RR) roll joints (+ = foot to the left), orthonormal
ROLL_MODES = (
    (0.5, 0.5, 0.5, 0.5),  # lateral: all feet the same way (side steps)
    (0.5, 0.5, -0.5, -0.5),  # yaw: front vs rear (turning)
    (0.5, -0.5, 0.5, -0.5),  # splay: left legs vs right legs (turning)
    (0.5, -0.5, -0.5, 0.5),  # diagonal (side steps)
)


def roll_mode_motion(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    action_name: str = "joint_pos",
    std_vy: float = 0.15,
    std_wz: float = 0.3,
    target_weight: float = 0.1,
    gate_all: bool = False,
    exclude_types: tuple = (),
    vx_gain: float = 0.0,
    vx0: float = 0.5,
    vx_scale_max: float = 1.0,
) -> torch.Tensor:
    """Roll motion cost that only acts in the roll modes the current command does not need.

    ``asset_cfg`` must list the four roll joints in the order FL, FR, RL, RR (preserve_order). The roll joint
    speeds and the roll target speeds are split into ROLL_MODES; per mode, joint speed^2 + target_weight x target
    speed^2 is weighted by a gate: lateral and diagonal by exp(-(vy / std_vy)^2), yaw and splay by
    exp(-(wz / std_wz)^2). Straight walking and standing pay for every roll motion, a side step frees lateral /
    diagonal, a turn frees yaw / splay, and a combined command frees the modes of both.
    gate_all: one gate exp(-(vy / std_vy)^2) x exp(-(wz / std_wz)^2) for all modes, so any side or turn command
    frees all roll motion (S2R4 showed that side steps also use the yaw / splay modes). Envs on tiles of
    ``exclude_types`` get 0 (climbing stairs and steep slopes needs the roll).
    vx_gain > 0: the cost is scaled by 1 + vx_gain * (|vx| - vx0) above |vx| = vx0, up to vx_scale_max, so fast
    walking pays more for roll swing (robot 25398 at boost: each swing leg rolls out and back every step, sim
    forward 1.0 roll p2p 7-12 deg vs 3-4 deg at 0.46 and ~2 deg backward 1.0).
    """
    asset = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    modes = torch.tensor(ROLL_MODES, device=qd.device, dtype=qd.dtype)
    st = env.__dict__.get("_cheondung_roll_mode")
    if st is None:
        term = env.action_manager.get_term(action_name)
        joint_names = [asset.joint_names[i] for i in asset_cfg.joint_ids]
        names = getattr(term, "_joint_names", None)
        if names is not None:
            idx = torch.tensor([list(names).index(n) for n in joint_names], device=qd.device)
        else:  # policy joint order FL, FR, RL, RR x (roll, hip, knee)
            idx = torch.tensor([0, 3, 6, 9], device=qd.device)
        scale = getattr(term, "_scale", 0.25)
        if isinstance(scale, torch.Tensor):
            scale = scale[..., idx] if scale.dim() > 0 else float(scale)
        st = {"idx": idx, "scale": scale}
        env.__dict__["_cheondung_roll_mode"] = st
    am = env.action_manager
    da = (am.action[:, st["idx"]] - am.prev_action[:, st["idx"]]) * st["scale"] / env.step_dt
    vq = qd @ modes.T
    vt = da @ modes.T
    cmd = env.command_manager.get_command(command_name)
    g_side = torch.exp(-torch.square(cmd[:, 1] / std_vy))
    g_turn = torch.exp(-torch.square(cmd[:, 2] / std_wz))
    if gate_all:
        gate = (g_side * g_turn).unsqueeze(1).expand(-1, 4)
    else:
        gate = torch.stack((g_side, g_turn, g_turn, g_side), dim=1)
    cost = torch.sum(gate * (torch.square(vq) + target_weight * torch.square(vt)), dim=1)
    if vx_gain > 0.0:
        cost = cost * torch.clamp(1.0 + vx_gain * (torch.abs(cmd[:, 0]) - vx0), min=1.0, max=vx_scale_max)
    ex = _tile_mask(env, exclude_types)
    if ex is not None:
        cost = torch.where(ex, torch.zeros_like(cost), cost)
    return cost


def roll_mode_offset(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    mode_weights: tuple = (0.0, 1.0, 1.0, 1.0),
    std_vy: float = 0.15,
    std_wz: float = 0.3,
    exclude_types: tuple = (),
    sat: float = 0.0,
    vx_ramp: tuple = (),
) -> torch.Tensor:
    """Roll position cost: squared roll angles (from the default pose) split into ROLL_MODES, gated by the command.

    roll_mode_motion only charges roll speed, so holding the legs splayed costs nothing. On the robot (S2R5 20899,
    forward boost 1.0) the roll joints stayed 8-10 deg outward of their targets (sim 0.8: 4-6 deg) while the
    targets themselves were ~0; walking backward the policy aims 5-7 deg inward and the legs end near 0. This cost
    on the actual roll angle makes the policy pre-compensate the outward deflection when walking forward too.
    ``asset_cfg`` = the four roll joints in the order FL, FR, RL, RR (preserve_order). Per mode weight
    ``mode_weights`` (lateral, yaw, splay, diagonal; lateral is free by default: a sideways shift of all feet is a
    balance tool), times one gate exp(-(vy / std_vy)^2) x exp(-(wz / std_wz)^2) (side steps and turns are free).
    Depends only on the command, so the policy cannot switch it off by moving. Envs on ``exclude_types`` get 0.
    sat > 0 [rad]: per mode x^2 / (1 + (x / sat)^2) instead of x^2 - quadratic for a small held splay, bounded by
    sat^2 for large roll moves, so push recovery with the roll stays cheap.
    """
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    modes = torch.tensor(ROLL_MODES, device=q.device, dtype=q.dtype)
    w = torch.tensor(mode_weights, device=q.device, dtype=q.dtype)
    cmd = env.command_manager.get_command(command_name)
    gate = torch.exp(-torch.square(cmd[:, 1] / std_vy)) * torch.exp(-torch.square(cmd[:, 2] / std_wz))
    x2 = torch.square(q @ modes.T)
    if sat > 0.0:
        x2 = x2 / (1.0 + x2 / (sat * sat))
    cost = gate * torch.sum(w * x2, dim=1)
    if vx_ramp:  # (lo, hi) [m/s]: 0 below |vx| = lo, full above hi (cost only for fast straight walking)
        cost = cost * torch.clamp((torch.abs(cmd[:, 0]) - vx_ramp[0]) / (vx_ramp[1] - vx_ramp[0]), 0.0, 1.0)
    ex = _tile_mask(env, exclude_types)
    if ex is not None:
        cost = torch.where(ex, torch.zeros_like(cost), cost)
    return cost


def stand_quiet(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_threshold: float = 0.06,
    yaw_threshold: float = 0.06,
    calm_lin: float = 0.15,
    calm_yaw: float = 0.3,
    joint_vel_weight: float = 0.2,
    joint_cap: float = 0.0,
) -> torch.Tensor:
    """Stepping / fidgeting cost while standing: number of feet off the ground + joint_vel_weight x sum(qd^2).

    Active only with a zero command (no translation or rotation) while the body is calm (|v_xy| < calm_lin,
    |w_z| < calm_yaw), so recovery steps after a push stay free (stance_stall asks for them beyond 0.25 m/s).
    S2R5 20899 still had feet off the ground 9-13 % of the time 1-2 s after stopping (S2R3 17899: 30 %).
    ``sensor_cfg.body_names`` = the four feet, ``asset_cfg`` = the joints whose speed counts.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    air = (sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] <= 0.0).float().sum(dim=1)
    asset = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    v = base_mdp.base_lin_vel(env, SceneEntityCfg(asset_cfg.name))
    w = base_mdp.base_ang_vel(env, SceneEntityCfg(asset_cfg.name))
    calm = (torch.linalg.norm(v[:, :2], dim=1) < calm_lin) & (torch.abs(w[:, 2]) < calm_yaw)
    still = ~_is_moving(env, command_name, lin_threshold, yaw_threshold)
    jv = joint_vel_weight * torch.sum(torch.square(qd), dim=1)
    if joint_cap > 0.0:  # bounded joint speed part (stopping from a run / push recovery stay affordable)
        jv = torch.clamp(jv, max=joint_cap)
    return (air + jv) * (still & calm)


def stand_roll_hold(
    env: ManagerBasedRLEnv,
    command_name: str,
    action_name: str = "joint_pos",
    columns: tuple = (0, 3, 6, 9),
    amp_per_rad: float = 24.2,
    cap: float = 0.0,
    lin_threshold: float = 0.06,
    yaw_threshold: float = 0.06,
) -> torch.Tensor:
    """Motor current the position drives are asked for while the robot stands: sum((amp_per_rad x (target - q))^2)
    [A^2] over the action columns (default: the four roll joints, policy order), at a zero command only.

    The robot's drives turn the gap between the commanded and the measured angle into current whether or not the
    joint moves (roll: pos_gain 33.3 x vel_gain 0.00507 x gear 36 / (2 pi) / torque_constant 0.04 = 24.2 A/rad =
    0.42 A/deg), so a pose held with the legs pressed against each other through the floor heats the motors for
    nothing. Robot 2026-12: both front roll motors stalled at 6-22 deg of gap in 2-3 min sits and one burnt; the
    walking policies stand with 5-7 deg on some rolls in the matched sim (3 A). ``cap`` bounds the cost per step
    (push recovery), 0 = no bound. The target is the processed action (before the command delay), as logged on the Pi.
    """
    term = env.action_manager.get_term(action_name)
    cols = list(columns)
    tgt = term.processed_actions[:, cols]
    ids = term._joint_ids
    q_all = term._asset.data.joint_pos.torch
    q = (q_all if isinstance(ids, slice) else q_all[:, ids])[:, cols]
    cost = torch.sum(torch.square(amp_per_rad * (tgt - q)), dim=1)
    if cap > 0.0:
        cost = torch.clamp(cost, max=cap)
    return cost * (~_is_moving(env, command_name, lin_threshold, yaw_threshold))


def pair_air_gap(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, grace: float = 0.10) -> torch.Tensor:
    """Number of body ends (front pair, rear pair) whose two feet have BOTH been off the ground for more than
    ``grace`` seconds: 0, 1 or 2.

    Stairs-down falls of Fix3 36099 / Fix5 (dumps of 2026-12-15, scripts/stairs/edge_gait.py): at the first edge of a
    9.5-11.5 cm step the first front foot hangs in the air (the front foot reaches only 6-10 cm below its standing
    height) and the other front foot lifts on the gait rhythm before it has landed, so the front end drops and the
    body hits the tread (no front support for 0.16-0.25 s at the 90th percentile, 0.4-0.8 s in Fix5). In normal
    walking of 36099 (flat, 0.46 / 1.0 m/s, backward, sideways, standing) no such gap exceeds 0.10 s (front) and
    0.016 % of the time is beyond it (rear), so with grace 0.10 the term is silent there.
    ``sensor_cfg.body_names`` = the feet in the order FL, FR, RL, RR (preserve_order).
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    air = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    front = torch.minimum(air[:, 0], air[:, 1]) > grace
    rear = torch.minimum(air[:, 2], air[:, 3]) > grace
    return front.float() + rear.float()


def _tile_difficulty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Per env: difficulty in the middle of its terrain row, (level + 0.5) / num_rows, mapped to difficulty_range."""
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    d = (terrain.terrain_levels.float() + 0.5) / gen.num_rows
    lo, hi = getattr(gen, "difficulty_range", (0.0, 1.0))
    return lo + d * (hi - lo)


def pillar_gap_contact(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    tile_types: tuple = ("pillars",),
    min_force: float = 1.0,
) -> torch.Tensor:
    """Perc1c: number of feet in contact below the pillar tops (in a gap, on the pit floor), on pillar tiles only.

    The threshold sits half way between the lowest pillar top (-jitter) and the pit floor (-pit depth), both taken
    from the tile's PillarsTerrainCfg at the middle of the env's terrain row; heights relative to the env origin
    (= platform top). asset_cfg / sensor_cfg: the four feet, same order.
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    gen = env.scene.terrain.cfg.terrain_generator
    t = gen.sub_terrains[tile_types[0]]
    diff = _tile_difficulty(env)
    jit = t.height_jitter_range[0] + diff * (t.height_jitter_range[1] - t.height_jitter_range[0])
    if getattr(t, "pit_depth_range", None) is not None:
        depth = t.pit_depth_range[0] + diff * (t.pit_depth_range[1] - t.pit_depth_range[0])
    else:
        depth = torch.full_like(diff, t.pit_depth)
    z_th = env.scene.env_origins[:, 2] - 0.5 * (jit + depth)  # (N,)

    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS
    force = torch.linalg.norm(sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids], dim=-1)
    low = (force > min_force) & (tip_z < z_th[:, None])
    return low.float().sum(dim=1) * mask.float()


def hole_foot_contact(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    tile_types: tuple = ("holes",),
    below: float = 0.03,
    min_force: float = 1.0,
) -> torch.Tensor:
    """Holes1: number of feet in contact with the foot tip more than ``below`` under the ground level (= a foot
    that stepped into a hole and touches its wall), on hole tiles only. asset_cfg / sensor_cfg: the four feet,
    same order. The ground of a hole tile is at the env origin height."""
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS
    force = torch.linalg.norm(sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids], dim=-1)
    low = (force > min_force) & (tip_z < env.scene.env_origins[:, 2:3] - below)
    return low.float().sum(dim=1) * mask.float()


def climb_progress(
    env: ManagerBasedRLEnv,
    scanner_cfg: SceneEntityCfg,
    tile_types: tuple = ("climb_up",),
    radius: float = 0.15,
) -> torch.Tensor:
    """Perc1c: 0..1 = ground under the base above the pit floor / wall height, on climb tiles only.

    The ground is the mean scan hit within ``radius`` of the base (as the climb tracker of the curriculum). The wall
    height comes from the tile's pit_depth_range at the middle of the env's terrain row; the env origin is the pit
    floor. 1 = standing on top of the wall.
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    scanner = env.scene.sensors[scanner_cfg.name]
    hits = scanner.data.ray_hits_w.torch
    pos = env.scene["robot"].data.root_pos_w.torch
    near = (torch.linalg.norm(hits[..., :2] - pos[:, None, :2], dim=-1) < radius) & torch.isfinite(hits[..., 2])
    ground = torch.where(near, hits[..., 2], torch.zeros_like(hits[..., 2])).sum(dim=1) / near.sum(dim=1).clamp(min=1)
    t = env.scene.terrain.cfg.terrain_generator.sub_terrains[tile_types[0]]
    diff = _tile_difficulty(env)
    wall = t.pit_depth_range[0] + diff * (t.pit_depth_range[1] - t.pit_depth_range[0])
    rel = (ground - env.scene.env_origins[:, 2]) / wall.clamp(min=1.0e-3)
    rel = torch.where(near.any(dim=1), rel, torch.zeros_like(rel))
    return rel.clamp(0.0, 1.0) * mask.float()


def climb_gain(
    env: ManagerBasedRLEnv,
    tile_types: tuple = ("stairs_up", "climb_up"),
    max_step: float = 0.3,
) -> torch.Tensor:
    """StairsT1: new height gained by the ground under the base [m/s], on ``tile_types`` only.

    Reads the climb tracker of the terrain curriculum (curriculum.track_command_progress: highest ground under the
    base above the env origin in this episode) and pays its increase since the last step, so only a new episode
    maximum earns something: stepping down and up again, or standing on top, pays nothing. With the reward
    manager's dt the episode sum is weight x metres climbed. 0 when the tracker is not running.
    """
    st = env.__dict__.get("_cheondung_progress")
    mask = _tile_mask(env, tuple(tile_types))
    if st is None or mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    climb = st["climb"]
    prev = env.__dict__.get("_cheondung_climb_prev")
    if prev is None:
        prev = climb.clone()
    gain = (climb - prev).clamp(min=0.0, max=max_step)
    env.__dict__["_cheondung_climb_prev"] = climb.clone()
    return gain / env.step_dt * mask.float()


def foot_climb_gain(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    scanner_cfg: SceneEntityCfg,
    tile_types: tuple = ("stairs_up", "climb_up"),
    floor: float = 0.03,
    min_force: float = 5.0,
    vertical_share: float = 0.85,
    ground_radius: float = 0.06,
    ground_tol: float = 0.03,
    max_step: float = 0.3,
    descend: bool = False,
) -> torch.Tensor:
    """StairsT2: new height gained by each foot standing on the ground [m/s, summed over the feet], on
    ``tile_types`` only.

    ``descend`` = True (Down3) pays the mirror: each foot's new LOWEST standing height below the env origin (start
    value -``floor``), so every foot set on a lower step is paid once, the rear feet as much as the front feet.

    Per foot the highest standing height above the env origin in this episode is kept (start value ``floor``, so
    flat ground and noise pay nothing) and its increase is paid, as climb_gain does for the ground under the base:
    with the reward manager's dt the episode sum is weight x metres, per foot; standing on top or stepping down and
    up again pays nothing. So the leading feet set on a ledge are paid when they land, before the body is up.
    A foot counts as standing when its contact force is above ``min_force`` and mostly vertical
    (F_z > ``vertical_share`` x |F|: not a toe pressed against a riser) and the scan shows ground within
    ``ground_radius`` of the foot that is no more than ``ground_tol`` below the foot tip (not a shin lying on an edge
    with the foot in the air). asset_cfg / sensor_cfg: the four feet, same order.
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS  # (N, F)
    f = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids]  # (N, F, 3)
    fn = torch.linalg.norm(f, dim=-1)
    standing = (fn > min_force) & (f[..., 2] > vertical_share * fn)
    hits = env.scene.sensors[scanner_cfg.name].data.ray_hits_w.torch  # (N, R, 3)
    d = torch.linalg.norm(hits[:, None, :, :2] - center[:, :, None, :2], dim=-1)  # (N, F, R)
    near = (d < ground_radius) & torch.isfinite(hits[:, None, :, 2])
    ground = torch.where(near, hits[:, None, :, 2].expand_as(d), torch.full_like(d, -1.0e6)).amax(dim=-1)  # (N, F)
    standing = standing & near.any(dim=-1) & (tip_z < ground + ground_tol)
    rel = tip_z - env.scene.env_origins[:, 2:3]
    if descend:
        rel = -rel  # depth below the env origin: the same bookkeeping pays new depth instead of new height
    key = "_cheondung_foot_descend" if descend else "_cheondung_foot_climb"
    best = env.__dict__.get(key)
    if best is None or best.shape != rel.shape:
        best = torch.full_like(rel, floor)
    best = torch.where((env.episode_length_buf <= 1)[:, None], torch.full_like(best, floor), best)
    new = torch.where(standing, torch.maximum(best, rel), best)
    gain = (new - best).clamp(min=0.0, max=max_step).sum(dim=1)
    env.__dict__[key] = new
    return gain / env.step_dt * mask.float()


def lead_raise_gain(
    env: ManagerBasedRLEnv,
    scanner_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    tile_types: tuple = ("stairs_up", "climb_up"),
    min_wall: float = 0.12,
    window: tuple = (0.10, 0.40),
    half_width: float = 0.12,
    half_length: float = 0.28,
    floor: float = 0.02,
    cap: float = 0.12,
    min_command: float = 0.1,
) -> torch.Tensor:
    """StairsT2: new height by which the leading body end is raised in front of a wall [m/s], on ``tile_types`` only.

    Leading end = front for a forward command, rear for a backward command (no pay when the sideways command is the
    larger one). Its raise above the body centre is ``half_length`` x sin(body pitch toward that end). It counts only
    while the scan shows ground ahead (``window`` [m] from the base centre along the travel direction, within
    ``half_width``) that is more than ``min_wall`` above the ground under the base (mean within 0.15 m, as the climb
    tracker), i.e. the body end would meet the wall if it stayed level. Paid like climb_gain: only a new episode
    maximum between ``floor`` and ``cap`` earns something, so holding the pose or rearing again pays nothing; the
    episode sum is at most weight x (cap - floor).
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    lead = torch.sign(cmd[:, 0])
    moving = (torch.abs(cmd[:, 0]) > min_command) & (torch.abs(cmd[:, 0]) >= torch.abs(cmd[:, 1]))
    quat = asset.data.root_quat_w.torch
    x_axis = torch.zeros(quat.shape[0], 3, device=quat.device)
    x_axis[:, 0] = 1.0
    nose_up = math_utils.quat_apply(quat, x_axis)[:, 2]  # sin of the body pitch, nose up > 0
    raised = lead * nose_up * half_length
    hits = env.scene.sensors[scanner_cfg.name].data.ray_hits_w.torch  # (N, R, 3)
    pos = asset.data.root_pos_w.torch
    _, _, yaw = math_utils.euler_xyz_from_quat(quat)
    dx = hits[..., 0] - pos[:, None, 0]
    dy = hits[..., 1] - pos[:, None, 1]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    along = (c * dx + s * dy) * lead[:, None]
    side = -s * dx + c * dy
    ok = torch.isfinite(hits[..., 2])
    ahead = ok & (along > window[0]) & (along < window[1]) & (torch.abs(side) < half_width)
    under = ok & (torch.sqrt(dx * dx + dy * dy) < 0.15)
    z = hits[..., 2]
    wall_top = torch.where(ahead, z, torch.full_like(z, -1.0e6)).amax(dim=1)
    ground = torch.where(under, z, torch.zeros_like(z)).sum(dim=1) / under.sum(dim=1).clamp(min=1)
    at_wall = moving & ahead.any(dim=1) & under.any(dim=1) & (wall_top - ground > min_wall)
    best = env.__dict__.get("_cheondung_lead_raise")
    if best is None or best.shape != raised.shape:
        best = torch.full_like(raised, floor)
    best = torch.where(env.episode_length_buf <= 1, torch.full_like(best, floor), best)
    new = torch.where(at_wall, torch.maximum(best, raised.clamp(max=cap)), best)
    gain = (new - best).clamp(min=0.0)
    env.__dict__["_cheondung_lead_raise"] = new
    return gain / env.step_dt * mask.float()


def foot_reach_gain(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    scanner_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    tile_types: tuple = ("stairs_up", "climb_up"),
    window: tuple = (0.0, 0.30),
    half_width: float = 0.06,
    ground_radius: float = 0.06,
    min_wall: float = 0.08,
    margin: float = 0.04,
    floor: float = 0.03,
    max_step: float = 0.3,
    min_command: float = 0.1,
) -> torch.Tensor:
    """Jump1: new height reached by each foot tip in front of an edge [m/s, summed over the feet], on ``tile_types``.

    foot_climb_gain pays a foot only when it stands on the higher ground; nothing paid for lifting a foot most of the
    way up a wall, so a policy whose feet stop below the edge got no signal toward the edge (StairsT2 / T3 at
    22-24 cm). This term pays the foot tip's height itself, standing or in the air, while the scan shows an edge
    ahead of that foot: ground within ``window`` [m] along the travel direction (sign of the forward command) and
    ``half_width`` to the side that is more than ``min_wall`` above the ground under the foot (highest hit within
    ``ground_radius``). The height counts up to the edge plus ``margin`` only (no pay for swinging higher than
    needed). Paid like the climb gains: per foot the highest value above the env origin in this episode is kept
    (start ``floor``) and its increase is paid, so holding a foot up or lifting it again pays nothing and on a
    staircase every new step pays once. asset_cfg: the feet.
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene[asset_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS  # (N, F)
    cmd = env.command_manager.get_command(command_name)
    lead = torch.sign(cmd[:, 0])
    moving = torch.abs(cmd[:, 0]) > min_command
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w.torch)
    hits = env.scene.sensors[scanner_cfg.name].data.ray_hits_w.torch  # (N, R, 3)
    dx = hits[:, None, :, 0] - center[:, :, None, 0]  # (N, F, R)
    dy = hits[:, None, :, 1] - center[:, :, None, 1]
    c, s = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
    along = (c * dx + s * dy) * lead[:, None, None]
    side = -s * dx + c * dy
    z = hits[:, None, :, 2].expand_as(dx)
    ok = torch.isfinite(z)
    ahead = ok & (along > window[0]) & (along < window[1]) & (torch.abs(side) < half_width)
    under = ok & (torch.sqrt(dx * dx + dy * dy) < ground_radius)
    low = torch.full_like(z, -1.0e6)
    edge_top = torch.where(ahead, z, low).amax(dim=-1)  # (N, F)
    ground = torch.where(under, z, low).amax(dim=-1)
    at_edge = moving[:, None] & ahead.any(dim=-1) & under.any(dim=-1) & (edge_top - ground > min_wall)
    rel = torch.minimum(tip_z, edge_top + margin) - env.scene.env_origins[:, 2:3]
    best = env.__dict__.get("_cheondung_foot_reach")
    if best is None or best.shape != rel.shape:
        best = torch.full_like(rel, floor)
    best = torch.where((env.episode_length_buf <= 1)[:, None], torch.full_like(best, floor), best)
    new = torch.where(at_edge, torch.maximum(best, rel), best)
    gain = (new - best).clamp(min=0.0, max=max_step).sum(dim=1)
    env.__dict__["_cheondung_foot_reach"] = new
    return gain / env.step_dt * mask.float()


def _base_touch_force(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Largest contact force on the sensor bodies over the sensor history [N], per env (as mdp.illegal_contact)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_normal_forces_w_history.torch
    return torch.linalg.norm(f[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1).amax(dim=1)


def base_contact_climb(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    tile_types: tuple = ("stairs_up", "climb_up"),
    max_touch_s: float = 1.0,
    tip_gravity_z: float = -0.5,
) -> torch.Tensor:
    """StairsT3 termination: body contact ends the episode, except on ``tile_types`` where the body may touch.

    Off ``tile_types`` this is mdp.illegal_contact (any body contact above ``threshold`` [N]). On ``tile_types``
    (climbing tiles) a touch alone does not end the episode; it ends when the robot has tipped over (projected
    gravity z above ``tip_gravity_z``: more than 60 deg from upright) or when the body has been in contact for more
    than ``max_touch_s`` without a break (resting on the belly / stuck on an edge). The touch itself is charged by
    base_touch_cost.
    """
    touch = _base_touch_force(env, sensor_cfg) > threshold
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return touch
    steps = env.__dict__.get("_cheondung_base_touch_steps")
    if steps is None or steps.shape != touch.shape:
        steps = torch.zeros_like(touch, dtype=torch.long)
    steps = torch.where(env.episode_length_buf <= 1, torch.zeros_like(steps), steps)
    steps = torch.where(touch, steps + 1, torch.zeros_like(steps))
    env.__dict__["_cheondung_base_touch_steps"] = steps
    tipped = env.scene["robot"].data.projected_gravity_b.torch[:, 2] > tip_gravity_z
    return torch.where(mask, tipped | (steps.float() * env.step_dt > max_touch_s), touch)


def base_touch_cost(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    tile_types: tuple = ("stairs_up", "climb_up"),
    force_scale: float = 50.0,
    force_cap: float = 6.0,
) -> torch.Tensor:
    """StairsT3: cost of the body touching something, on ``tile_types`` only (elsewhere the touch ends the episode).

    Per step with a body contact above ``threshold`` [N]: 1 + min(force / ``force_scale``, ``force_cap``), so a light
    brush costs 1, a touch that carries half the robot's weight (~55 N) about 2, a hard hit up to 1 + force_cap.
    """
    force = _base_touch_force(env, sensor_cfg)
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    cost = 1.0 + (force / force_scale).clamp(max=force_cap)
    return torch.where((force > threshold) & mask, cost, torch.zeros_like(cost))


def pitch_over(
    env: ManagerBasedRLEnv, start_deg: float = 48.0, full_deg: float = 68.0, tile_types: tuple = ()
) -> torch.Tensor:
    """Jump2: cost of rearing up too far. 0 below ``start_deg`` of nose-up body pitch, linear to 1 at ``full_deg``.

    Pitch = atan2(-g_x, -g_z) of the projected gravity (+ = nose up; beyond 90 deg = on its back, cost 1).
    ``tile_types`` empty = every tile.
    """
    g = env.scene["robot"].data.projected_gravity_b.torch
    pitch = torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2]))
    cost = ((pitch - start_deg) / (full_deg - start_deg)).clamp(0.0, 1.0)
    mask = _tile_mask(env, tuple(tile_types))
    return cost if mask is None else torch.where(mask, cost, torch.zeros_like(cost))


def roll_over(
    env: ManagerBasedRLEnv, start_deg: float = 35.0, full_deg: float = 55.0, tile_types: tuple = ()
) -> torch.Tensor:
    """Jump5: cost of leaning sideways too far. 0 below ``start_deg`` of |body roll|, linear to 1 at ``full_deg``.

    Roll = atan2(g_y, -g_z) of the projected gravity. ``tile_types`` empty = every tile.
    """
    g = env.scene["robot"].data.projected_gravity_b.torch
    roll = torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2])).abs()
    cost = ((roll - start_deg) / (full_deg - start_deg)).clamp(0.0, 1.0)
    mask = _tile_mask(env, tuple(tile_types))
    return cost if mask is None else torch.where(mask, cost, torch.zeros_like(cost))


def tip_over_event(
    env: ManagerBasedRLEnv, tip_gravity_z: float = -0.5, tile_types: tuple = ("stairs_up", "climb_up")
) -> torch.Tensor:
    """Jump2: one-time charge for tipping over on ``tile_types`` (the tiles where base_contact_climb ends the episode
    on a tip-over instead of on the first body touch).

    Returns 1 / step_dt on a step with the robot tipped (projected gravity z above ``tip_gravity_z``, the same test as
    base_contact_climb, so the episode ends on that step and the charge is paid once): the term's weight is the
    total charge per tip-over. Elsewhere 0 (a body contact ends the episode there before the robot is tipped).
    """
    tipped = env.scene["robot"].data.projected_gravity_b.torch[:, 2] > tip_gravity_z
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (tipped & mask).float() / env.step_dt


def nose_dive(
    env: ManagerBasedRLEnv, start_deg: float = 30.0, full_deg: float = 50.0, tile_types: tuple = ()
) -> torch.Tensor:
    """Down2: cost of pitching the nose down too far. 0 below ``start_deg`` of nose-down body pitch, linear to 1 at
    ``full_deg`` (the mirror of pitch_over; pitch = atan2(-g_x, -g_z), + = nose up).

    On the down stairs the falls are forward nose dives that start at a step edge (pitch -22 deg at the edge, -39 deg
    half a second later), while the robots that get down keep the body within about -28 deg.
    ``tile_types`` empty = every tile.
    """
    g = env.scene["robot"].data.projected_gravity_b.torch
    pitch = torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2]))
    cost = ((-pitch - start_deg) / (full_deg - start_deg)).clamp(0.0, 1.0)
    mask = _tile_mask(env, tuple(tile_types))
    return cost if mask is None else torch.where(mask, cost, torch.zeros_like(cost))


def body_fall_event(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    tip_gravity_z: float = -0.5,
    tile_types: tuple = ("stairs_down", "climb_down"),
) -> torch.Tensor:
    """Down2: one-time charge for a fall on ``tile_types`` (tiles where any body contact ends the episode).

    Returns 1 / step_dt on a step with a body contact above ``threshold`` [N] (the test of the body-contact
    termination) or with the robot tipped over; the episode ends on that step, so the term's weight is the total
    charge per fall. Elsewhere 0.
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    touch = _base_touch_force(env, sensor_cfg) > threshold
    tipped = env.scene["robot"].data.projected_gravity_b.torch[:, 2] > tip_gravity_z
    return ((touch | tipped) & mask).float() / env.step_dt


def touchdown_velocity(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    back_weight: float = 1.0,
    ramp_steps: int = 0,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Foot velocity just before touchdown (S2R11): downward speed^2 + back_weight * backward speed^2.

    On the robot the front feet swing past the touchdown point and are pulled back and down onto the ground
    (approach 131-144 deg, backward 0.3-0.5 m/s, down 0.4-0.6 m/s); a soft landing sets the foot down while it still
    moves forward or straight down. At the policy step of the first contact the foot has already stopped, so the
    velocity of the previous policy step (kept on the env) is used. Backward = against the base heading, in the
    world frame (the ground). ``asset_cfg`` = feet bodies, ``sensor_cfg`` = the same feet on the contact sensor, in
    the same order. ``ramp_steps`` > 0 scales the cost from 0 to 1 over that many env steps after the (re)start.
    Only while a translation or rotation is commanded.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids]  # (N, F, 3)
    prev = env.__dict__.get("_touchdown_prev_vel")
    if prev is None or prev.shape != vel.shape:
        prev = vel.clone()
    first = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].float()  # (N, F)
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w.torch)
    v_fwd = prev[..., 0] * torch.cos(yaw)[:, None] + prev[..., 1] * torch.sin(yaw)[:, None]
    down = torch.clamp(-prev[..., 2], min=0.0)
    back = torch.clamp(-v_fwd, min=0.0)
    cost = torch.sum(first * (torch.square(down) + back_weight * torch.square(back)), dim=1)
    env.__dict__["_touchdown_prev_vel"] = vel.clone()
    _gait_stats_add(env, command_name, first, down=down, fwd=v_fwd)
    if ramp_steps > 0:
        cost = cost * min(float(env.common_step_counter) / float(ramp_steps), 1.0)
    return cost * _is_moving(env, command_name, lin_threshold, yaw_threshold)


def swing_apex_floor(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    min_height: float = 0.035,
    scale: float = 0.01,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Swing height floor (S2R11b): at each touchdown, ((min_height - apex) / scale)^2 if the swing apex was too low.

    Apex = highest foot-tip height during the swing minus the tip height at lift-off (the ground the foot left), so
    it works on stairs and slopes. Kept on the env per foot: lift-off height and running maximum. ``asset_cfg`` and
    ``sensor_cfg`` = the four feet in the same order. Only while a translation or rotation is commanded.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS
    st = env.__dict__.get("_cheondung_apex")
    if st is None or st["lift"].shape != tip_z.shape:
        st = {"lift": tip_z.clone(), "max": tip_z.clone()}
        env.__dict__["_cheondung_apex"] = st
    first = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].float()
    in_contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    apex = torch.maximum(st["max"], tip_z) - st["lift"]
    cost = torch.sum(first * torch.square(torch.clamp(min_height - apex, min=0.0) / scale), dim=1)
    _gait_stats_add(env, command_name, first, apex=apex)
    st["max"] = torch.where(in_contact, tip_z, torch.maximum(st["max"], tip_z))
    st["lift"] = torch.where(in_contact, tip_z, st["lift"])
    return cost * _is_moving(env, command_name, lin_threshold, yaw_threshold)


def swing_descent_near_ground(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    band: float = 0.03,
    ramp_steps: int = 0,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
    back_weight: float = 0.0,
    below_band: float = 0.0,
) -> torch.Tensor:
    """Downward foot speed in the last ``band`` metres of the swing (S2R11o): sum of w * down^2 over the swing feet.

    ``touchdown_velocity`` charges the speed at the single step before contact; the policy lowered that number by
    sweeping the foot backwards / lowering the swing instead of slowing the descent. This term charges the vertical
    speed over the whole final approach: w = 1 - h / band for a swing foot whose tip is h above the ground it lifted
    off from (w = 1 below it, 0 above the band), only while the tip moves down. On stairs the landing ground differs
    from the lift-off ground, so the band is only approximate there. ``asset_cfg`` and ``sensor_cfg`` = the four
    feet in the same order. ``ramp_steps`` > 0 scales the cost from 0 to 1 after the (re)start. Only while a
    translation or rotation is commanded.

    ``back_weight`` > 0 (S2R11p) adds back_weight * back^2 with the same band weight: back = foot speed against the
    commanded x direction (world frame, along the base heading; 0 while |commanded vx| < lin_threshold). With the
    descent charged alone the policy bought the slow descent with a backward sweep into the ground.

    ``below_band`` > 0 (Fix7): the weight also fades out below the lift-off level, w *= 1 - depth / below_band
    (0 from ``below_band`` metres below it on). With the default 0 (w = 1 all the way below) every step DOWN a stair
    is charged over its whole drop: recomputed from the stairs-down dumps of 2026-12-15 (scripts/stairs/
    descent_cost.py) the term costs 0.5-0.9 reward per second on 9.5-11.5 cm steps against 0.1-0.2 on the flat
    platform, and the policies answered by lowering the foot more and more slowly (0.74 -> 0.58 m/s; the first front
    foot over an edge hangs up to 0.9 s), which is how they fall there. Flat ground and steps up are unchanged.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS
    lift = env.__dict__.get("_cheondung_descent_lift")
    if lift is None or lift.shape != tip_z.shape:
        lift = tip_z.clone()
    in_contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    lift = torch.where(in_contact, tip_z, lift)
    env.__dict__["_cheondung_descent_lift"] = lift
    down = torch.clamp(-asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, 2], min=0.0)
    w = torch.clamp(1.0 - (tip_z - lift) / band, min=0.0, max=1.0) * (~in_contact).float()
    if below_band > 0.0:
        w = w * torch.clamp(1.0 - (lift - tip_z) / below_band, min=0.0, max=1.0)
    sq = torch.square(down)
    if back_weight > 0.0:
        vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids]
        _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w.torch)
        v_fwd = vel[..., 0] * torch.cos(yaw)[:, None] + vel[..., 1] * torch.sin(yaw)[:, None]
        cmd_x = env.command_manager.get_command(command_name)[:, 0]
        sign = torch.sign(cmd_x) * (torch.abs(cmd_x) > lin_threshold).float()
        sq = sq + back_weight * torch.square(torch.clamp(-v_fwd * sign[:, None], min=0.0))
    cost = torch.sum(w * sq, dim=1)
    if ramp_steps > 0:
        cost = cost * min(float(env.common_step_counter) / float(ramp_steps), 1.0)
    return cost * _is_moving(env, command_name, lin_threshold, yaw_threshold)



def touchdown_impact(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    steps: int = 3,
    max_speed: float = 3.0,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Descent speed of the foot into the ground from position differences (Fix2b): sum over touchdowns of v^2.

    ``touchdown_velocity`` charges the velocity sampled at the one policy step before contact. Policies trained on
    it lowered that sample (Fix1c 34100: 0.28-0.42 m/s) while the foot still came down at 0.6-0.8 m/s by position
    differences, in the sim and on the robot (the foot accelerates into the ground between the samples). Here
    v = the fastest drop of the foot tip height between two policy steps over the last ``steps`` steps up to the
    step of first contact, divided by the step time, i.e. the same number the robot log analysis uses
    (scripts/logan/gapdiag.py, vz by angle differences). ``asset_cfg`` and ``sensor_cfg`` = the four feet in the
    same order. Only while a translation or rotation is commanded.
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS
    hist = env.__dict__.get("_cheondung_impact_hist")
    if hist is None or hist.shape[1:] != tip_z.shape or hist.shape[0] != steps + 1:
        hist = tip_z.unsqueeze(0).repeat(steps + 1, 1, 1)
    hist = torch.cat((hist[1:], tip_z.unsqueeze(0)), dim=0)
    fresh = (env.episode_length_buf <= steps + 1)[None, :, None]
    hist = torch.where(fresh, tip_z.unsqueeze(0), hist)  # no drop across a reset
    env.__dict__["_cheondung_impact_hist"] = hist
    drop = torch.clamp((hist[:-1] - hist[1:]).max(dim=0).values / env.step_dt, min=0.0, max=max_speed)
    first = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].float()
    _gait_stats_add(env, command_name, first, impact=drop)
    cost = torch.sum(first * torch.square(drop), dim=1)
    return cost * _is_moving(env, command_name, lin_threshold, yaw_threshold)


def swing_target_rate_near_ground(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    action_name: str = "joint_pos",
    band: float = 0.03,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Speed of the hip / knee joint targets of a swing leg whose foot is about to land (Fix2b).

    The landing of the soft-landing policies is steered by a target path that dives far below the ground just
    before contact (Fix1c 34100: target path 1.0-1.35 m/s down, knee target 14-20 deg past the joint in the sim and
    26-39 deg on the robot), so the real touchdown speed depends on how far the leg lags its target, which is
    where sim and robot differ. Cost = sum over swing feet of w * (hip target speed^2 + knee target speed^2)
    [rad^2/s^2], w = 1 - h / band for a foot tip h above the ground it lifted off from, only while the tip moves
    down. Target speed = action change per policy step * action scale / step time. ``asset_cfg`` and
    ``sensor_cfg`` = the four feet in the same order (FL, FR, RL, RR).
    """
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_SPHERE_CENTER, device=pos.device).expand(pos.shape[0], pos.shape[1], 3)
    center = pos + math_utils.quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)
    tip_z = center[..., 2] - FOOT_SPHERE_RADIUS
    st = env.__dict__.get("_cheondung_tgt_rate")
    if st is None or st["lift"].shape != tip_z.shape:
        term = env.action_manager.get_term(action_name)
        names = list(getattr(term, "_joint_names", None) or asset.joint_names)
        legs = [asset.body_names[i].split("_")[0] for i in asset_cfg.body_ids]
        idx = torch.tensor([[names.index(f"{leg}_hip_joint"), names.index(f"{leg}_knee_joint")] for leg in legs],
                           device=pos.device)
        scale = getattr(term, "_scale", 0.25)
        if isinstance(scale, torch.Tensor):
            scale = scale[..., idx] if scale.dim() > 0 else float(scale)
        st = {"lift": tip_z.clone(), "idx": idx, "scale": scale}
        env.__dict__["_cheondung_tgt_rate"] = st
    in_contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    st["lift"] = torch.where(in_contact, tip_z, st["lift"])
    moving_down = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, 2] < 0.0
    w = torch.clamp(1.0 - (tip_z - st["lift"]) / band, min=0.0, max=1.0) * (~in_contact & moving_down).float()
    am = env.action_manager
    rate = (am.action[:, st["idx"]] - am.prev_action[:, st["idx"]]) * st["scale"] / env.step_dt  # (N, F, 2)
    cost = torch.sum(w * torch.sum(torch.square(rate), dim=-1), dim=1)
    return cost * _is_moving(env, command_name, lin_threshold, yaw_threshold)


def stall_tracking_cut(
    env: ManagerBasedRLEnv,
    term_names: tuple,
    tile_types: tuple = ("stairs_up", "climb_up"),
    command_name: str = "base_velocity",
    keep: float = 0.5,
    start_s: float = 2.0,
    full_s: float = 4.0,
    min_gain: float = 0.03,
    min_command: float = 0.1,
) -> torch.Tensor:
    """Jump9: part of the command tracking pay taken back while a robot makes no climbing progress, on ``tile_types``.

    The tracking terms pay a robot that stands in front of a step about 85 % of what they pay while it climbs (yaw and
    sideways tracking are perfect when nothing moves). This term returns (1 - f) x the sum of the weighted terms in
    ``term_names``; used with weight -1 the tracking pay becomes f x its normal value, f = 1 until ``start_s`` seconds
    after the last progress, then falling linearly to ``keep`` at ``full_s``.

    Progress = a new episode best by ``min_gain`` [m] of the outward distance of the base from the tile centre (the
    stairs_up and climb_up tiles are pits: outward is up) or of the summed standing heights of the feet (the memory of
    foot_climb_gain, which must be an active term listed before this one). Turning round or walking about inside the
    pit is no progress. With a zero command (below ``min_command`` [m/s]) the clock does not run.
    """
    mask = _tile_mask(env, tuple(tile_types))
    if mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    out = (env.scene["robot"].data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]).abs().amax(dim=1)
    feet = env.__dict__.get("_cheondung_foot_climb")
    feet = torch.zeros_like(out) if feet is None else feet.sum(dim=1)
    st = env.__dict__.get("_cheondung_stall")
    if st is None or st["out"].shape != out.shape:
        st = {"out": out.clone(), "feet": feet.clone(), "t": torch.zeros_like(out)}
        env.__dict__["_cheondung_stall"] = st
    new = env.episode_length_buf <= 1
    st["out"] = torch.where(new, out, st["out"])
    st["feet"] = torch.where(new, feet, st["feet"])
    up_out = out > st["out"] + min_gain
    up_feet = feet > st["feet"] + min_gain
    st["out"] = torch.where(up_out, out, st["out"])
    st["feet"] = torch.where(up_feet, feet, st["feet"])
    idle = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) < min_command
    st["t"] = torch.where(new | up_out | up_feet | idle, torch.zeros_like(out), st["t"] + env.step_dt)
    cut = (1.0 - keep) * ((st["t"] - start_s) / (full_s - start_s)).clamp(0.0, 1.0)
    pay = torch.zeros_like(out)
    for name in term_names:
        cfg = env.reward_manager.get_term_cfg(name)
        pay = pay + cfg.weight * cfg.func(env, **cfg.params)
    return cut * pay * mask.float()


def vx_shortfall(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    min_command: float = 0.3,
    cap: float = 1.0,
    tile_types: tuple = ("flat", "rough"),
) -> torch.Tensor:
    """Flat1: forward speed missing against the command [m/s], on ``tile_types``.

    max(commanded vx - body-frame vx, 0), capped at ``cap``, for forward commands above ``min_command``. The
    exponential tracking terms are nearly flat once the robot is 0.3-0.4 m/s short (29600 walks 0.62 m/s at a
    1.0 m/s command on the corrected model), so they do not pull it to the commanded speed; this linear term does.
    ``tile_types`` empty = every tile.
    """
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = env.scene["robot"].data.root_lin_vel_b.torch[:, 0]
    short = torch.where(cmd > min_command, (cmd - vx).clamp(0.0, cap), torch.zeros_like(cmd))
    mask = _tile_mask(env, tuple(tile_types)) if tile_types else None
    return short if mask is None else torch.where(mask, short, torch.zeros_like(short))


def speed_command_levels(
    env: ManagerBasedRLEnv,
    env_ids,
    command_name: str = "base_velocity",
    start: float = 1.0,
    top: float = 2.0,
    step: float = 0.1,
    ratio_up: float = 0.8,
    band: float = 0.8,
    window: int = 2400,
    min_envs: int = 32,
    tile_types: tuple = (),
) -> dict[str, float]:
    """Flat1 curriculum: raise the forward speed limit of the fast tiles while the robots keep up with it.

    The limit is the command term's ``fast_vx_max`` (vx range on the fast tile types), starting at ``start``. Each
    call (a reset of some envs, nearly every step with thousands of envs) takes the envs that are commanded at least
    ``band`` x the limit forward and stores the mean of body-frame vx / commanded vx. After ``window`` calls the
    average is compared with ``ratio_up``: at or above it the limit grows by ``step``, up to ``top``; it is never
    lowered. The state is not saved in checkpoints (a resumed run starts at ``start``).
    """
    term = env.command_manager.get_term(command_name)
    st = env.__dict__.get("_cheondung_speed_levels")
    if st is None:
        st = {"limit": float(start), "sum": 0.0, "n": 0, "calls": 0, "ratio": 0.0}
        env.__dict__["_cheondung_speed_levels"] = st
        term.cfg.fast_vx_max = st["limit"]
    if env.common_step_counter > 0:
        cmd = term.command[:, 0]
        sel = cmd >= band * st["limit"]
        mask = _tile_mask(env, tuple(tile_types)) if tile_types else None  # Flat2: judge the gate on these tiles only
        if mask is not None:
            sel = sel & mask
        if int(sel.sum().item()) >= min_envs:
            vx = env.scene["robot"].data.root_lin_vel_b.torch[:, 0]
            st["sum"] += float((vx[sel] / cmd[sel]).mean().item())
            st["n"] += 1
        st["calls"] += 1
        if st["calls"] >= window:
            if st["n"] >= window // 4:
                st["ratio"] = st["sum"] / st["n"]
                if st["ratio"] >= ratio_up and st["limit"] < top - 1e-6:
                    st["limit"] = min(st["limit"] + step, top)
                    term.cfg.fast_vx_max = st["limit"]
            st["sum"], st["n"], st["calls"] = 0.0, 0, 0
    return {"limit": st["limit"], "ratio": st["ratio"]}
