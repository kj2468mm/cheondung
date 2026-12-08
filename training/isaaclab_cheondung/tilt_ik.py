"""The old IK tilt mode of the Cheondung controller (can_do_lg_sync_clean.py, 2026-10-19) in torch (TY2).

tilt_targets(): the IK code's foot targets for a body pose (roll, pitch, yaw about the base origin, height
offset) in its leg frame [mm] (x forward, y down from the hip axis, z outward), feet planted;
ik_wpos(): its leg inverse kinematics (_ik_send, link lengths l1..l4 and the code clamps) -> code angles [deg];
wpos_to_q(): code angles -> URDF joint angles in the policy order (FL, FR, RL, RR) x (roll, hip, knee)
(rl_io.py: wpos0 = deg(q_hip) + 71, wpos1 = 90 - deg(q_knee), wpos2 = side * deg(q_roll), side +1 left).

Angle convention (checked against the Pi forward kinematics rl_odo.foot_pos): with the training-frame command
(roll + right side down, pitch + nose down, yaw + body turned left over the feet, height + up) the IK feet are the
standing feet seen from the rotated body, i.e. the IK code's til_r / til_p / til_y equal the training command.
"""

from __future__ import annotations

import math

import torch

L1, L2, L3, L4 = 110.0, 95.0, 100.0, 83.25            # IK link lengths [mm]
PRE_X, PRE_Y, PRE_Z = -20.0, 240.0, 75.0              # neutral foot target [mm] (pre_x, pre_y, pre_z)
AXL_X, AXL_Z = 301.5 / 2, 99.0 / 2                    # hip mount offsets [mm]
# policy leg order FL, FR, RL, RR -> IK leg mount (x forward, z left)
MOUNT = ((AXL_X, AXL_Z), (AXL_X, -AXL_Z), (-AXL_X, AXL_Z), (-AXL_X, -AXL_Z))
SIDE = (1.0, -1.0, 1.0, -1.0)
W0_LIM, W1_LIM, W2_LIM = (-45.0, 179.0), (22.0, 134.0), (-35.0, 35.0)
POSE_TAU = 0.05            # s, IK pose follow time constant (pose_follow)
POSE_V_MAX = 400.0         # mm/s, foot speed cap while following (common scale for all legs)


def tilt_targets(cmd: torch.Tensor) -> torch.Tensor:
    """cmd [N, 4] = roll, pitch, yaw [rad], height [m] -> IK foot targets [N, 4, 3] in mm (leg frame)."""
    r, p, yw, h = cmd[:, 0:1], cmd[:, 1:2], cmd[:, 2:3], cmd[:, 3:4] * 1000.0
    cr, sr, cp, sp, cy, sy = torch.cos(r), torch.sin(r), torch.cos(p), torch.sin(p), torch.cos(yw), torch.sin(yw)
    dev, dt = cmd.device, cmd.dtype
    bx = torch.tensor([m[0] for m in MOUNT], device=dev, dtype=dt)[None]
    bz = torch.tensor([m[1] for m in MOUNT], device=dev, dtype=dt)[None]
    sg = torch.sign(bz)
    px = bx + PRE_X
    py = torch.full_like(px, PRE_Y)
    pz = bz + sg * PRE_Z
    x, z = cy * px + sy * pz, -sy * px + cy * pz
    x, y = cp * x + sp * py, -sp * x + cp * py
    y, z = cr * y + sr * z, -sr * y + cr * z
    return torch.stack((x - bx, y + h, (z - bz) * sg), dim=-1)


def ik_wpos(f: torch.Tensor) -> torch.Tensor:
    """IK foot targets [..., 3] (mm) -> code angles wpos0, wpos1, wpos2 [deg] with the code clamps."""
    x, y, z = f[..., 0], f[..., 1], f[..., 2]
    r2 = z * z + y * y
    a = torch.sqrt(torch.clamp(r2 - L4 * L4, min=1.0))
    d = torch.sqrt(x * x + a * a)
    k = -L3 - L1
    sv = torch.clamp((x * x + a * a - L2 * L2 + k * k) / (-2.0 * k * d), -1.0, 1.0)
    th1 = torch.asin(sv) - torch.atan2(x, a)
    cv = (L3 * L3 + L2 * L2 - ((x - torch.cos(th1) * L1) ** 2 + (a - torch.sin(th1) * L1) ** 2)) / (2.0 * L2 * L3)
    w1 = torch.rad2deg(torch.acos(torch.clamp(cv, -1.0, 1.0)))
    w0 = torch.rad2deg(th1)
    s2 = torch.clamp(a / torch.sqrt(torch.clamp(r2, min=1e-6)), max=1.0)
    w2 = torch.rad2deg(torch.atan2(z, y) + torch.asin(s2)) - 90.0
    w0 = torch.clamp(w0, *W0_LIM)
    w1 = torch.clamp(w1, *W1_LIM)
    w2 = torch.clamp(w2, *W2_LIM)
    return torch.stack((w0, w1, w2), dim=-1)


def wpos_to_q(w: torch.Tensor) -> torch.Tensor:
    """Code angles [N, 4, 3] -> URDF joint angles [N, 12] (roll, hip, knee per leg, policy order)."""
    side = torch.tensor(SIDE, device=w.device, dtype=w.dtype)[None]
    q_roll = torch.deg2rad(w[..., 2]) * side
    q_hip = torch.deg2rad(w[..., 0] - 71.0)
    q_knee = torch.deg2rad(90.0 - w[..., 1])
    return torch.stack((q_roll, q_hip, q_knee), dim=-1).reshape(w.shape[0], 12)


def ik_q(feet: torch.Tensor) -> torch.Tensor:
    """IK foot targets [N, 4, 3] (mm) -> URDF joint angles [N, 12]."""
    return wpos_to_q(ik_wpos(feet))


def follow(cur: torch.Tensor, tg: torch.Tensor, dt: float) -> torch.Tensor:
    """One pose_follow step: first-order approach (POSE_TAU) with one foot speed cap for all legs."""
    k = 1.0 - math.exp(-dt / POSE_TAU)
    s = (tg - cur) * k
    worst = torch.linalg.norm(s, dim=-1).amax(dim=1, keepdim=True)            # [N, 1]
    cap = POSE_V_MAX * dt
    g = torch.where(worst > cap, cap / worst.clamp_min(1e-9), torch.ones_like(worst))
    return cur + s * g[..., None]
