"""Emote task for Cheondung: reference motions, command and rewards.

Three emotes (KJ 2026-11-26, key poses solved on the URDF: joint limits, base-leg collision, CoM inside the
support polygon; see claude/cheondung_emotes_plan_2026-11-26.md):
  0 wave : weight to the right-rear, FL steps to the body centre line, chest up 10 deg, FR paw up (foot ~42 cm),
           FR roll +-23 deg x3, then the same steps back
  1 bow  : play bow (chest down 24 deg, feet in place), rear end wiggles +-6 deg yaw about the front hips x3, up
  2 sit  : dog sit (KJ 2026-11-26, "recommended 1"): the feet are gathered with two diagonal steps (front feet 12.2 cm
           back, rear feet 12.2 cm forward), then the body sits back over the rear toes until the rear foot links lie
           flat, the rear legs are folded with the shanks on the ground and the rump rests on the floor; body 39 deg
           nose-up, front legs straight down. Held while the hold flag is on; on release the same timeline runs
           backwards (stand up, steps back out)

Joint angles are URDF angles (0 = CAD standing pose) in policy order FL, FR, RL, RR x (roll, hip, knee); base pose
= [x, y, z, roll, pitch, yaw] relative to the stance at the emote start (x / y / yaw in the start heading frame,
pitch + = nose down, as base_tf(R = Rz Ry Rx)).

Command seen by the policy (7): [one-hot emote (3), phase, sin(pi phase), cos(pi phase), hold]. One-shot emotes run
phase 0 -> 1 over their duration; the sit phase is the sitting progress (0 standing .. 1 seated), it stays at 1
while hold = 1 and runs back to 0 after release. All zeros = stand still. The Pi builds the same vector from its
clock and the controller button.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .cheondung_cfg import ACTUATED_JOINTS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

STANDING_HEIGHT = 0.245
D2R = math.pi / 180.0
N_EMOTE = 3
WAVE, BOW, SIT = 0, 1, 2
EMOTE_NAMES = ("wave", "bow", "sit")


def _q(fl, fr, rl, rr):
    return [a * D2R for leg in (fl, fr, rl, rr) for a in leg]


def _b(x=0.0, y=0.0, z=STANDING_HEIGHT, roll=0.0, pitch=0.0, yaw=0.0):
    return [x, y, z, roll * D2R, pitch * D2R, yaw * D2R]


# key poses (URDF, see the emote plan)
STAND = (_q((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), _b())
_PRE_B = _b(-0.03, -0.01, 0.24)  # weight on FR / RL / RR (CoM 3.2 cm inside with FL lifted)
W_PRE = (_q((2, -8, 2), (3, -8, 7), (2, -8, 2), (3, -8, 7)), _PRE_B)
W_FLUP = (_q((3, -10, 26), (3, -8, 7), (2, -8, 2), (3, -8, 7)), _PRE_B)  # FL 4 cm up in place
W_FLMID = (_q((-18, 8, 42), (3, -8, 7), (2, -8, 2), (3, -8, 7)), _PRE_B)  # FL 5 cm up, halfway to the centre
W_FLSET = (_q((-23, 4, 11), (3, -8, 7), (2, -8, 2), (3, -8, 7)), _PRE_B)  # FL down 1.5 cm from the centre line
W_SHIFT = (_q((-27, 12, -14), (-4, 4, -29), (-6, -4, 18), (-5, -4, 9)), _b(-0.05, 0.02, 0.25, pitch=-10))
W_UP = (_q((-27, 12, -14), (0, -109, -43), (-6, -4, 18), (-5, -4, 9)), W_SHIFT[1])
W_OUT = (_q((-27, 12, -14), (23, -109, -43), (-6, -4, 18), (-5, -4, 9)), W_SHIFT[1])
W_IN = (_q((-27, 12, -14), (-23, -109, -43), (-6, -4, 18), (-5, -4, 9)), W_SHIFT[1])
B_BOW = (_q((0, -21, 62), (0, -21, 62), (0, -18, -20), (0, -18, -20)), _b(0.0, 0.0, 0.21, pitch=24))
B_L = (_q((0, -27, 62), (1, -16, 61), (7, -18, -29), (8, -17, -15)), _b(0.0008, -0.0144, 0.21, pitch=24, yaw=6))
B_R = (_q((-1, -16, 61), (0, -27, 62), (-8, -17, -15), (-7, -18, -29)), _b(0.0008, 0.0144, 0.21, pitch=24, yaw=-6))
# sit (solved on the URDF: feet fixed on the ground between steps, joint limits, base-leg and front-rear leg
# collisions; seated: contacts front feet + flat rear foot links + rear shanks + rump, CoM 12.0 cm inside,
# static joint torques <= 1.4 N m, <= 2.6 N m if the rump carries nothing)
S_SWA = (_q((0, 22, 12), (0, 6, -1), (0, 5, 12), (0, -14, 37)), _b(0.007, 0.0, 0.235, pitch=-4))  # FL + RR swing, 4 cm up
S_PAIRA = (_q((0, 46, -42), (0, 12, -2), (0, 11, 24), (0, -23, 17)), _b(0.015, 0.0, 0.225, pitch=-8))  # FL back, RR forward
S_SWB = (_q((0, 48, -42), (0, 29, 10), (0, -1, 58), (0, -23, 23)), _b(0.015, 0.0, 0.220, pitch=-10))  # FR + RL swing
S_GATHER = (_q((0, 50, -41), (0, 50, -41), (0, -22, 29), (0, -22, 29)), _b(0.015, 0.0, 0.215, pitch=-12))  # feet gathered
S_BACKMID = (_q((0, 40, -15), (0, 40, -15), (0, -34, 34), (0, -34, 34)), _b(-0.043, 0.0, 0.195, pitch=-21))  # sitting back
S_BACK = (_q((0, 31, -4), (0, 31, -4), (0, -44, 25), (0, -44, 25)), _b(-0.100, 0.0, 0.175, pitch=-30))  # rear feet flat
S_SIT = (_q((0, 41, -30), (0, 41, -30), (0, -35, 30), (0, -35, 30)), _b(-0.106, 0.0, 0.190, pitch=-39))  # seated, rump down

# timelines: (time [s], key pose); cosine easing between keys
WAVE_TL = [(0.0, STAND), (0.5, W_PRE), (0.75, W_FLUP), (1.0, W_FLMID), (1.25, W_FLSET), (1.75, W_SHIFT),
           (2.25, W_UP), (2.55, W_OUT), (2.85, W_IN), (3.15, W_OUT), (3.45, W_IN), (3.75, W_OUT), (4.05, W_IN),
           (4.35, W_UP), (4.85, W_SHIFT), (5.35, W_FLSET), (5.6, W_FLMID), (5.85, W_FLUP), (6.1, W_PRE), (6.6, STAND)]
WAVE_AIR = ((0, 0.6, 1.3), (1, 1.95, 4.65), (0, 5.3, 5.95))  # (foot index FL=0 / FR=1, from, to) off the ground [s]
WAVE_SWING = (2.25, 4.35)  # FR paw up and waving (roll +-23 deg, W_OUT / W_IN) [s]
# Wave 7 (KJ 2026-12-02): the free-standing E6 wave fell toward the lifted FR corner while the FL roll target ran
# away (FL roll asked for up to 21 N m). FL now steps to 7.0 cm left of the centre line instead of 3.4 cm (foot
# sphere centre), so the FL leg stands more upright: FL roll -20 deg instead of -27 deg while the paw is up, static
# FL roll torque 0.16 N m instead of 1.4 N m. The body shifts 6 cm back / 2.5 cm left (was 5 / 2) so the CoM margin
# in the FL-RL-RR triangle stays 71 mm (was 73 mm). Solved on the URDF like the E1 keys (feet planted, joint limits,
# no ground penetration, no leg-base / leg-leg collision). Same timing, air windows and FR paw keys as WAVE_TL.
_W7_B = _b(-0.06, 0.025, 0.25, pitch=-10)
W7_FLMID = (_q((-7.2, -1.5, 39.9), (3, -8, 7), (2, -8, 2), (3, -8, 7)), _PRE_B)  # FL 5 cm up, halfway to the new spot
W7_FLSET = (_q((-13.9, 4.0, 9.7), (3, -8, 7), (2, -8, 2), (3, -8, 7)), _PRE_B)  # FL down 7 cm left of the centre line
W7_SHIFT = (_q((-20.1, 9.4, -11.8), (-5.0, 2.6, -31.8), (-7.3, -6.8, 18.2), (-6.2, -6.3, 6.7)), _W7_B)
W7_UP = (_q((-20.1, 9.4, -11.8), (0, -109, -43), (-7.3, -6.8, 18.2), (-6.2, -6.3, 6.7)), _W7_B)
W7_OUT = (_q((-20.1, 9.4, -11.8), (23, -109, -43), (-7.3, -6.8, 18.2), (-6.2, -6.3, 6.7)), _W7_B)
W7_IN = (_q((-20.1, 9.4, -11.8), (-23, -109, -43), (-7.3, -6.8, 18.2), (-6.2, -6.3, 6.7)), _W7_B)
WAVE7_TL = [(0.0, STAND), (0.5, W_PRE), (0.75, W_FLUP), (1.0, W7_FLMID), (1.25, W7_FLSET), (1.75, W7_SHIFT),
            (2.25, W7_UP), (2.55, W7_OUT), (2.85, W7_IN), (3.15, W7_OUT), (3.45, W7_IN), (3.75, W7_OUT), (4.05, W7_IN),
            (4.35, W7_UP), (4.85, W7_SHIFT), (5.35, W7_FLSET), (5.6, W7_FLMID), (5.85, W_FLUP), (6.1, W_PRE),
            (6.6, STAND)]
FR_JOINTS = (3, 4, 5)  # FR roll, hip, knee in the policy joint order
FL_JOINTS = (0, 1, 2)  # FL roll, hip, knee in the policy joint order
WAVE_FL_SET = (1.25, 5.35)  # FL planted at its wave spot (W_FLSET .. W_FLSET on the way back) [s]
FR_ROLL = 3
BOW_TL = [(0.0, STAND), (0.8, B_BOW), (1.05, B_L), (1.3, B_R), (1.55, B_L), (1.8, B_R), (2.05, B_L), (2.3, B_R),
          (2.5, B_BOW), (3.3, STAND)]
SIT_TL = [(0.0, STAND), (0.3, S_SWA), (0.55, S_PAIRA), (0.9, S_SWB), (1.15, S_GATHER), (1.6, S_BACKMID),
          (2.0, S_BACK), (2.6, S_SIT)]  # indexed by sit_phase * SIT_TIME (runs backwards on release)
SIT_TIME = SIT_TL[-1][0]  # sit down / stand up [s]
SIT_AIR = ((0, 0.1, 0.5), (3, 0.1, 0.5), (1, 0.7, 1.1), (2, 0.7, 1.1))  # (foot FL0 FR1 RL2 RR3, from, to) [timeline s]
SIT_REST_T = 1.5  # from here on the rear shanks and the rump may touch the ground [timeline s]
# E3 stage 1: in-place half sit (no gathering steps): 28 deg nose-up, rump 6.6 cm above the ground, feet stay put
S_SIT_INPLACE = (_q((0, 29, -26), (0, 29, -26), (0, 46, 64), (0, 46, 64)), _b(0.0, 0.0, 0.21, pitch=-28))
SIT_TL_INPLACE = [(0.0, STAND), (1.5, S_SIT_INPLACE)]
# lie down (KJ 2026-12-01, solved on the URDF like the sit: feet stay where they stood, the body moves back and down,
# all four legs fold forward; joint limits, ground penetration, base-leg / leg-leg collisions, CoM inside the
# support polygon checked at every key; lying: 4 hip modules + 4 shanks + 4 feet on the ground, base 11 mm above it,
# CoM 15 cm inside; static joint torques <= 3.1 N m). Runs in the sit slot (sit_profile "lie"): held while the
# button is held, the same timeline backwards on release. Knee keys 67 deg (limit 68).
L_K1 = (_q((0, -27, 48), (0, -27, 48), (0, -27, 48), (0, -27, 48)), _b(-0.08, 0.0, 0.160))
L_K2 = (_q((0, -46, 67), (0, -46, 67), (0, -46, 67), (0, -46, 67)), _b(-0.12, 0.0, 0.105))
L_K3 = (_q((0, -55, 63), (0, -55, 63), (0, -60, 67), (0, -60, 67)), _b(-0.14, 0.0, 0.078, pitch=-4))  # rump first
L_LIE = (_q((0, -74, 67), (0, -74, 67), (0, -74, 67), (0, -74, 67)), _b(-0.15, 0.0, 0.048))
LIE_TL = [(0.0, STAND), (0.8, L_K1), (1.4, L_K2), (1.9, L_K3), (2.6, L_LIE)]
LIE_TIME = LIE_TL[-1][0]
# Lie 3 (KJ 2026-12-03): lying pose raised 7 mm (body 0.055 m, feet unchanged, solved on the URDF): shanks and feet
# carry the body, hip modules 7 mm / thighs 12 mm / base 19 mm above the ground (the 0.048 m pose left the base 12 mm
# and the thighs 5 mm up, inside the collision hulls).
L_LIE_HI = (_q((0, -72.1, 65.1), (0, -72.1, 65.1), (0, -72.1, 65.1), (0, -72.1, 65.1)), _b(-0.15, 0.0, 0.055))
LIE_HI_TL = [(0.0, STAND), (0.8, L_K1), (1.4, L_K2), (1.9, L_K3), (2.6, L_LIE_HI)]


def _lie_scaled(tl, depth):
    """Depth curriculum: every key pose blended from STAND toward itself by ``depth`` (joints and base pose)."""
    if depth >= 1.0:
        return tl
    sq, sb = STAND
    return [(t, ([a + depth * (v - a) for a, v in zip(sq, kq)], [a + depth * (v - a) for a, v in zip(sb, kb)]))
            for t, (kq, kb) in tl]
# Lie 4 (2026-12-03): the Lie 3 blends (joints and base pose mixed linearly from STAND) are not reachable poses (feet
# 7-26 mm below the ground and 3 cm forward), so stage b never converged. The depth curriculum now follows the real
# key path: keys above the target height stay as they are, the rest are replaced by the pose on the path at the target
# height (base pose interpolated along the key path by height, joints solved by IK with the feet on their stand
# positions; URDF-checked: feet on the ground, knee <= 67.5 deg, CoM 52 / 24 mm inside the feet, static torques
# <= 2.6 N m, no base-leg contact). Key = depth as a fraction of the height drop to L_LIE_HI.
LIE_HI_CUT = {
    0.55: (_q((0, -32.7, 56.4), (0, -32.7, 56.4), (0, -32.7, 56.4), (0, -32.7, 56.4)), _b(-0.0942, 0.0, 0.1405)),
    0.75: (_q((0, -46.8, 66.8), (0, -46.8, 66.8), (0, -47.0, 67.5), (0, -47.0, 67.5)),
           _b(-0.1219, 0.0, 0.1025, pitch=-0.37)),
}


def _lie_cut(tl, depth):
    """Depth curriculum on the real key path: keys below the cut height are replaced by the cut pose."""
    if depth >= 1.0:
        return tl
    key = LIE_HI_CUT[round(depth, 2)]
    z = key[1][2]
    return [(t, k if k[1][2] >= z - 1e-6 else key) for t, k in tl]


LIE_REST_T = 2.0  # from here on the hip modules and the shanks may touch the ground [timeline s]


def _tables(tl, device):
    t = torch.tensor([k[0] for k in tl], device=device)
    q = torch.tensor([k[1][0] for k in tl], device=device)
    b = torch.tensor([k[1][1] for k in tl], device=device)
    return t, q, b


def _interp(t_keys, vals, t):
    """Cosine-eased interpolation of vals (K, D) at times t (N,) -> (N, D)."""
    t = torch.clamp(t, t_keys[0], t_keys[-1])
    i = torch.clamp(torch.searchsorted(t_keys, t, right=True) - 1, 0, len(t_keys) - 2)
    t0, t1 = t_keys[i], t_keys[i + 1]
    a = torch.clamp((t - t0) / (t1 - t0), 0.0, 1.0)
    a = 0.5 - 0.5 * torch.cos(math.pi * a)
    return vals[i] + (vals[i + 1] - vals[i]) * a.unsqueeze(1)


class EmoteCommand(CommandTerm):
    """Schedules emotes and provides the reference pose; the policy sees only the 7-value command."""

    cfg: "EmoteCommandCfg"
    _lie_tabs: list = []

    def __init__(self, cfg: "EmoteCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self._jids = self.robot.find_joints(ACTUATED_JOINTS, preserve_order=True)[0]
        n, dev = self.num_envs, self.device
        self.mode = torch.full((n,), -1, dtype=torch.long, device=dev)  # -1 idle
        self.t = torch.zeros(n, device=dev)  # time in the current emote / idle
        self.idle_len = torch.zeros(n, device=dev)
        self.hold = torch.zeros(n, device=dev)
        self.hold_len = torch.zeros(n, device=dev)
        self.sit_phase = torch.zeros(n, device=dev)
        self.yaw_ref = torch.zeros(n, device=dev)
        self.xy_ref = torch.zeros(n, 2, device=dev)
        self.cmd = torch.zeros(n, 7, device=dev)
        self.q_ref = torch.zeros(n, 12, device=dev)
        self.b_ref = torch.zeros(n, 6, device=dev)
        self.air = torch.zeros(n, 4, dtype=torch.bool, device=dev)  # feet expected off the ground
        self._wave = _tables(WAVE7_TL if cfg.wave_profile == "wave7" else WAVE_TL, dev)
        self._bow = _tables(BOW_TL, dev)
        if cfg.sit_profile == "lie":  # lie down in the sit slot (2026-12-01)
            if cfg.lie_curriculum:  # Lie 4: depth stages on the key path, switched by training iteration
                self._lie_tabs = [(it, _tables(_lie_cut(LIE_HI_TL, d), dev), d) for it, d in cfg.lie_curriculum]
                tl = None
            else:
                tl = _lie_scaled(LIE_HI_TL if cfg.lie_pose == "high" else LIE_TL, cfg.lie_depth)
            sit_tab = self._lie_tabs[0][1] if tl is None else _tables(tl, dev)
            self._sit, self._sit_time, self._sit_air, self._sit_rest = sit_tab, LIE_TIME, (), LIE_REST_T
        elif cfg.sit_inplace:  # E3 stage 1
            self._sit, self._sit_time, self._sit_air, self._sit_rest = _tables(SIT_TL_INPLACE, dev), 1.5, (), 1.0e9
        elif cfg.sit_until > 0.0:  # stage split: the gathered dog sit timeline cut at sit_until (gather only first)
            tl = [k for k in SIT_TL if k[0] <= cfg.sit_until + 1e-6]
            st = tl[-1][0]
            air = tuple((f, t0, min(t1, st)) for f, t0, t1 in SIT_AIR if t0 < st)
            self._sit, self._sit_time, self._sit_air, self._sit_rest = _tables(tl, dev), st, air, SIT_REST_T
        else:
            self._sit, self._sit_time, self._sit_air, self._sit_rest = _tables(SIT_TL, dev), SIT_TIME, SIT_AIR, SIT_REST_T
        self._stand_q, self._stand_b = self._sit[1][0], self._sit[2][0]
        self.rest_ok = torch.zeros(n, dtype=torch.bool, device=dev)  # sitting: shank / rump contact allowed
        self._lie_stage = 0
        self._prob = torch.tensor(cfg.emote_probs, device=dev)
        for k in ("err_q", "err_ori", "err_h"):
            self.metrics[k] = torch.zeros(n, device=dev)
        # per-emote joint RMS error [rad], mean over the episode's steps of that emote (E2)
        self._qsum = torch.zeros(n, N_EMOTE, device=dev)
        self._qcnt = torch.zeros(n, N_EMOTE, device=dev)
        for nm in EMOTE_NAMES:
            self.metrics[f"err_q_{nm}"] = torch.zeros(n, device=dev)
        if self._lie_tabs:
            self.metrics["lie_depth"] = torch.full((n,), float(self._lie_tabs[0][2]), device=dev)

    def __str__(self) -> str:
        return "EmoteCommand: [one-hot(3), phase, sin, cos, hold] with reference key-pose timelines"

    @property
    def command(self) -> torch.Tensor:
        return self.cmd

    def base_yaw(self) -> torch.Tensor:
        return math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2]

    def _anchor(self, env_ids):
        self.yaw_ref[env_ids] = self.base_yaw()[env_ids]
        self.xy_ref[env_ids] = self.robot.data.root_pos_w.torch[env_ids, :2]

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        # the managers pass None, a slice, a list or a tensor
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids if isinstance(env_ids, slice) else slice(None)]
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.mode[env_ids] = -1
        self.t[env_ids] = 0.0
        self.idle_len[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.idle_range)
        self.hold[env_ids] = 0.0
        self.sit_phase[env_ids] = 0.0
        self._anchor(env_ids)
        extras = super().reset(env_ids)  # logs the metrics of the finished episodes
        self._qsum[env_ids] = 0.0
        self._qcnt[env_ids] = 0.0
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        pass  # scheduling happens every step in _update_command

    def _update_lie_stage(self):
        it = getattr(self._env, "common_step_counter", 0) // self.cfg.steps_per_iteration
        while self._lie_stage + 1 < len(self._lie_tabs) and it >= self._lie_tabs[self._lie_stage + 1][0]:
            self._lie_stage += 1
            _, self._sit, d = self._lie_tabs[self._lie_stage]
            print(f"[EmoteCommand] lie curriculum: depth {d:.2f} from iteration {it}")
        self.metrics["lie_depth"][:] = self._lie_tabs[self._lie_stage][2]  # reset() zeroes the metrics

    def _update_command(self):
        if self._lie_tabs:
            self._update_lie_stage()
        dt = self._env.step_dt
        self.t += dt
        n = self.num_envs
        # idle -> start an emote (anchor the stance at the start)
        start = (self.mode < 0) & (self.t >= self.idle_len)
        if start.any():
            ids = start.nonzero(as_tuple=False).squeeze(1)
            self.mode[ids] = torch.multinomial(self._prob, len(ids), replacement=True)
            self.t[ids] = 0.0
            self.hold_len[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.sit_hold_range)
            self.hold[ids] = (self.mode[ids] == SIT).float()
            self._anchor(ids)
        # sit: hold flag, release, phase
        sit = self.mode == SIT
        self.hold = torch.where(sit & (self.t >= self.hold_len), torch.zeros_like(self.hold), self.hold)
        dphi = dt / self._sit_time
        self.sit_phase = torch.where(
            sit, torch.clamp(self.sit_phase + torch.where(self.hold > 0, dphi, -dphi), 0.0, 1.0), torch.zeros_like(self.sit_phase)
        )
        # end of an emote -> idle
        t_wave, t_bow = self._wave[0][-1], self._bow[0][-1]
        done = ((self.mode == WAVE) & (self.t >= t_wave)) | ((self.mode == BOW) & (self.t >= t_bow))
        done |= sit & (self.hold <= 0) & (self.sit_phase <= 0.0) & (self.t > self._sit_time)
        if done.any():
            ids = done.nonzero(as_tuple=False).squeeze(1)
            self.mode[ids] = -1
            self.t[ids] = 0.0
            self.idle_len[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.idle_range)
            self._anchor(ids)
        # reference pose
        q = self._stand_q.expand(n, -1).clone()
        b = self._stand_b.expand(n, -1).clone()
        for m, (tk, qk, bk) in ((WAVE, self._wave), (BOW, self._bow)):
            sel = self.mode == m
            if sel.any():
                q[sel] = _interp(tk, qk, self.t[sel])
                b[sel] = _interp(tk, bk, self.t[sel])
        sel = self.mode == SIT
        tau = self.sit_phase * self._sit_time  # position on the sit timeline [s]
        if sel.any():
            q[sel] = _interp(self._sit[0], self._sit[1], tau[sel])
            b[sel] = _interp(self._sit[0], self._sit[2], tau[sel])
        self.q_ref, self.b_ref = q, b
        air = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
        wave = self.mode == WAVE
        for foot, t0, t1 in WAVE_AIR:
            air[:, foot] |= wave & (self.t >= t0) & (self.t <= t1)
        for foot, t0, t1 in self._sit_air:
            air[:, foot] |= sel & (tau >= t0) & (tau <= t1)
        self.air = air
        self.rest_ok = sel & (tau >= self._sit_rest)
        # command
        phase = torch.zeros(n, device=self.device)
        phase = torch.where(self.mode == WAVE, self.t / t_wave, phase)
        phase = torch.where(self.mode == BOW, self.t / t_bow, phase)
        phase = torch.where(sit, self.sit_phase, phase)
        phase = torch.clamp(phase, 0.0, 1.0)
        onehot = torch.zeros(n, N_EMOTE, device=self.device)
        act = self.mode >= 0
        onehot[act, self.mode[act]] = 1.0
        on = act.float()
        self.cmd = torch.cat(
            (onehot, (phase * on).unsqueeze(1), (torch.sin(math.pi * phase) * on).unsqueeze(1),
             (torch.cos(math.pi * phase) * on).unsqueeze(1), self.hold.unsqueeze(1)), dim=1
        )

    def wave_ref_vel(self, h: float = 0.01) -> torch.Tensor:
        """Reference joint velocity (N, 12) [rad/s] on the wave timeline (central difference), zero elsewhere."""
        tk, qk, _ = self._wave
        v = (_interp(tk, qk, self.t + h) - _interp(tk, qk, self.t - h)) / (2.0 * h)
        return v * (self.mode == WAVE).float().unsqueeze(1)

    def wave_paw_window(self) -> torch.Tensor:
        """True while the FR paw should be in the air during the wave."""
        return (self.mode == WAVE) & self.air[:, 1]

    def wave_swing_window(self) -> torch.Tensor:
        """True while the FR paw should be waving."""
        return (self.mode == WAVE) & (self.t >= WAVE_SWING[0]) & (self.t <= WAVE_SWING[1])

    # --- errors used by the rewards ---------------------------------------------------------------------
    def joint_error(self, joint_pos: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.square(joint_pos - self.q_ref), dim=1)

    def target_gravity_b(self) -> torch.Tensor:
        r, p = self.b_ref[:, 3], self.b_ref[:, 4]
        return torch.stack((torch.sin(p), -torch.cos(p) * torch.sin(r), -torch.cos(p) * torch.cos(r)), dim=1)

    def ori_error(self) -> torch.Tensor:
        g = self.robot.data.projected_gravity_b.torch
        return torch.acos(torch.clamp(torch.sum(g * self.target_gravity_b(), dim=1), -1.0, 1.0))

    def height_error(self) -> torch.Tensor:
        z = self.robot.data.root_pos_w.torch[:, 2] - self._env.scene.env_origins[:, 2]
        return z - self.b_ref[:, 2]

    def yaw_error(self) -> torch.Tensor:
        e = self.base_yaw() - self.yaw_ref - self.b_ref[:, 5]
        return torch.atan2(torch.sin(e), torch.cos(e))

    def xy_error(self) -> torch.Tensor:
        d = self.robot.data.root_pos_w.torch[:, :2] - self.xy_ref
        c, s = torch.cos(self.yaw_ref), torch.sin(self.yaw_ref)
        local = torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), dim=1)
        return local - self.b_ref[:, :2]

    def _update_metrics(self):
        k = self._env.step_dt / 4.0
        jp = self.robot.data.joint_pos.torch[:, self._jids]
        self.metrics["err_q"] += (torch.sqrt(self.joint_error(jp)) - self.metrics["err_q"]) * k
        self.metrics["err_ori"] += (self.ori_error() - self.metrics["err_ori"]) * k
        self.metrics["err_h"] += (torch.abs(self.height_error()) - self.metrics["err_h"]) * k
        e = torch.sqrt(self.joint_error(jp))
        for m, nm in enumerate(EMOTE_NAMES):
            sel = (self.mode == m).float()
            self._qsum[:, m] += e * sel
            self._qcnt[:, m] += sel
            self.metrics[f"err_q_{nm}"] = self._qsum[:, m] / self._qcnt[:, m].clamp_min(1.0)


@configclass
class EmoteCommandCfg(CommandTermCfg):
    class_type: type = EmoteCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)  # scheduling is internal
    idle_range: tuple[float, float] = (0.5, 2.5)  # standing between emotes [s]
    sit_hold_range: tuple[float, float] = (3.5, 10.0)  # how long the sit button is held [s] (sitting down takes 2.6 s)
    emote_probs: tuple[float, float, float] = (0.4, 0.3, 0.3)  # wave, bow, sit
    sit_inplace: bool = False  # E3 stage 1: in-place half sit instead of the gathered dog sit
    sit_until: float = 0.0  # > 0: gathered dog sit timeline cut at this time [s] (stage split; 1.15 = feet gathered)
    sit_profile: str = "sit"  # "lie": the sit slot plays the lie-down timeline (LIE_TL)
    lie_pose: str = "low"  # "high": lying body at 0.055 m instead of 0.048 m (LIE_HI_TL, 2026-12-03)
    lie_depth: float = 1.0  # lie depth curriculum: key poses blended from STAND by this factor
    lie_curriculum: tuple = ()  # Lie 4: ((start_iteration, depth), ...) on the key path (LIE_HI_CUT); overrides lie_depth
    steps_per_iteration: int = 24  # env steps per PPO iteration (num_steps_per_env), for lie_curriculum
    wave_profile: str = "wave"  # "wave7": FL steps 7 cm left of the centre line (WAVE7_TL, 2026-12-02)


def _term(env, name) -> EmoteCommand:
    return env.command_manager.get_term(name)


def _jp(env, asset_cfg):
    return env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids]


# --- rewards ----------------------------------------------------------------------------------------------
def track_ref_joints_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return torch.exp(-_term(env, command_name).joint_error(_jp(env, asset_cfg)) / std**2)


def track_ref_ori_exp(env, command_name: str, std: float) -> torch.Tensor:
    return torch.exp(-torch.square(_term(env, command_name).ori_error()) / std**2)


def track_ref_height_exp(env, command_name: str, std: float) -> torch.Tensor:
    return torch.exp(-torch.square(_term(env, command_name).height_error()) / std**2)


def track_ref_yaw_exp(env, command_name: str, std: float) -> torch.Tensor:
    return torch.exp(-torch.square(_term(env, command_name).yaw_error()) / std**2)


def track_ref_xy_exp(env, command_name: str, std: float) -> torch.Tensor:
    return torch.exp(-torch.sum(torch.square(_term(env, command_name).xy_error()), dim=1) / std**2)


def feet_air_as_ref(env, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Number of feet off the ground inside their reference air windows (wave: FL step, FR paw)."""
    term = _term(env, command_name)
    sensor = env.scene.sensors[sensor_cfg.name]
    air = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] <= 0.0
    return (term.air & air).float().sum(dim=1)


def feet_height_as_ref(env, command_name: str, asset_cfg: SceneEntityCfg, paw: float = 0.38,
                       step: float = 0.04, radius: float = 0.0127) -> torch.Tensor:
    """E3: feet that should be in the air, rewarded linearly for height up to the target (sum over feet, max 1 each).

    Target: wave FR paw 0.38 m (reference 38-44 cm), every other reference step 0.04 m. Linear (not a narrow
    exponential) so lifting a little already pays and the gradient reaches the full paw height.
    """
    term = _term(env, command_name)
    robot = env.scene[asset_cfg.name]
    h = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3] - radius
    tgt = torch.full_like(h, step)
    tgt[:, 1] = torch.where(term.mode == WAVE, torch.full_like(tgt[:, 1], paw), tgt[:, 1])
    return (torch.clamp(h / tgt, 0.0, 1.0) * term.air.float()).sum(dim=1)


def wave_paw_joints_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """E4: FR roll / hip / knee follow the reference while the FR paw is up (the 12-joint mean hides one leg)."""
    term = _term(env, command_name)
    e = _jp(env, asset_cfg)[:, list(FR_JOINTS)] - term.q_ref[:, list(FR_JOINTS)]
    return torch.exp(-torch.mean(torch.square(e), dim=1) / std**2) * term.wave_paw_window().float()


def wave_fl_stance_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """E7b (KJ 2026-12-03): FL roll / hip / knee follow the reference while FL stands at its wave spot.

    E7 11800 kept the E6 habit in the sim: FL roll about -34 deg while the paw is up (reference -20 deg, error
    -14 deg; the 12-joint mean hides it). Same form as wave_paw_joints_exp, active over WAVE_FL_SET.
    """
    term = _term(env, command_name)
    e = _jp(env, asset_cfg)[:, list(FL_JOINTS)] - term.q_ref[:, list(FL_JOINTS)]
    on = (term.mode == WAVE) & (term.t >= WAVE_FL_SET[0]) & (term.t <= WAVE_FL_SET[1])
    return torch.exp(-torch.mean(torch.square(e), dim=1) / std**2) * on.float()


def wave_support_roll_torque(env, command_name: str, asset_cfg: SceneEntityCfg, limit: float = 6.0) -> torch.Tensor:
    """E7c (KJ 2026-12-03): roll torque above ``limit`` [N m] on the three support legs while the FR paw is up.

    On the robot the free E6 wave fell because the policy balanced the 3-leg stance with the FL roll: the FL roll
    target ran 20-65 deg past the measured angle (Kp 20 -> 7-21 N m, the 16.6 N m limit; static need 0.2 N m with
    the E7 pose, RR roll 3.9 N m). E7b 12499 still drifts FL roll 8.6 deg inward while waving. Linear hinge summed
    over FL / RL / RR roll (policy order 0, 6, 9), active in wave_paw_window; balance must come from body posture.
    """
    from .rewards import _applied_torque  # noqa: PLC0415

    term = _term(env, command_name)
    tau = _applied_torque(env.scene[asset_cfg.name])[:, asset_cfg.joint_ids][:, [0, 6, 9]]
    over = torch.clamp(torch.abs(tau) - limit, min=0.0).sum(dim=1)
    return over * term.wave_paw_window().float()


def wave_roll_vel_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """E4: FR roll velocity follows the reference while waving (holding the mid angle no longer pays)."""
    term = _term(env, command_name)
    qd = env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids][:, FR_ROLL]
    e = qd - term.wave_ref_vel()[:, FR_ROLL]
    return torch.exp(-torch.square(e) / std**2) * term.wave_swing_window().float()


def wave_paw_height(env, command_name: str, asset_cfg: SceneEntityCfg, paw: float = 0.38,
                    radius: float = 0.0127) -> torch.Tensor:
    """E4: FR paw height alone, linear up to the target, while the paw should be up."""
    term = _term(env, command_name)
    h = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids[1], 2] - env.scene.env_origins[:, 2] - radius
    return torch.clamp(h / paw, 0.0, 1.0) * term.wave_paw_window().float()


def idle_stand_joints_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """E6: tight joint tracking of the standing pose while idle (before / between / after emotes)."""
    term = _term(env, command_name)
    return torch.exp(-term.joint_error(_jp(env, asset_cfg)) / std**2) * (term.mode < 0).float()


def stance_feet_off_ground_calm(env, command_name: str, sensor_cfg: SceneEntityCfg, vel_std: float = 0.1,
                                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Feet off the ground that should be down (outside their reference air windows), while the base is calm."""
    term = _term(env, command_name)
    sensor = env.scene.sensors[sensor_cfg.name]
    air = ((sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] <= 0.0) & ~term.air).float()
    v = env.scene[asset_cfg.name].data.root_lin_vel_b.torch[:, :2]
    return air.sum(dim=1) * torch.exp(-torch.sum(torch.square(v), dim=1) / vel_std**2)


def _hist(sensor) -> torch.Tensor:
    """Contact force history (N, T, B, 3) as a torch tensor."""
    f = sensor.data.net_forces_w_history
    return f.torch if hasattr(f, "torch") else f


def undesired_contacts_emote(env, command_name: str, sensor_cfg: SceneEntityCfg, rest_cfg: SceneEntityCfg,
                             threshold: float = 1.0) -> torch.Tensor:
    """Count of bodies in contact: sensor_cfg bodies always, rest_cfg bodies (rear shanks) unless seated."""
    term = _term(env, command_name)
    sensor = env.scene.sensors[sensor_cfg.name]
    f = _hist(sensor)
    hard = torch.max(torch.norm(f[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    soft = torch.max(torch.norm(f[:, :, rest_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return hard.float().sum(dim=1) + soft.float().sum(dim=1) * (~term.rest_ok).float()


def base_contact_unless_seated(env, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """Fall termination (base touching the ground), except the rump resting on the floor while seated."""
    term = _term(env, command_name)
    sensor = env.scene.sensors[sensor_cfg.name]
    f = _hist(sensor)[:, :, sensor_cfg.body_ids]
    hit = torch.any(torch.max(torch.norm(f, dim=-1), dim=1)[0] > threshold, dim=1)
    return hit & ~term.rest_ok


# --- privileged observations ------------------------------------------------------------------------------
def emote_ref_error(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint error to the reference (12), orientation / height / yaw error, xy error (2)."""
    term = _term(env, command_name)
    return torch.cat(
        (_jp(env, asset_cfg) - term.q_ref, term.ori_error().unsqueeze(1), term.height_error().unsqueeze(1),
         term.yaw_error().unsqueeze(1), term.xy_error()), dim=1
    )
