"""Actuator model for Cheondung.

Per actuator group:
  * command delay: setpoints are lagged by a random number of physics steps (re-sampled at reset)
  * gear backlash: dead zone of random width on the position error (re-sampled at reset)
  * battery voltage: no-load speed and stall torque scale with a random voltage factor (re-sampled at reset);
    the current-limited effort stays the same
  * PD gain error: Kp and Kd are scaled by independent random factors per env and joint (re-sampled at reset),
    e.g. motor Kt and gear efficiency differing from the nominal values on the real drivers
  * motor-side PD + DC-motor torque-speed limit
  * gearbox friction: Coulomb torque of random size per env and joint (re-sampled at reset), opposing the
    motor output speed, added after the current limit (it is mechanical, not drawn from the driver)
  * optional viscous friction c_v * speed and Stribeck (breakaway) friction c_s * exp(-(speed / v_s)^2) on each
    motor output, random per env and joint (re-sampled at reset; default off)
  * optional viscous saturation (viscous_sat, default off): the viscous term c_v * speed is clipped to +-sat, so a
    damping identified at chirp speeds does not grow without bound at fast swing speeds
  * optional stiction (stick-slip friction, default off): elasto-plastic friction on each motor output. A stiff
    spring k_s anchored at the stick point holds the motor until its force reaches F_s, then the anchor slides
    (Coulomb F_s while moving). Unlike the tanh-smoothed Coulomb term it holds the motor against the PD force,
    so a position servo stops inside a band of about +-F_s / Kp around the target (measured on the robot:
    amplitude loss ~1 deg independent of the chirp amplitude). F_s random per env and joint (re-sampled at reset)
  * optional load-proportional stiction (stiction_load_range, default off): the stick/slip bound grows with the
    torque through the gear (mesh friction), F_s + c * |tau_out|. A printed cycloid + belt (roll) held ~60 % of a
    static foot load (motor saw 1.4 of 4.9 N*m) while the leg weight alone matched the nominal Kt
  * optional hip/knee coupling: the knee motor sits coaxially at the hip axis and drives the crank of a
    parallelogram, so it follows the ABSOLUTE shank angle.
  * optional joint target limits: targets are clamped like the robot's controller does (IK limits)
  * optional servo velocity limit (ODrive position mode): the velocity setpoint Kp/Kd * error is clamped to
    +-vel_limit before the velocity loop, so the torque is limited to Kd * (vel_limit - speed) for large errors
    (re-sampled scale per env and joint at reset)
  * gain_scale_coupled: Kp and Kd share one random factor (torque constant error of the drive scales both)
  * kd_scale_range: an extra random factor on Kd only, per env and joint (re-sampled at reset, default 1); the
    walking match 2026-12-07 put the effective drive damping of hip / knee at ~0.25 x the nominal Kd
  * friction_follows_gain: viscous and stiction friction are multiplied by the same Kp factor (default off)
  * backlash_range, friction_range, viscous_range and stiction_range take one (lo, hi) for the whole group or a
    dict {joint regex: (lo, hi)} (e.g. different hip and knee motor values in the coupled group)
  * optional joint zero offset (homing error, default off): a random constant per env and motor output is added
    to the motor-side target; the observed joint position (observed_joint_pos) has it subtracted again
  * observed_joint_pos(): joint positions as the robot's motor-side encoders report them. The encoders sit before
    the gearbox, so they see the motor, not the link: inside the backlash gap the motor sits at its target while
    the link hangs anywhere in the gap; motor = link + clip(target - link, +-gap/2), minus the zero offset
  * encoder_lag_range / encoder_tau_range (default 0 = off): the motor does not sit at its target instantly, it
    follows it with the lag of the position servo. The "target" of the line above is therefore the delayed
    command, encoder_lag more physics steps old, passed through a first-order filter with time constant
    encoder_tau (both random per env and joint at reset). Robot chirps 2026-11-24 and 2026-12-12 (roll gap 7.7 deg,
    knee 5 deg, so the reading there is mostly this model): the roll encoders lag 75-90 ms and the knee encoders
    60-80 ms behind the sent command, the old model 45-65 ms; 20 ms + tau 20 ms brings the encoder RMSE from
    1.29 / 1.74 deg (roll / knee) to 1.11 / 1.34 (scripts/wrep/enc_fit.py, enc_band.py)
  * encoder_vel (default off): the robot's joint velocity comes from the same motor-side encoders, so inside the
    gap it is the motor's speed, not the link's. With the option on, observed_joint_vel() returns the time
    derivative of the modelled encoder reading (per physics step, first-order smoothed). Walking logs 2026-12-12:
    roll speed rms 1.5-1.6 rad/s on the robot, 0.5-0.8 rad/s as link speed in the sim, 1.6 from the encoder model

Motor-side coordinates (joint-side units, after the gearbox), coupled group only:
    m_hip  = q_hip
    m_knee = q_hip + q_knee
Joint torques from motor torques (virtual work):
    tau_hip_joint  = t_hip + t_knee
    tau_knee_joint = t_knee
Rotor inertia of the knee motor (rotor_coupling, default off): it turns with m_knee = q_hip + q_knee, so in joint
coordinates the inertia matrix of the pair is [[J_h + J_k, J_k], [J_k, J_k]]. PhysX armature is diagonal, so the
cross term J_k is missing and the two motors are coupled through an inertia that the robot does not have (single
joint chirps 2026-12-12: on the robot the knee motor answers the same whether the hip moves or not, and the hip
motor does not move at all in a knee-only sweep). rotor_coupling = c adds the missing term as joint torques from
the joint accelerations of the last physics step (low-pass filtered):
    tau_hip_joint  -= c * J_k * qdd_knee
    tau_knee_joint -= c * J_k * qdd_hip
This is one fixed-point step per physics step; it converges as sqrt(J_k / (J_h + J_k)) (< 1) per step.
"""

from __future__ import annotations

from collections.abc import Sequence

import re

import torch

from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class CheondungMotor(DCMotor):
    """DC motor with command delay, backlash dead zone and optional hip/knee coupling."""

    cfg: "CheondungMotorCfg"

    def __init__(self, cfg: "CheondungMotorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        n = self._num_envs
        names = list(self._joint_names)
        self._coupled = cfg.couple_knee
        if self._coupled:
            hip, knee = [], []
            for i, name in enumerate(names):
                if name.endswith(cfg.knee_suffix):
                    h_name = name[: -len(cfg.knee_suffix)] + cfg.hip_suffix
                    if h_name not in names:
                        raise ValueError(f"CheondungMotor: no hip joint '{h_name}' for knee joint '{name}'.")
                    hip.append(names.index(h_name))
                    knee.append(i)
            if len(knee) == 0 or 2 * len(knee) != len(names):
                raise ValueError(f"CheondungMotor: expected matching hip/knee pairs, got joints {names}.")
            self._hip_idx = torch.tensor(hip, dtype=torch.long, device=self._device)
            self._knee_idx = torch.tensor(knee, dtype=torch.long, device=self._device)
        # command delay buffers
        self._pos_delay = DelayBuffer(cfg.max_delay, n, device=self._device)
        self._vel_delay = DelayBuffer(cfg.max_delay, n, device=self._device)
        self._eff_delay = DelayBuffer(cfg.max_delay, n, device=self._device)
        # half width of the backlash dead zone per env and joint [rad]
        self._half_backlash = torch.zeros(n, len(names), device=self._device)
        # battery voltage relative to the nominal voltage used for the motor data, per env
        self._volt = torch.ones(n, 1, device=self._device)
        # nominal PD gains (the randomized gains are written into self.stiffness / self.damping at reset)
        self._kp0 = self.stiffness.clone()
        self._kd0 = self.damping.clone()
        # Coulomb friction torque per env and joint [N*m, joint side]
        self._friction = torch.zeros(n, len(names), device=self._device)
        # viscous friction [N*m*s/rad] and Stribeck breakaway friction [N*m] per env and joint (joint side)
        self._viscous = torch.zeros(n, len(names), device=self._device)
        vs = cfg.viscous_sat
        vsat = self._range_bounds((vs, vs) if not isinstance(vs, dict) else {k: (v, v) for k, v in vs.items()},
                                  names, "viscous_sat")[0]
        self._viscous_sat = vsat.repeat(n, 1)
        self._stribeck = torch.zeros(n, len(names), device=self._device)
        # stiction force [N*m], spring anchor [rad, motor side] and anchor re-init flag per env
        self._stiction = torch.zeros(n, len(names), device=self._device)
        # load-proportional part of the stiction bound (gear mesh friction), coefficient per env and joint
        self._stick_load = torch.zeros(n, len(names), device=self._device)
        self._stick_anchor = torch.zeros(n, len(names), device=self._device)
        self._stick_init = torch.ones(n, dtype=torch.bool, device=self._device)
        # per joint (lo, hi) bounds of the randomized ranges
        self._rb = {k: self._range_bounds(getattr(cfg, k), names, k)
                    for k in ("backlash_range", "friction_range", "viscous_range", "stiction_range",
                              "stiction_load_range", "kd_scale_range")}
        self._kd_scale_on = bool(((self._rb["kd_scale_range"][0] != 1.0) | (self._rb["kd_scale_range"][1] != 1.0)).any())
        self._stiction_on = bool((self._rb["stiction_range"][1] > 0.0).any())
        # joint zero offset per env and motor output [rad] and the last motor-side target incl. the offset
        self._offset = torch.zeros(n, len(names), device=self._device)
        self._m_des_true = None
        # joint target limits [rad] (joint space, before the motor transform)
        self._tgt_lo = self._tgt_hi = None
        if cfg.target_limits:
            lo = torch.full((len(names),), -float("inf"), device=self._device)
            hi = torch.full((len(names),), float("inf"), device=self._device)
            for pat, (a, b) in cfg.target_limits.items():
                for i, name in enumerate(names):
                    if re.fullmatch(pat, name):
                        lo[i], hi[i] = a, b
            self._tgt_lo, self._tgt_hi = lo, hi
        # missing rotor inertia cross term of the coupled pair: last joint velocity and filtered acceleration
        self._rc = float(cfg.rotor_coupling) if self._coupled else 0.0
        self._rc_prev = torch.zeros(n, len(names), device=self._device)
        self._rc_acc = torch.zeros(n, len(names), device=self._device)
        self._rc_init = torch.ones(n, dtype=torch.bool, device=self._device)
        # knee rotor inertia J_k per env and knee joint, from the cfg armature (set_knee_rotor_inertia() overrides
        # it, e.g. after an armature randomization event)
        self._rc_jk = None
        if self._rc > 0.0:
            arm = cfg.armature
            jk = [float(arm) if not isinstance(arm, dict) else
                  next((v for pat, v in arm.items() if re.fullmatch(pat, names[i])), 0.0) for i in knee]
            self._rc_jk = torch.tensor(jk, device=self._device).repeat(n, 1)
        # encoder model: history of the motor-side target [steps, env, joint] and the lag [physics steps] per env / joint
        elo, ehi = self._range_bounds(cfg.encoder_lag_range, names, "encoder_lag_range")
        self._enc_lo, self._enc_hi = elo.round().long(), ehi.round().long()
        self._enc_tlo, self._enc_thi = self._range_bounds(cfg.encoder_tau_range, names, "encoder_tau_range")
        self._enc_on = bool((self._enc_hi > 0).any() or (self._enc_thi > 0).any())
        self._enc_a = torch.ones(n, len(names), device=self._device)      # filter gain per physics step
        self._enc_m = torch.zeros(n, len(names), device=self._device)     # modelled motor position (motor coords)
        self._enc_len = int(self._enc_hi.max()) + 1
        self._enc_hist = torch.zeros(self._enc_len, n, len(names), device=self._device) if self._enc_on else None
        self._enc_lag = torch.zeros(n, len(names), dtype=torch.long, device=self._device)
        self._enc_ptr = 0
        self._enc_fill = torch.ones(n, dtype=torch.bool, device=self._device)
        # motor-side velocity reading: previous encoder reading and the smoothed derivative (motor coords)
        self._encv_on = bool(cfg.encoder_vel)
        self._encv_prev = torch.zeros(n, len(names), device=self._device)
        self._encv = torch.zeros(n, len(names), device=self._device)
        self._encv_init = torch.ones(n, dtype=torch.bool, device=self._device)
        # servo velocity limit per motor output [rad/s, joint side] and its per-env random scale
        self._wlim0 = None
        if cfg.servo_vel_limit:
            w = torch.full((len(names),), float("inf"), device=self._device)
            for pat, v in cfg.servo_vel_limit.items():
                for i, name in enumerate(names):
                    if re.fullmatch(pat, name):
                        w[i] = v
            if torch.isinf(w).any():
                raise ValueError(f"CheondungMotor: servo_vel_limit misses joints of {names}")
            self._wlim0 = w
            self._wlim = w.repeat(n, 1)

    def _range_bounds(self, spec, names, what):
        """(lo, hi) tensors [num_joints] from one (lo, hi) or a dict {joint regex: (lo, hi)}."""
        nj = len(names)
        if not isinstance(spec, dict):
            lo, hi = spec
            return (torch.full((nj,), float(lo), device=self._device), torch.full((nj,), float(hi), device=self._device))
        lo = torch.full((nj,), float("nan"), device=self._device)
        hi = torch.full((nj,), float("nan"), device=self._device)
        for pat, (a, b) in spec.items():
            for i, name in enumerate(names):
                if re.fullmatch(pat, name):
                    lo[i], hi[i] = float(a), float(b)
        if torch.isnan(lo).any():
            raise ValueError(f"CheondungMotor: {what} misses joints of {names}")
        return lo, hi

    def _sample(self, what: str, num: int) -> torch.Tensor:
        lo, hi = self._rb[what]
        return lo + (hi - lo) * torch.rand(num, lo.shape[0], device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        num = len(range(self._num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        lags = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (num,), dtype=torch.int, device=self._device)
        for buf in (self._pos_delay, self._vel_delay, self._eff_delay):
            buf.set_time_lag(lags, env_ids)
            buf.reset(env_ids)
        self._half_backlash[env_ids] = 0.5 * self._sample("backlash_range", num)
        self._rc_init[env_ids] = True
        self._rc_acc[env_ids] = 0.0
        self._encv_init[env_ids] = True
        self._encv[env_ids] = 0.0
        if self._enc_on:
            span = (self._enc_hi - self._enc_lo + 1).float()
            self._enc_lag[env_ids] = self._enc_lo + (torch.rand(num, len(self._joint_names), device=self._device) * span).long().clamp(max=self._enc_hi)
            tau = self._enc_tlo + (self._enc_thi - self._enc_tlo) * torch.rand(num, len(self._joint_names), device=self._device)
            self._enc_a[env_ids] = torch.where(tau > 1e-6, 1.0 - torch.exp(-self.cfg.encoder_dt / tau.clamp(min=1e-6)), torch.ones_like(tau))
            self._enc_fill[env_ids] = True
        vlo, vhi = self.cfg.voltage_scale_range
        self._volt[env_ids] = vlo + (vhi - vlo) * torch.rand(num, 1, device=self._device)
        nj = self._kp0.shape[1]
        glo, ghi = self.cfg.gain_scale_range
        gp = None
        if (glo, ghi) != (1.0, 1.0):
            gp = glo + (ghi - glo) * torch.rand(num, nj, device=self._device)
            gd = gp if self.cfg.gain_scale_coupled else glo + (ghi - glo) * torch.rand(num, nj, device=self._device)
            self.stiffness[env_ids] = self._kp0[env_ids] * gp
            self.damping[env_ids] = self._kd0[env_ids] * gd
        if self._kd_scale_on:
            kd = self.damping[env_ids] if gp is not None else self._kd0[env_ids]
            self.damping[env_ids] = kd * self._sample("kd_scale_range", num)
        if self._wlim0 is not None:
            wlo, whi = self.cfg.servo_vel_limit_scale_range
            self._wlim[env_ids] = self._wlim0 * (wlo + (whi - wlo) * torch.rand(num, nj, device=self._device))
        self._friction[env_ids] = self._sample("friction_range", num)
        self._viscous[env_ids] = self._sample("viscous_range", num)
        slo, shi = self.cfg.stribeck_range
        self._stribeck[env_ids] = slo + (shi - slo) * torch.rand(num, nj, device=self._device)
        self._stiction[env_ids] = self._sample("stiction_range", num)
        self._stick_load[env_ids] = torch.clamp(self._sample("stiction_load_range", num), 0.0, 0.9)
        if self.cfg.friction_follows_gain and gp is not None:
            # the chirp fixes friction / Kp, not the absolute scale: friction scales with the sampled Kp factor
            self._viscous[env_ids] = self._viscous[env_ids] * gp
            self._stiction[env_ids] = self._stiction[env_ids] * gp
        self._stick_init[env_ids] = True
        if self.cfg.joint_offset_range > 0.0:
            self._offset[env_ids] = self.cfg.joint_offset_range * (2.0 * torch.rand(num, nj, device=self._device) - 1.0)

    def _clip_effort(self, effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        # DC-motor torque-speed line with voltage-scaled no-load speed and stall torque
        w0 = self.actuator_velocity_limit * self._volt
        ts = self._saturation_effort * self._volt
        top = torch.clip(ts * (1.0 - joint_vel / w0), max=self.actuator_effort_limit)
        bottom = torch.clip(ts * (-1.0 - joint_vel / w0), min=-self.actuator_effort_limit)
        return torch.clip(effort, min=bottom, max=top)

    def _stiction_torque(self, m_pos: torch.Tensor, m_vel: torch.Tensor, t_drive: torch.Tensor) -> torch.Tensor:
        """Elasto-plastic stick-slip friction: spring k_s from the anchor, clamped to the friction bound; the anchor
        slides so that the spring force never exceeds the bound.

        Bound with load-proportional (gear mesh) friction c: |f| <= F_s + c * |tau_out|, tau_out = t_drive + f the
        torque passed through the gear. Solved for f: (F_s + c |t_drive|) / (1 - c) when f has the sign of t_drive
        (the gear holds a back-driving load, back-drive efficiency ~ 1 - c), (F_s + c |t_drive|) / (1 + c) when f
        opposes t_drive (the motor drives, forward efficiency ~ 1 / (1 + c)). c = 0 gives the plain bound F_s."""
        ks, cs = self.cfg.stiction_stiffness, self.cfg.stiction_damping
        c = self._stick_load
        base = self._stiction + c * t_drive.abs()
        pos_drive = t_drive >= 0.0
        hold, drive = base / (1.0 - c), base / (1.0 + c)
        b_pos = torch.where(pos_drive, hold, drive)  # bound for f > 0
        b_neg = torch.where(pos_drive, drive, hold)  # bound for f < 0
        anchor = torch.where(self._stick_init[:, None], m_pos, self._stick_anchor)
        self._stick_init[:] = False
        s = m_pos - anchor  # f = -k_s * s: s > 0 pulls f negative
        lim = torch.where(s > 0.0, b_neg, b_pos) / ks
        anchor = torch.where(s.abs() > lim, m_pos - torch.sign(s) * lim, anchor)
        self._stick_anchor = anchor
        f = -(ks * (m_pos - anchor) + cs * m_vel)
        return torch.max(torch.min(f, b_pos), -b_neg)

    def set_knee_rotor_inertia(self, armature: torch.Tensor, env_ids=None):
        """Knee joint armature [num_envs (or len(env_ids)), num knee joints] used by the rotor_coupling term."""
        if self._rc_jk is not None:
            self._rc_jk[slice(None) if env_ids is None else env_ids] = armature.to(self._device)

    def _to_motor(self, x: torch.Tensor) -> torch.Tensor:
        if not self._coupled:
            return x
        m = x.clone()
        m[:, self._knee_idx] = x[:, self._knee_idx] + x[:, self._hip_idx]
        return m

    def _from_motor(self, m: torch.Tensor) -> torch.Tensor:
        if not self._coupled:
            return m
        x = m.clone()
        x[:, self._knee_idx] = m[:, self._knee_idx] - m[:, self._hip_idx]
        return x

    def observed_joint_pos(self, joint_pos: torch.Tensor) -> torch.Tensor:
        """Joint positions [num_envs, num_joints of this group] as the motor-side encoders report them (see the
        module notes); equals joint_pos without backlash and offset or before the first command."""
        if self._m_des_true is None:
            return joint_pos
        m = self._to_motor(joint_pos)
        hb = self._half_backlash
        m_des = self._m_des_true
        if self._enc_on:
            m_des = self._enc_m
        m_obs = m + torch.max(torch.min(m_des - m, hb), -hb) - self._offset
        return self._from_motor(m_obs)

    def observed_joint_vel(self, joint_vel: torch.Tensor) -> torch.Tensor:
        """Joint velocities [num_envs, num_joints of this group] as the motor-side encoders report them (cfg
        encoder_vel); equals joint_vel when the option is off or before the first command."""
        if not self._encv_on or self._m_des_true is None:
            return joint_vel
        return self._from_motor(self._encv)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        pos_des = self._pos_delay.compute(control_action.joint_positions)
        if self._tgt_lo is not None:
            pos_des = torch.max(torch.min(pos_des, self._tgt_hi), self._tgt_lo)
        vel_des = self._vel_delay.compute(control_action.joint_velocities)
        eff_ff = self._eff_delay.compute(control_action.joint_efforts)

        m_pos, m_vel = self._to_motor(joint_pos), self._to_motor(joint_vel)
        m_pos_des, m_vel_des = self._to_motor(pos_des), self._to_motor(vel_des)
        # homing error: the motor zero sits at +offset from the model zero
        m_pos_des = m_pos_des + self._offset
        self._m_des_true = m_pos_des
        if self._enc_on:
            self._enc_ptr = (self._enc_ptr + 1) % self._enc_len
            self._enc_hist[self._enc_ptr] = m_pos_des
            if self._enc_fill.any():
                self._enc_hist[:, self._enc_fill] = m_pos_des[self._enc_fill]
                self._enc_m[self._enc_fill] = m_pos_des[self._enc_fill]
                self._enc_fill[:] = False
            idx = (self._enc_ptr - self._enc_lag) % self._enc_len
            src = self._enc_hist.gather(0, idx.unsqueeze(0)).squeeze(0)
            self._enc_m = self._enc_m + self._enc_a * (src - self._enc_m)
        if self._encv_on:
            m_ref = self._enc_m if self._enc_on else m_pos_des
            hb = self._half_backlash
            m_obs = m_pos + torch.max(torch.min(m_ref - m_pos, hb), -hb)
            vel = (m_obs - self._encv_prev) / self.cfg.encoder_dt
            vel[self._encv_init] = m_vel[self._encv_init]
            self._encv[self._encv_init] = m_vel[self._encv_init]
            self._encv_init[:] = False
            self._encv_prev = m_obs
            self._encv = self._encv + self.cfg.encoder_vel_filter * (vel - self._encv)

        # backlash: no torque is transmitted while the error is inside the gear gap
        err = m_pos_des - m_pos
        err_eff = torch.sign(err) * torch.clamp(err.abs() - self._half_backlash, min=0.0)
        engaged = (err.abs() > self._half_backlash).float()
        if self._wlim0 is None:
            t_motor = self.stiffness * err_eff + engaged * self.damping * (m_vel_des - m_vel)
        else:
            # cascaded servo: velocity setpoint = Kp/Kd * error (+ feed-forward), clamped to the velocity limit
            kd = torch.clamp(self.damping, min=1e-6)
            v_sp = torch.max(torch.min(self.stiffness / kd * err_eff + m_vel_des, self._wlim), -self._wlim)
            t_motor = engaged * self.damping * (v_sp - m_vel)
        self.computed_effort = t_motor
        t_motor = self._clip_effort(t_motor, m_vel)
        t_drive = t_motor
        self.drive_effort = t_drive  # motor drive torque per motor output (what the drive current shows)
        # gearbox friction on each motor output (smoothed sign, full value above friction_vel_eps)
        t_motor = t_motor - self._friction * torch.tanh(m_vel / self.cfg.friction_vel_eps)
        # Stribeck breakaway (extra friction near standstill) and viscous friction
        t_motor = t_motor - self._stribeck * torch.exp(-torch.square(m_vel / self.cfg.stribeck_vel)) * torch.tanh(
            m_vel / self.cfg.friction_vel_eps
        )
        t_motor = t_motor - torch.max(torch.min(self._viscous * m_vel, self._viscous_sat), -self._viscous_sat)
        if self._stiction_on:
            t_motor = t_motor + self._stiction_torque(m_pos, m_vel, t_drive)

        tau = t_motor.clone()
        if self._coupled:
            tau[:, self._hip_idx] = t_motor[:, self._hip_idx] + t_motor[:, self._knee_idx]
            if self._rc > 0.0:
                acc = (joint_vel - self._rc_prev) / self.cfg.rotor_coupling_dt
                acc[self._rc_init] = 0.0
                self._rc_init[:] = False
                self._rc_prev = joint_vel.clone()
                self._rc_acc = self._rc_acc + self.cfg.rotor_coupling_filter * (acc - self._rc_acc)
                jk = self._rc * self._rc_jk
                tau[:, self._hip_idx] = tau[:, self._hip_idx] - jk * self._rc_acc[:, self._knee_idx]
                tau[:, self._knee_idx] = tau[:, self._knee_idx] - jk * self._rc_acc[:, self._hip_idx]
        tau = tau + eff_ff
        self.applied_effort = tau
        control_action.joint_efforts = tau
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class CheondungMotorCfg(DCMotorCfg):
    """Configuration for :class:`CheondungMotor`.

    With ``couple_knee`` the values given for ``*_knee_joint`` describe the KNEE MOTOR (absolute shank axis).
    """

    class_type: type = CheondungMotor
    couple_knee: bool = False
    encoder_lag_range: tuple[float, float] | dict = (0.0, 0.0)
    """Extra age [physics steps] of the target that the modelled motor-side encoder follows inside the backlash gap
    (servo lag), random integer per env and joint at reset: one (lo, hi) or {joint regex: (lo, hi)}. Default off."""
    encoder_tau_range: tuple[float, float] | dict = (0.0, 0.0)
    """Time constant [s] of the first-order filter between that target and the modelled motor position, random per
    env and joint at reset: one (lo, hi) or {joint regex: (lo, hi)}. Default off."""
    encoder_vel: bool = False
    """Model the motor-side velocity reading (observed_joint_vel) as the derivative of the modelled encoder."""
    encoder_vel_filter: float = 0.25
    """First-order smoothing gain per physics step of that velocity (0.25 at 5 ms = about 17 ms)."""
    encoder_dt: float = 0.005
    """Physics step [s] used for the encoder filter (and the meaning of one encoder_lag step)."""
    rotor_coupling: float = 0.0
    """Scale of the knee rotor inertia cross term between hip and knee (coupled group only; 1 = the full knee
    armature, 0 = off = diagonal armature only). See the module docstring."""
    rotor_coupling_dt: float = 0.005
    """Physics step [s] used for the joint acceleration of the cross term."""
    rotor_coupling_filter: float = 1.0
    """Low-pass factor per physics step on that acceleration (1 = unfiltered)."""
    hip_suffix: str = "_hip_joint"
    knee_suffix: str = "_knee_joint"
    min_delay: int = 0
    """Minimum command delay [physics steps]."""
    max_delay: int = 0
    """Maximum command delay [physics steps]."""
    backlash_range: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)
    """Full backlash width range at the joint [rad], sampled per env and joint at reset."""
    voltage_scale_range: tuple[float, float] = (1.0, 1.0)
    """Battery voltage / nominal voltage, sampled per env at reset. Scales no-load speed and stall torque."""
    gain_scale_range: tuple[float, float] = (1.0, 1.0)
    """Factor range on Kp and on Kd (sampled independently per env and joint at reset)."""
    friction_range: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)
    """Coulomb friction torque range at each motor output [N*m, joint side], sampled per env and joint at reset."""
    friction_vel_eps: float = 0.1
    """Speed scale of the smoothed friction sign tanh(v / eps) [rad/s]."""
    viscous_range: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)
    """Viscous friction coefficient range at each motor output [N*m*s/rad, joint side], per env and joint at reset."""
    stribeck_range: tuple[float, float] = (0.0, 0.0)
    """Stribeck (breakaway) friction range at each motor output [N*m, joint side]: extra friction
    c_s * exp(-(v / stribeck_vel)^2) near standstill, per env and joint at reset."""
    stribeck_vel: float = 0.2
    """Stribeck velocity v_s [rad/s, joint side]."""
    stiction_range: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)
    """Stick-slip friction force F_s range [N*m, joint side], sampled per env and joint at reset (0 = off)."""
    stiction_load_range: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)
    """Load-proportional stiction coefficient c range (gear mesh friction, clamped to <= 0.9), per env and joint at
    reset: bound F_s + c * |gear torque|; back-drive efficiency ~ 1 - c, forward ~ 1 / (1 + c). 0 = off."""
    stiction_stiffness: float = 100.0
    """Stick spring stiffness k_s [N*m/rad]; must be well above Kp (stick band +-F_s/Kp, pre-slide F_s/k_s)."""
    stiction_damping: float = 1.0
    """Stick spring damping c_s [N*m*s/rad] (k_s 100, c_s 1 is free of chatter at 5 ms for inertia >= 0.01)."""
    joint_offset_range: float = 0.0
    """Joint zero offset (homing error) half range [rad, motor side]: uniform in +-value per env and motor output."""
    viscous_sat: float | dict[str, float] = 1.0e6
    """Upper bound of the viscous friction torque |c_v * speed| [N*m], one value or {joint regex: value}."""
    kd_scale_range: tuple[float, float] | dict[str, tuple[float, float]] = (1.0, 1.0)
    """Extra factor range on Kd only (drive velocity gain), one (lo, hi) or {joint regex: (lo, hi)}, sampled per env
    and joint at reset, applied on top of gain_scale_range."""
    gain_scale_coupled: bool = False
    """Use one random factor for Kp and Kd (drive torque-constant error) instead of two independent ones."""
    friction_follows_gain: bool = False
    """Multiply the sampled viscous and stiction friction by the sampled Kp factor (keeps the friction / Kp ratio
    identified by the chirp while the absolute torque scale, i.e. the real Kt, is unknown)."""
    target_limits: dict | None = None
    """Joint name regex -> (lower, upper) joint target limit [rad], applied before the motor transform."""
    servo_vel_limit: dict | None = None
    """Motor name regex (hip / knee / roll joint names) -> velocity limit of the servo [rad/s, joint side].
    With it the PD acts as a cascaded position -> velocity loop whose velocity setpoint is clamped."""
    servo_vel_limit_scale_range: tuple[float, float] = (1.0, 1.0)
    """Factor range on servo_vel_limit, sampled per env and joint at reset."""
