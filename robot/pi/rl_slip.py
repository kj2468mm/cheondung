"""Hip roll slip detection and correction for Cheondung (RL23).

The roll output has no encoder. When the 18-lobe cycloid disc jumps one pin under load, the joint turns by one lobe
of the reducer output while the motor does not move:
    1/18 output turn -> 2:1 belt -> 1/36 joint turn = 10 deg = exactly 1.0 motor turn (36:1 overall)
so the error is always a whole number of motor turns on one roll drive.

Detection, only while standing still (walk policy in control, zero command, joints and body at rest for
SLIP_STAND_S): forward kinematics of the four legs (rl_odo.foot_pos) rotated by the IMU gravity gives the foot
heights; their deviation from the mean is the stance residual r (4 values, mm). The first stand of the session
(right after homing, known good) is the baseline. A later stand whose residual moved away from the baseline by more
than SLIP_TRIG_MM is tested against every candidate "leg L slipped k lobes" (L = 0..3, k in SLIP_TEETH): the
residual is recomputed with that roll angle corrected by k * 10 deg. A candidate is accepted when it brings the
residual back to the baseline within SLIP_FIT_MM, beats the second best candidate by SLIP_MARGIN_MM and is found
again on SLIP_CONFIRM stand samples in a row. A change that no candidate explains (new floor) becomes the new
baseline. One lobe moves the computed foot about 11-18 mm up or down and 37-40 mm sideways.

Correction: the home of that roll drive moves by k motor turns, ramped over SLIP_RAMP_S, so the observed angle and
the position targets move smoothly (no step for the policy). SLIP_AUTO False = detect and print only.
"""

import math as m

import rl_odo

SLIP_AUTO = True
TOOTH_DEG = 10.0            # joint angle per cycloid lobe (= 1 motor turn)
SLIP_TEETH = (1, -1, 2, -2)
SLIP_SETTLE_S = 0.5         # still time ignored first (the body settles) [s]
SLIP_STAND_S = 1.0          # averaged still time needed for a stand sample [s]
SLIP_SAMPLE_S = 2.0         # long stands give one sample per this time [s]
SLIP_QD_MAX = 0.3           # rad/s, every joint
SLIP_W_MAX = 0.1            # rad/s, body
SLIP_CMD_MAX = 0.02         # command (vx, vy, wz) magnitude for "no command"
SLIP_TRIG_MM = 4.0          # residual change from the baseline that starts the candidate test
SLIP_FIT_MM = 2.5           # max |residual - baseline| after the candidate correction
SLIP_MARGIN_MM = 3.0        # best candidate error + margin < second best error
SLIP_CONFIRM = 2            # stand samples in a row with the same candidate
SLIP_RAMP_S = 1.0           # home shift ramp time [s]


def residual(q, g):
    """Foot heights along up minus their mean [mm], from joint angles q (policy order) and gravity g (base frame)."""
    gn = m.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) or 1.0
    up = (-g[0] / gn, -g[1] / gn, -g[2] / gn)
    h = []
    for leg in range(4):
        p = rl_odo.foot_pos(q, leg)
        h.append(1000.0 * (p[0] * up[0] + p[1] * up[1] + p[2] * up[2]))
    a = sum(h) / 4.0
    return [x - a for x in h]


def _err(r, b):
    return max(abs(x - y) for x, y in zip(r, b))


def best_candidate(q, g, base):
    """-> (leg, k, err, second_err) of the best single-roll correction, err = max |r - base| [mm]."""
    res = []
    for leg in range(4):
        for k in SLIP_TEETH:
            qq = list(q)
            qq[3 * leg] += m.radians(k * TOOTH_DEG)
            res.append((_err(residual(qq, g), base), leg, k))
    res.sort()
    e0, leg, k = res[0]
    return leg, k, e0, res[1][0]


class RollSlipFix:
    """update(q, qd, w, g, cmd, mode) once per tick, before q is used. Applies the home ramp to jmap itself.
    offset[leg] = total correction applied so far [motor turns]; events = list of text lines."""

    def __init__(self, tick, jmap=None):
        self.dt = tick
        self.jmap = jmap
        self.base = None
        self.n = 0
        self.n_still = 0
        self.qs = [0.0] * 12
        self.gs = [0.0] * 3
        self.cand = None
        self.cand_n = 0
        self.ramp = []                 # [leg, turns left, turns per tick]
        self.offset = [0.0] * 4
        self.events = []
        self.last_r = None

    def _say(self, s):
        self.events.append(s)
        print('roll slip:', s)

    def _clear(self):
        self.n = 0
        self.qs = [0.0] * 12
        self.gs = [0.0] * 3

    def _sample(self):
        q = [x / self.n for x in self.qs]
        g = [x / self.n for x in self.gs]
        r = residual(q, g)
        self.last_r = r
        if self.base is None:
            self.base = r
            self._say('baseline ' + ' '.join(f'{x:+5.1f}' for x in r) + ' mm')
            return
        d = _err(r, self.base)
        if d < SLIP_TRIG_MM:
            self.cand, self.cand_n = None, 0
            self.base = [0.8 * b + 0.2 * x for b, x in zip(self.base, r)]     # follow slow changes
            return
        leg, k, e0, e1 = best_candidate(q, g, self.base)
        if e0 <= SLIP_FIT_MM and e0 + SLIP_MARGIN_MM < e1:
            if self.cand == (leg, k):
                self.cand_n += 1
            else:
                self.cand, self.cand_n = (leg, k), 1
            self._say(f'candidate leg {leg} k {k:+d} (change {d:.1f} mm, fit {e0:.1f}, next {e1:.1f}) '
                      f'{self.cand_n}/{SLIP_CONFIRM}')
            if self.cand_n >= SLIP_CONFIRM:
                self._apply(leg, k)
                self.cand, self.cand_n = None, 0
        else:
            self.cand, self.cand_n = None, 0
            self.base = r
            self._say(f'new baseline (change {d:.1f} mm, best fit {e0:.1f} leg {leg} k {k:+d}) '
                      + ' '.join(f'{x:+5.1f}' for x in r))

    def _turns(self, leg, k):
        """Motor turns to add to the home of this leg's roll drive for a +k lobe joint correction."""
        if self.jmap is None:
            return float(k)
        i_r = 3 * leg
        L = self.jmap.leg[i_r]
        return k * TOOTH_DEG / (TOOTH_DEG * self.jmap.side[L] * self.jmap.sr[L])

    def _apply(self, leg, k):
        h = self._turns(leg, k)
        steps = max(1, int(round(SLIP_RAMP_S / self.dt)))
        if SLIP_AUTO:
            self.ramp.append([leg, h, h / steps])
            self._say(f'CORRECT leg {leg} roll by {k:+d} lobe ({k * TOOTH_DEG:+.0f} deg, {h:+.1f} motor turn)')
        else:
            self._say(f'DETECTED leg {leg} roll {k:+d} lobe ({h:+.1f} motor turn), SLIP_AUTO off: not applied')

    def _step_ramp(self):
        for rp in self.ramp:
            leg, left, step = rp
            s = step if abs(step) < abs(left) else left
            if self.jmap is not None:
                i_r = 3 * leg
                self.jmap.home_of[i_r] += s
                L = self.jmap.leg[i_r]
                self.jmap.home[L + 8] = self.jmap.home_of[i_r]
            self.offset[leg] += s
            rp[1] = left - s
        self.ramp = [rp for rp in self.ramp if abs(rp[1]) > 1e-9]

    def busy(self):
        return bool(self.ramp)

    def update(self, q, qd, w, g, cmd, mode):
        if self.ramp:
            self._step_ramp()
            self._clear()
            return
        still = (mode == 0 and max(abs(c) for c in cmd[:3]) < SLIP_CMD_MAX
                 and max(abs(x) for x in qd) < SLIP_QD_MAX
                 and max(abs(x) for x in w) < SLIP_W_MAX)
        if not still:
            if self.n * self.dt >= SLIP_STAND_S:
                self._sample()
            self._clear()
            self.n_still = 0
            return
        self.n_still += 1
        if self.n_still * self.dt <= SLIP_SETTLE_S:
            return
        self.n += 1
        for i in range(12):
            self.qs[i] += q[i]
        for i in range(3):
            self.gs[i] += g[i]
        if self.n * self.dt >= SLIP_SAMPLE_S:
            self._sample()
            self._clear()
