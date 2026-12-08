"""Leg odometry for Cheondung: body velocity from joint angles, gyro and gravity (RL21).

Forward kinematics of each leg (planar parallel linkage + roll, pins from the CAD, the same model that matches
the sim foot height) gives the foot sphere centre in the base frame. The two lowest feet along the gravity
direction are taken as the stance feet; a stance foot does not move on the ground, so
    v_base = -(dp/dt + w x p)
averaged over the two stance feet, then a moving average over ODO_WIN_S (one trot cycle) removes the
swing / stance switching ripple. Foot slip makes the estimate too high.
Cost: four FK evaluations and a few vector operations per tick (well below 0.1 ms on the Pi 4B).
"""

import math as m
from collections import deque

# FR pins from the CAD (x forward, z up) [m]; foot = foot-arc centre (sphere centre)
_A = (0.3097, 0.3087)
_D = (0.3455, 0.2047)
_G = (0.2557, 0.1738)
_FC = (_G[0] + 0.0265, _G[1] - 0.0974)
_DA = (_D[0] - _A[0], _D[1] - _A[1])
_GD = (_G[0] - _D[0], _G[1] - _D[1])
_FG = (_FC[0] - _G[0], _FC[1] - _G[1])
HIP_X = (0.15075, 0.15075, -0.15075, -0.15075)     # FL, FR, RL, RR (policy joint order)
PLANE_Y = (0.1337, -0.1337, 0.1337, -0.1337)
ROLL_Y = (0.0495, -0.0495, 0.0495, -0.0495)
ODO_WIN_S = 0.5                 # moving average window [s]


def _rot(v, a):
    """Rotate an xz vector about +y by a (a < 0 swings forward)."""
    c, s = m.cos(a), m.sin(a)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


def foot_pos(q, leg):
    """Foot sphere centre in the base frame (x, y, z) [m] from the 12 joint angles (roll, hip, knee per leg)."""
    r, h, k = q[3 * leg], q[3 * leg + 1], q[3 * leg + 2]
    a = _rot(_DA, h)
    b = _rot(_GD, h + k)
    c = _rot(_FG, h)
    px, pz = a[0] + b[0] + c[0], a[1] + b[1] + c[1]
    y0 = PLANE_Y[leg] - ROLL_Y[leg]
    cr, sr = m.cos(r), m.sin(r)
    return HIP_X[leg] + px, ROLL_Y[leg] + y0 * cr - pz * sr, y0 * sr + pz * cr


class LegOdometry:
    """update(q, w, g) once per tick -> (vx, vy) [m/s] in the base frame, smoothed over ODO_WIN_S."""

    def __init__(self, tick):
        self.dt = tick
        self.prev = None
        n = max(1, int(round(ODO_WIN_S / tick)))
        self.buf = deque(maxlen=n)
        self.sx = self.sy = 0.0

    def reset(self):
        self.prev = None
        self.buf.clear()
        self.sx = self.sy = 0.0

    def update(self, q, w, g):
        p = [foot_pos(q, leg) for leg in range(4)]
        prev, self.prev = self.prev, p
        if prev is None:
            return 0.0, 0.0
        gn = m.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) or 1.0
        up = (-g[0] / gn, -g[1] / gn, -g[2] / gn)
        h = [pi[0] * up[0] + pi[1] * up[1] + pi[2] * up[2] for pi in p]
        stance = sorted(range(4), key=h.__getitem__)[:2]
        vx = vy = 0.0
        for i in stance:
            x, y, z = p[i]
            dx = (x - prev[i][0]) / self.dt
            dy = (y - prev[i][1]) / self.dt
            vx -= dx + (w[1] * z - w[2] * y)     # w x p, x component
            vy -= dy + (w[2] * x - w[0] * z)     # w x p, y component
        vx, vy = 0.5 * vx, 0.5 * vy
        if len(self.buf) == self.buf.maxlen:
            ox, oy = self.buf[0]
            self.sx -= ox
            self.sy -= oy
        self.buf.append((vx, vy))
        self.sx += vx
        self.sy += vy
        n = len(self.buf)
        return self.sx / n, self.sy / n


def tel_line(vx, vy, boost=0):
    """Telemetry line to the controller: <O,vx_mm,vy_mm*CS> with the same XOR checksum as the command lines."""
    body = f'O,{int(round(vx * 1000))},{int(round(vy * 1000))}'
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f'<{body}*{c:02X}\n'
