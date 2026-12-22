"""Encoder servo model helpers (see enc_fit.py)."""
import numpy as np

SUB = 4          # physics steps per policy step
DTP = 5.0        # ms


def motor_model(tg, delay_ms, dead_ms, tau_ms):
    """tg [T, 12] commands -> modelled motor target position sampled at the policy steps (before the new command)."""
    n = len(tg); shift = int(round((delay_ms + dead_ms) / DTP))
    u = np.repeat(tg, SUB, 0)                                    # command k covers physics steps 4k .. 4k+3
    u = np.concatenate([np.repeat(u[:1], shift, 0), u])[:n * SUB]
    if tau_ms > 0:
        a = 1 - np.exp(-DTP / tau_ms); y = np.empty_like(u); y[0] = u[0]
        for i in range(1, len(u)):
            y[i] = y[i - 1] + a * (u[i] - y[i - 1])
        u = y
    # reading at policy step i is taken after physics step 4i - 1 (state at time 20 i)
    idx = np.clip(np.arange(n) * SUB - 1, 0, None)
    return u[idx]


def encoder(ql, mm, gap):
    m = ql.copy(); md = mm.copy()
    m[:, 2::3] += ql[:, 1::3]; md[:, 2::3] += mm[:, 1::3]
    mo = m + np.clip(md - m, -gap / 2, gap / 2)
    out = mo.copy(); out[:, 2::3] = mo[:, 2::3] - mo[:, 1::3]
    return out


