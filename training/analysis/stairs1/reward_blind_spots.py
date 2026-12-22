"""Check suspected blind spots of the Jump reward on 19 s forward dumps (cheondung_stairs_check.py --dump fwd).

Usage: python reward_blind_spots.py <tag,tag,...>
Per step height: share of upright time without progress, what the tracking terms pay per second then, what the visible costs take,
climbing pay per step, time the rear pair needs after the front pair, when tip-overs happen, tilt direction, pitch of robots that
make a step against robots that tip over."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np

TAGS = sys.argv[1].split(",")
RAD = np.degrees
rows = {}
for tag in TAGS:
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    dt, lo, hi = float(d["dt"]), float(d["geom"][0][0]), float(d["geom"][0][1])
    pos, g, v, w, q, qd, tgt, tau = (d[k] for k in ("pos", "g", "v", "w", "q", "qd", "tgt", "tau"))
    foot, fz, leg = d["foot"], d["force"], d["leg_hit"]
    up = g[..., 2] < -0.5
    n1 = int(round(1.0 / dt))
    for i in np.nonzero(d["level"] >= 3)[0]:
        h = lo + (d["level"][i] + 0.5) / 10 * (hi - lo)
        bad = np.nonzero(~up[:, i])[0]
        e = int(bad[0]) if len(bad) else pos.shape[0] - 1
        if e < n1:
            continue
        cmd = d["cmd"][i]
        z = pos[: e + 1, i, 2] - pos[0, i, 2]
        best = np.maximum.accumulate(z)
        # no progress: the best body height grew less than 2 cm within the next second, robot still below 4.5 steps
        fut = best[np.minimum(np.arange(e + 1) + n1, e)]
        stall = (fut - best < 0.02) & (best < 4.5 * h)
        stall[max(0, e - n1):] = False
        stall[:n1] = False
        ev = np.sum((v[: e + 1, i, :2] - cmd[:2]) ** 2, axis=1)
        pay = (1.5 * np.exp(-ev / 0.25) + 0.5 * np.exp(-ev / 0.01) + 1.0 * np.exp(-ev / 0.0625)
               + 0.5 * np.exp(-(v[: e + 1, i, 0] - cmd[0]) ** 2 / 0.04) + 0.5 * np.exp(-(v[: e + 1, i, 1] - cmd[1]) ** 2 / 0.04)
               + 1.0 * np.exp(-(w[: e + 1, i, 2] - cmd[2]) ** 2 / 0.25))
        a = tgt[: e + 1, i] / 0.25
        cost = (2e-4 * np.sum(tau[: e + 1, i] ** 2, 1) + 0.02 * np.sum(w[: e + 1, i, :2] ** 2, 1)
                + 0.01 * np.r_[0, np.sum(np.diff(a, axis=0) ** 2, 1)] + 2.5e-7 * np.r_[0, np.sum((np.diff(qd[: e + 1, i], axis=0) / dt) ** 2, 1)]
                + 0.2 * np.sum(np.abs(q[: e + 1, i, 0::3]), 1) + 1.0 * leg[: e + 1, i])
        # feet: level each foot has stood on so far
        c = fz[: e + 1, i, :, 2] > 5.0
        lv = np.where(c, np.round((foot[: e + 1, i, :, 2] - np.median(foot[:10, i, :, 2])) / h), 0)
        lv = np.maximum.accumulate(lv, axis=0)
        fr, rr = lv[:, :2].min(1), lv[:, 2:].min(1)
        lag, waits = [], []
        for s in range(1, 5):
            tf, tr = np.nonzero(fr >= s)[0], np.nonzero(rr >= s)[0]
            if len(tf) and len(tr):
                lag.append((tr[0] - tf[0]) * dt)
            elif len(tf):
                waits.append((e - tf[0]) * dt)
                break
        pitch = RAD(np.arctan2(-g[: e + 1, i, 0], -g[: e + 1, i, 2]))
        roll = RAD(np.arctan2(g[: e + 1, i, 1], -g[: e + 1, i, 2]))
        tip = len(bad) > 0 and z[-1] < 4.8 * h
        last_gain = np.nonzero(best[-1] - best > 0.01)[0]
        since = (e - (last_gain[-1] if len(last_gain) else 0)) * dt
        r = rows.setdefault(round(h * 100, 1), [])
        r.append(dict(T=e + 1, stall=stall.sum(), pay=pay[stall].sum(), cost=cost[stall].sum(), pay_go=pay[~stall].sum(), cost_go=cost[~stall].sum(),
                      go=(~stall).sum(), lag=lag, waits=waits, tip=tip, since=since, pmax=np.percentile(pitch, 99), steps=z[-1] / h,
                      side=abs(roll[max(0, e - 2)]) > abs(pitch[max(0, e - 2)]), back=pitch[max(0, e - 2)] > 0,
                      p40=(pitch > 40).mean(), spd=np.mean(np.abs(v[: e + 1, i, 0])[stall]) if stall.any() else np.nan))
print("step |  n | no-progress share | tracking pay/s there (going) | visible costs/s there (going) | climb pay per step | rear after front s med p90 (n) | still waiting s med (n)")
for h, r in sorted(rows.items()):
    S = lambda k: sum(x[k] for x in r)
    lag = sum((x["lag"] for x in r), []); wt = sum((x["waits"] for x in r), [])
    f = lambda a, p: f"{np.percentile(a, p):.1f}" if len(a) else "-"
    print(f"{h:5.1f}| {len(r):3d}| {100 * S('stall') / S('T'):4.0f} %            | {S('pay') / max(S('stall'), 1):.2f} ({S('pay_go') / S('go'):.2f})                  | "
          f"{S('cost') / max(S('stall'), 1):.2f} ({S('cost_go') / S('go'):.2f})                    | {84 * h / 100:.1f}               | {f(lag, 50)} {f(lag, 90)} ({len(lag)})                  | {f(wt, 50)} ({len(wt)})")
print("\nstep | tipped | sideways / backward / forward | no new height since s: med, share > 2 s | pitch p99 deg: 4+ steps robots / tipped robots | time above 40 deg: 4+ / tipped")
for h, r in sorted(rows.items()):
    t = [x for x in r if x["tip"]]; ok = [x for x in r if not x["tip"] and x["steps"] >= 3.8]
    m = lambda a, k: f"{np.median([x[k] for x in a]):.2f}" if a else "-"
    print(f"{h:5.1f}| {len(t):3d}    | {sum(x['side'] for x in t)} / {sum((not x['side']) and x['back'] for x in t)} / {sum((not x['side']) and not x['back'] for x in t)} | "
          f"{m(t, 'since')}, {100 * np.mean([x['since'] > 2 for x in t]) if t else 0:.0f} % | {m(ok, 'pmax')} (n {len(ok)}) / {m(t, 'pmax')} | {m(ok, 'p40')} / {m(t, 'p40')}")
