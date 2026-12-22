"""How the robots get on top of a single ledge (climb_up dump of cheondung_stairs_check.py --dump fwd|back).

Usage: python climb_study.py <dump tag> [min level] [h0 cm h1 cm]      (<Isaac Lab>/scripts/terrain_dump_<tag>.npz)
The robot starts in a pit (origin = pit floor, wall 1.0 m from the centre) and is commanded out of it.
Ledge height per robot = level midpoint of the tile's height range stored in the dump (5-25 cm if missing); for robots that got up it is
replaced by the measured final foot height. Leading feet = the pair that meets the wall first
(front when walking forward, rear when walking backward).
Per level: outcome counts; for the robots that got up: order and timing of the feet, body pitch while the leading
pair is up and the trailing pair is down, highest foot lift, joint angles at that lift against the target clamps,
torque peaks, body / leg contact; for the ones that fell: when and how.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np

D = np.degrees
LEG = ["FL", "FR", "RL", "RR"]
WALL = 1.0
LIM = {"hip": (-116.0, 108.0), "knee": (-44.0, 68.0), "roll": (-35.0, 35.0)}
EFFORT = {"roll": 16.6, "hip": 25.6, "knee": 20.5}
H0, H1 = 0.05, 0.25  # ledge height range of the tile [m]; replaced by the range stored in the dump


def med(x, f="{:.2f}"):
    x = [v for v in x if v == v]
    return f.format(np.median(x)) if x else "-"


def main():
    tag = sys.argv[1]
    lmin = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    dt = float(d["dt"])
    pos, g, q, tgt, tau = d["pos"], d["g"], d["q"], d["tgt"], d["tau"]
    foot, force = d["foot"], np.linalg.norm(d["force"], axis=-1)
    T, N = g.shape[:2]
    lvl = d["level"]
    global H0, H1
    geo = d["geom"][0] if "geom" in d.files else (0.05, 0.25)
    H0, H1 = (float(geo[0]), float(geo[1])) if float(geo[1]) > 0 else (0.05, 0.25)
    if len(sys.argv) > 4:  # ledge tiles store no height range in the dump: give it in cm
        H0, H1 = float(sys.argv[3]) / 100, float(sys.argv[4]) / 100
    sgn = np.sign(d["cmd"][0, 0])  # +1 forward, -1 backward
    lead, trail = ((0, 1), (2, 3)) if sgn > 0 else ((2, 3), (0, 1))
    pitch = D(np.arctan2(-g[..., 0], -g[..., 2]))  # + = nose up
    roll = D(np.arctan2(g[..., 1], -g[..., 2]))
    z0 = pos[0, :, 2]
    tip = g[..., 2] > -0.5
    hit = d["base_hit"] > 0.5
    print(f"=== {tag}: {N} robots, {T * dt:.0f} s, direction {'forward' if sgn > 0 else 'backward'}, "
          f"leading feet {LEG[lead[0]]} {LEG[lead[1]]}")
    print("level  ledge cm |  n  up  up+fell  not up: stuck / fell | time to get up s | feet order (first on top) |"
          " pitch deg while half up (median, extreme) | base hit s, leg hit % while climbing")
    allrows = []
    for L in range(lmin, 10):
        idx = np.flatnonzero(lvl == L)
        h_mid = H0 + (H1 - H0) * (L + 0.5) / 10
        up, upfell, stuck, fellonly = [], [], [], []
        t_up, order, p_half, p_ext, bh, lh = [], [], [], [], [], []
        for i in idx:
            on = (foot[:, i, :, 2] > h_mid - 0.045) & (force[:, i] > 5.0)  # foot loaded on the upper level [T, 4]
            first_on = np.where(on.any(0), on.argmax(0), -1)
            got_up = (pos[-25:, i, 2].mean() - z0[i] > 0.6 * h_mid) and (first_on >= 0).all()
            fell = bool(d["fell"][i])
            if got_up:
                (upfell if fell else up).append(i)
                k0, k1 = first_on.min(), first_on.max()
                t_up.append(k1 * dt)
                order.append("".join(LEG[j][0] + LEG[j][1] + " " for j in np.argsort(first_on)).strip())
                lead_up = max(first_on[list(lead)])
                trail_up = min(first_on[list(trail)])
                if trail_up > lead_up + 2:
                    seg = pitch[lead_up:trail_up, i]
                    p_half.append(np.median(seg))
                    p_ext.append(seg[np.abs(seg).argmax()])
                bh.append(hit[k0:k1 + 1, i].sum() * dt)
                lh.append(100.0 * d["leg_hit"][max(k0 - 50, 0):k1 + 1, i].mean())
                allrows.append((i, L, k0, k1, first_on, fell))
            else:
                (fellonly if fell else stuck).append(i)
        oc = {}
        for o in order:
            oc[o] = oc.get(o, 0) + 1
        otxt = ", ".join(f"{k} x{v}" for k, v in sorted(oc.items(), key=lambda kv: -kv[1])[:2])
        print(f"{L:5d} {h_mid * 100:8.1f} | {len(idx):2d} {len(up):3d} {len(upfell):6d} {len(stuck):14d} / {len(fellonly):2d}"
              f" | {med(t_up, '{:.1f}'):>5s} | {otxt:34s} | {med(p_half, '{:+.0f}'):>4s} {med(p_ext, '{:+.0f}'):>4s}"
              f" | {med(bh):>5s} {med(lh, '{:.0f}'):>3s}")

    # the lift that puts each foot on top: height gained, how far the foot is tucked under the body, joints
    print()
    print("Feet that got on top (levels >= %d): the swing that lands on the upper level" % lmin)
    print("pair      n | lift above the lower floor cm (median, max) | foot below base cm at the apex (median, min) |"
          " hip deg / knee deg at the apex (median; 5-95 %) | clamp: hip -116..108, knee -44..68")
    for name, pair in (("leading", lead), ("trailing", trail)):
        lift, below, hipa, kneea, sat, kmax = [], [], [], [], [], []
        for i, L, k0, k1, first_on, fell in allrows:
            for j in pair:
                k = first_on[j]
                a = max(k - 40, 0)
                kz = a + foot[a:k + 1, i, j, 2].argmax()
                lift.append(100 * foot[kz, i, j, 2])
                below.append(100 * (pos[kz, i, 2] - foot[kz, i, j, 2]))
                hipa.append(D(q[kz, i, 3 * j + 1]))
                kneea.append(D(q[kz, i, 3 * j + 2]))
                tk = D(tgt[a:k + 1, i, 3 * j + 2])
                th = D(tgt[a:k + 1, i, 3 * j + 1])
                sat.append(tk.max() > 66.0)
                kmax.append(D(q[a:k + 1, i, 3 * j + 2]).max())
        if not lift:
            continue
        print(f"{name:8s} {len(lift):3d} | {np.median(lift):5.1f} {np.max(lift):5.1f} | {np.median(below):5.1f} {np.min(below):5.1f} |"
              f" hip {np.median(hipa):+5.0f} ({np.percentile(hipa, 5):+.0f}..{np.percentile(hipa, 95):+.0f})"
              f"  knee {np.median(kneea):+5.0f} ({np.percentile(kneea, 5):+.0f}..{np.percentile(kneea, 95):+.0f})"
              f" | knee target at the +68 clamp in {100 * np.mean(sat):.0f} % of these swings,"
              f" largest knee angle reached {np.median(kmax):.0f} (max {np.max(kmax):.0f})")

    # torque use while climbing (first foot on top - 1 s .. last foot on top)
    if allrows:
        print()
        print("Torque while climbing (|tau| p95 / max, N*m; limits roll 16.6, hip 25.6, knee 20.5):")
        for jn, jo in (("roll", 0), ("hip", 1), ("knee", 2)):
            for name, pair in (("leading", lead), ("trailing", trail)):
                v = np.concatenate([np.abs(tau[max(k0 - 50, 0):k1 + 1, i, [3 * j + jo for j in pair]]).ravel()
                                    for i, L, k0, k1, fo, fl in allrows])
                print(f"  {jn:4s} {name:8s} p95 {np.percentile(v, 95):5.1f}  max {v.max():5.1f}"
                      f"  share above 90 % of the limit {100 * np.mean(v > 0.9 * EFFORT[jn]):.1f} %")

    # robots that neither got up nor fell: how high the leading feet came and where
    print()
    print("Robots that did not get up (levels >= %d; fallen ones included up to their fall):" % lmin)
    print("level ledge cm  n | highest leading foot cm (median, max) | that apex: foot from the wall cm (- = before it) |"
          " time a leading foot is above the ledge s | base rise max cm | pitch extreme deg | leg hit % | closest base to wall m")
    for L in range(lmin, 10):
        h_mid = H0 + (H1 - H0) * (L + 0.5) / 10
        done = {r[0] for r in allrows}
        hz, fx, tab, br, pe, lh, cb = [], [], [], [], [], [], []
        for i in np.flatnonzero(lvl == L):
            if i in done:
                continue
            bad = tip[:, i] | hit[:, i]
            ke = bad.argmax() if bad.any() else T
            if ke < 25:
                continue
            fz = foot[:ke, i][:, list(lead), 2]
            kk, jj = np.unravel_index(fz.argmax(), fz.shape)
            hz.append(100 * fz.max())
            fx.append(100 * (np.abs(foot[kk, i, lead[jj], :2]).max() - WALL))
            tab.append((fz > h_mid).any(1).sum() * dt)
            br.append(100 * (pos[:ke, i, 2].max() - z0[i]))
            seg = pitch[:ke, i]
            pe.append(seg[np.abs(seg).argmax()])
            lh.append(100 * d["leg_hit"][:ke, i].mean())
            cb.append(np.abs(pos[:ke, i, :2]).max(-1).max() - WALL)
        if hz:
            print(f"{L:5d} {h_mid * 100:8.1f} {len(hz):2d} | {np.median(hz):5.1f} {np.max(hz):5.1f} | {med(fx, '{:+.0f}'):>4s} |"
                  f" {med(tab):>5s} | {med(br, '{:+.1f}'):>5s} | {med(pe, '{:+.0f}'):>4s} | {med(lh, '{:.0f}'):>3s} | {med(cb, '{:+.2f}')}")

    # falls: when (relative to the wall) and how
    print()
    print("Robots counted as fallen (levels >= %d):" % lmin)
    print("level  n fell | first event: base hit / tip nose-up / nose-down / sideways | feet on top at the event (median)"
          " | base centre from the wall m (median; + = already past it) | later tipped over %")
    for L in range(lmin, 10):
        idx = np.flatnonzero((lvl == L) & d["fell"])
        h_mid = H0 + (H1 - H0) * (L + 0.5) / 10
        kinds = {"hit": 0, "up": 0, "down": 0, "side": 0}
        nf, xr, later, zb, pb = [], [], [], [], []
        for i in idx:
            bad = tip[:, i] | hit[:, i]
            if not bad.any():
                continue
            k = bad.argmax()
            if hit[k, i] and not tip[k, i]:
                kinds["hit"] += 1
            elif abs(roll[k, i]) > abs(pitch[k, i]):
                kinds["side"] += 1
            elif pitch[k, i] > 0:
                kinds["up"] += 1
            else:
                kinds["down"] += 1
            nf.append(((foot[k, i, :, 2] > h_mid - 0.045) & (force[k, i] > 5.0)).sum())
            xr.append(np.abs(pos[k, i, :2]).max() - WALL)
            zb.append(100 * (pos[k, i, 2] - z0[i])); pb.append(pitch[k, i])
            later.append(tip[k:, i].any())
        print(f"{L:5d} {len(idx):6d} | {kinds['hit']:3d} {kinds['up']:3d} {kinds['down']:3d} {kinds['side']:3d} |"
              f" {med(nf, '{:.0f}'):>3s} | {med(xr, '{:+.2f}'):>6s} | {100 * np.mean(later) if later else 0:.0f}"
              f" | base rise {med(zb, '{:+.1f}')} cm, pitch {med(pb, '{:+.0f}')} deg at the event")


if __name__ == "__main__":
    main()
