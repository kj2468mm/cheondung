"""Static reach check for a single ledge (sagittal plane, rl_odo FK constants, body collision box of the URDF).

Question: how high a ledge allows the pose "leading feet on top, trailing feet on the lower floor, body box clear of
the ledge corner"? That pose is a necessary step of any climb without a jump and without resting the body on the
edge. Checked for the joint target clamps (hip -116..108, knee -44..68 deg) and for the range the policy can
command (action scale 0.25 rad, actions clamped to +-5 -> targets within +-71.6 deg of the default pose 0).
Also prints the foot lift with a level body and the belly clearance.
Usage: python ledge_reach.py
"""
import numpy as np

A = np.array([0.3097, 0.3087]); Dp = np.array([0.3455, 0.2047]); G = np.array([0.2557, 0.1738])
FC = G + np.array([0.0265, -0.0974]); DA = Dp - A; GD = G - Dp; FG = FC - G
HIP_X = 0.15075
R_FOOT = 0.0127          # contact sphere radius [m] (standing: hip axis 0.2323 + R = 0.245 above the floor)
BOX_X = (-0.0200 - 0.2865, -0.0200 + 0.2865)   # base collision box in the base frame [m]
BOX_Z = (0.0537 - 0.0901, 0.0537 + 0.0901)
WALL = 0.0               # wall face at x = 0, ledge top for x > 0


def rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


def fk(h, k):
    a = rot(DA, h); b = rot(GD, h + k); c = rot(FG, h)
    return a[0] + b[0] + c[0], a[1] + b[1] + c[1]


def leg_set(hip_lim, knee_lim, step=1.0):
    hh = np.radians(np.arange(hip_lim[0], hip_lim[1] + 0.1, step))
    kk = np.radians(np.arange(knee_lim[0], knee_lim[1] + 0.1, step))
    H, K = np.meshgrid(hh, kk, indexing="ij")
    px, pz = fk(H, K)
    return px.ravel(), pz.ravel()


def straddle_ok(h_l, px, pz, lead_sign, margin=0.02):
    """lead_sign +1: front feet on top (walking forward), -1: rear feet on top (walking backward).
    Frame: u = horizontal toward the ledge, w = up; xl = body x times lead_sign; th >= 0 = leading end up:
    u = xl cos th - z sin th, w = xl sin th + z cos th."""
    best = None
    lx = HIP_X + lead_sign * px          # leading foot in the body frame (xl, z)
    tx = -HIP_X + lead_sign * px         # trailing foot
    for th in np.radians(np.arange(0.0, 50.1, 1.0)):
        c, s = np.cos(th), np.sin(th)
        lu, lw = lx * c - pz * s, lx * s + pz * c
        tu, tw = tx * c - pz * s, tx * s + pz * c
        # trailing feet: for every base height Z the rearmost foot position that touches the floor (5 mm bins)
        bins = np.round(tw / 0.005).astype(int)
        b0 = bins.min()
        min_tu = np.full(bins.max() - b0 + 1, np.inf)
        np.minimum.at(min_tu, bins - b0, tu)
        Z = h_l + R_FOOT - lw                                  # base height for each leading-leg pose
        need = np.round((R_FOOT - Z) / 0.005).astype(int) - b0
        ok_t = (need >= 0) & (need < len(min_tu))
        mt = np.where(ok_t, min_tu[np.clip(need, 0, len(min_tu) - 1)], np.inf)
        for d in (0.03, 0.08, 0.14):
            X = WALL + d - lu
            ok = ok_t & (X + mt < WALL - 0.03)
            if not ok.any():
                continue
            for cx in BOX_X:
                for cz in BOX_Z:
                    xl = lead_sign * cx
                    wu = X + xl * c - cz * s
                    ww = Z + xl * s + cz * c
                    ok &= ~((wu > WALL) & (ww < h_l + margin))
            ru, rw = WALL - X, h_l + margin - Z                # ledge corner seen from the base
            cxl = ru * c + rw * s
            cz_b = -ru * s + rw * c
            cxb = lead_sign * cxl
            ok &= ~((cxb > BOX_X[0]) & (cxb < BOX_X[1]) & (cz_b > BOX_Z[0]) & (cz_b < BOX_Z[1]))
            if ok.any():
                k = np.flatnonzero(ok)[0]
                if best is None or np.degrees(th) < best[0]:
                    best = (np.degrees(th), Z[k])
        if best is not None:
            return True, best[0], best[1]
    return False, None, None


def main():
    stand = -fk(0.0, 0.0)[1]
    print(f"standing: hip axis {100 * (stand + R_FOOT):.1f} cm above the floor, belly (box bottom) "
          f"{100 * (stand + R_FOOT + BOX_Z[0]):.1f} cm, body box from {100 * BOX_X[0]:.1f} to {100 * BOX_X[1]:+.1f} cm")
    for name, hip in (("target clamps (hip -116..108)", (-116.0, 108.0)), ("policy range (hip +-71.6)", (-71.6, 71.6))):
        px, pz = leg_set(hip, (-44.0, 68.0))
        print(f"--- {name}: longest leg {-100 * pz.min():.1f} cm, shortest {-100 * pz.max():.1f} cm")
        row = []
        for x0 in np.arange(-0.20, 0.2001, 0.05):
            m = np.abs(px - x0) < 0.012
            row.append(f"{100 * x0:+.0f}: {100 * (stand + pz[m].max()):.0f}" if m.any() else f"{100 * x0:+.0f}: -")
        print("    foot lift above the floor with a level body at standing height, by foot position ahead of the hip [cm]: "
              + ", ".join(row))
        for lead, nm in ((+1, "forward (front feet up first)"), (-1, "backward (rear feet up first)")):
            best = None
            for h_l in np.arange(0.10, 0.401, 0.01):
                ok, th, Z = straddle_ok(h_l, px, pz, lead)
                if ok:
                    best = (h_l, th, Z)
            print(f"    {nm}: highest ledge with a straddle pose = "
                  + (f"{100 * best[0]:.0f} cm (smallest body pitch {best[1]:.0f} deg, base {100 * best[2]:.0f} cm above the lower floor)"
                     if best else "none"))


if __name__ == "__main__":
    main()
