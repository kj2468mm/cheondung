"""Support margin before a backward tip-over on the up stairs (dump of cheondung_stairs_check.py --dump fwd).

Usage: python support_margin_study.py <dump tag> [<dump tag> ...] [--levels 5 8]
Margin = horizontal distance [m], along the body's forward direction, from the rearmost foot in contact to the base
position (+ = base in front of the rearmost support foot, negative = behind all feet: nothing holds a backward
fall). Forward direction = front feet centre minus rear feet centre (feet order FL FR RL RR), horizontal.
Prints the margin of the robots that stay upright (whole run) against the tipped ones (-1.0 / -0.6 / -0.3 s and the
last second), split by tip direction, and the share of time below a few candidate thresholds.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np

args = sys.argv[1:]
l0, l1 = 5, 8
if "--levels" in args:
    k = args.index("--levels"); l0, l1 = int(args[k + 1]), int(args[k + 2]); args = args[:k] + args[k + 3:]
TH = (-0.05, 0.0, 0.03, 0.06, 0.10)
up_m, up_gap, tip_last, rows = [], [], [], []
for tag in args:
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    pos, g, lvl, foot, force = d["pos"], d["g"], d["level"], d["foot"], d["force"]
    lo, hi = float(d["geom"][0][0]), float(d["geom"][0][1])
    dt = float(d["dt"])
    fwd = foot[:, :, :2, :2].mean(2) - foot[:, :, 2:, :2].mean(2)          # (T, N, 2)
    fwd = fwd / np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-6)
    along = np.einsum("tnkc,tnc->tnk", foot[..., :2] - pos[:, :, None, :2], fwd)  # foot ahead of base (+) [m]
    contact = np.linalg.norm(force, axis=-1) > 5.0
    rear = np.where(contact, along, np.inf).min(-1)                          # rearmost contact foot, rel. base
    margin = np.where(np.isfinite(rear), -rear, np.nan)                      # base ahead of it (+)
    pitch = np.degrees(np.arctan2(-g[..., 0], -g[..., 2]))
    roll = np.degrees(np.arctan2(g[..., 1], -g[..., 2]))
    for i in np.nonzero((lvl >= l0) & (lvl <= l1))[0]:
        h = lo + (lvl[i] + 0.5) / 10 * (hi - lo)
        up = g[:, i, 2] < -0.5
        if up.all():
            climbed = (pos[-1, i, 2] - pos[0, i, 2]) / h
            (up_m if climbed >= 3.5 else up_gap).append(margin[:, i])
            continue
        e = int(np.argmin(up))
        kind = "side" if abs(roll[e, i]) >= 45 else ("back" if pitch[e, i] > 45 else "fwd")
        at = lambda s: margin[max(e - int(s / dt), 0), i]
        tip_last.append((kind, margin[max(e - int(1.0 / dt), 0):e, i]))
        rows.append((kind, h * 100, at(1.0), at(0.6), at(0.3), pitch[max(e - int(0.6 / dt), 0), i]))

def q(x):
    x = np.concatenate(x) if len(x) else np.zeros(0)
    x = x[np.isfinite(x)]
    if not len(x):
        return "-"
    p = np.percentile(x, (1, 5, 25, 50, 75))
    sh = " ".join(f"{np.mean(x < t) * 100:4.1f}" for t in TH)
    return f"p1 {p[0]*100:5.1f} p5 {p[1]*100:5.1f} p25 {p[2]*100:5.1f} med {p[3]*100:5.1f} p75 {p[4]*100:5.1f} cm | below {TH}: {sh} %"

print(f"=== {' '.join(args)}: levels {l0}-{l1}")
print(f"upright, 4+ steps climbed (n {len(up_m)}), whole run: {q(up_m)}")
print(f"upright, fewer steps      (n {len(up_gap)}), whole run: {q(up_gap)}")
for kind in ("back", "side", "fwd"):
    sel = [m for k, m in tip_last if k == kind]
    print(f"tipped {kind:4s} (n {len(sel)}), last 1 s:   {q(sel)}")
    r = np.array([x[2:] for x in rows if x[0] == kind], dtype=float)
    if len(r):
        med = np.nanmedian(r, axis=0)
        print(f"    margin cm at -1.0 / -0.6 / -0.3 s: median {med[0]*100:.1f} / {med[1]*100:.1f} / {med[2]*100:.1f};"
              f" share below 0 at -0.6 s {np.nanmean(r[:, 1] < 0) * 100:.0f} %, at -0.3 s {np.nanmean(r[:, 2] < 0) * 100:.0f} %;"
              f" pitch -0.6 s median {np.nanmedian(r[:, 3]):.0f} deg")
