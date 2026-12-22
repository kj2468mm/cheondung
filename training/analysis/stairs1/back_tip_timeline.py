"""Last 1.2 s before a backward tip-over on the up stairs, frame medians, against upright climbers at the same pitch.

Usage: python back_tip_timeline.py <dump tag> [...] [--levels 5 8]
Columns per time before the tip: pitch deg, pitch rate deg/s, front / rear feet in contact (mean count), rear foot
force sum N, front force sum N, base vertical speed, base forward speed (body x), margin cm (base ahead of the
rearmost contact foot), rear hip / knee angle mean (rad, relative to the dump's q), front-minus-rear foot height cm.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np

args = sys.argv[1:]
l0, l1 = 5, 8
if "--levels" in args:
    k = args.index("--levels"); l0, l1 = int(args[k + 1]), int(args[k + 2]); args = args[:k] + args[k + 3:]
tl, ref = [], []
for tag in args:
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    pos, g, v, w, lvl, foot, force, q, tau = (d[k] for k in ("pos", "g", "v", "w", "level", "foot", "force", "q", "tau"))
    dt = float(d["dt"])
    fwd = foot[:, :, :2, :2].mean(2) - foot[:, :, 2:, :2].mean(2)
    fwd = fwd / np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-6)
    along = np.einsum("tnkc,tnc->tnk", foot[..., :2] - pos[:, :, None, :2], fwd)
    fn = np.linalg.norm(force, axis=-1)
    contact = fn > 5.0
    rear = np.where(contact, along, np.inf).min(-1)
    margin = np.where(np.isfinite(rear), -rear, np.nan) * 100
    pitch = np.degrees(np.arctan2(-g[..., 0], -g[..., 2]))
    roll = np.degrees(np.arctan2(g[..., 1], -g[..., 2]))
    feat = np.stack([pitch, np.degrees(w[..., 1]) * -1.0, contact[..., :2].sum(-1), contact[..., 2:].sum(-1),
                     fn[..., 2:].sum(-1), fn[..., :2].sum(-1), np.gradient(pos[..., 2], dt, axis=0), v[..., 0], margin,
                     q[..., [7, 10]].mean(-1), q[..., [8, 11]].mean(-1), tau[..., [7, 10]].mean(-1),
                     (foot[..., :2, 2].mean(-1) - foot[..., 2:, 2].mean(-1)) * 100,
                     along[..., 2:].mean(-1) * 100, along[..., :2].mean(-1) * 100], axis=-1)   # (T, N, F)
    n = int(1.2 / dt)
    for i in np.nonzero((lvl >= l0) & (lvl <= l1))[0]:
        up = g[:, i, 2] < -0.5
        if up.all():
            m = (pitch[:, i] > 34) & (pitch[:, i] < 42)
            if m.any():
                ref.append(feat[m, i])
            continue
        e = int(np.argmin(up))
        if abs(roll[e, i]) >= 45 or pitch[e, i] <= 45 or e < n:
            continue
        tl.append(feat[e - n:e + 1, i])
tl = np.array(tl)
names = "pitch  rate  nF   nR   F_rear F_front  vz    vx   margin hipR  kneeR tauHipR dz_FR  rearX frontX"
print(f"=== {' '.join(args)} levels {l0}-{l1}: {len(tl)} backward tips (pitch rate + = nose going up)")
print(" t s   " + names)
for s in (1.2, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0):
    k = tl.shape[1] - 1 - int(round(s / 0.02))
    med = np.nanmedian(tl[:, k], axis=0); mean = np.nanmean(tl[:, k], axis=0)
    med[2], med[3] = mean[2], mean[3]
    print(f"-{s:3.1f}  " + " ".join(f"{x:6.1f}" if abs(x) >= 10 else f"{x:6.2f}" for x in med))
r = np.concatenate(ref)
med = np.nanmedian(r, axis=0); mean = np.nanmean(r, axis=0); med[2], med[3] = mean[2], mean[3]
print("upright robots at pitch 34-42 deg (all such frames):")
print("      " + " ".join(f"{x:6.1f}" if abs(x) >= 10 else f"{x:6.2f}" for x in med))
print("  pitch rate there: p10 %.0f p50 %.0f p90 %.0f p99 %.0f deg/s" % tuple(np.percentile(r[:, 1], (10, 50, 90, 99))))
tr = tl[:, -31:-10, 1].ravel()
print("  pitch rate of tippers -0.6..-0.2 s: p10 %.0f p50 %.0f p90 %.0f deg/s" % tuple(np.percentile(tr, (10, 50, 90))))
# what is different 0.6 s before: no front contact?
k6 = tl.shape[1] - 1 - 30
print(f"  tippers at -0.6 s: no front foot in contact {np.mean(tl[:, k6, 2] == 0) * 100:.0f} %, no rear foot {np.mean(tl[:, k6, 3] == 0) * 100:.0f} %;"
      f" upright at the same pitch: no front {np.mean(r[:, 2] == 0) * 100:.0f} %, no rear {np.mean(r[:, 3] == 0) * 100:.0f} %")
