"""Walking depth recording against the Pi log: usable pixels, intruding (leg) pixels and depth change per image cell,
standing against walking, and the floor plane seen while standing (camera tilt / height).
python walk_stats.py <rec folder> <pi log npz> <t0> <t1 (usable log seconds)> [--png out.png]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec_check as RC
import rec_video as RV
pre = RC.pre

folder, logf, T0, T1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else ""
R = RC.load(folder); L = np.load(logf)
name, j0 = RV.log_clock(folder)
print("Pi log of this recording:", name, "| log file:", os.path.basename(logf))
tl = L["t"] - L["t"][0]; cmd = L["cmd"]; g = L["g"]
pitch = np.degrees(np.arctan2(-g[:, 0], -g[:, 2])); roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2]))
r0 = (pre.H // pre.DECIMATE - pre.OUT_H) // 2
panels = []
for c in R["info"]["cams"]:
    d = R[c]; lo, hi = pre.RANGE[c]; inf = R["info"]["cams"][c]
    t = d["t_cap"] - j0
    use = (t >= T0) & (t <= T1)
    z = d["raw"][use].astype(np.float32)[:, r0:r0 + pre.OUT_H] * d["scale"]; t = t[use]
    i = np.clip(np.searchsorted(tl, t), 0, len(tl) - 1)
    c_abs = np.abs(cmd[i]).sum(1)
    walk = c_abs > 0.2; stand = c_abs < 1e-3
    # standing only when it has been standing for 1 s
    ok = (z >= lo) & (z <= hi); none = z <= 0; near = (z > 0) & (z < lo); far = z > hi
    print(f"\n== {c}: {len(t)} frames in t = {T0:.0f}..{T1:.0f} s, walking {walk.sum()} ({walk.sum() / 30:.0f} s), standing {stand.sum()} ({stand.sum() / 30:.0f} s)")
    for nm, m in (("standing", stand), ("walking", walk)):
        if m.sum() < 30: continue
        print(f"  {nm:9s} usable {100 * ok[m].mean():5.1f} %   no value {100 * none[m].mean():5.1f} %   too near {100 * near[m].mean():5.1f} %   too far {100 * far[m].mean():5.1f} %"
              f"   per-frame usable p5..p95 {100 * np.percentile(ok[m].mean((1, 2)), 5):.0f}..{100 * np.percentile(ok[m].mean((1, 2)), 95):.0f} %")
    zs = np.where(ok[stand], z[stand], np.nan); ref = np.nanmedian(zs, 0)                 # standing floor depth per cell
    intr = ok & (z < 0.75 * ref[None])                                                     # something clearly nearer than the standing floor
    chg = np.where(ok, np.abs(z - ref[None]) / ref[None], np.nan)
    for nm, m in (("standing", stand), ("walking", walk)):
        if m.sum() < 30: continue
        im = intr[m].mean(0)
        print(f"  {nm:9s} nearer than 0.75 x standing depth: {100 * intr[m].mean():4.1f} % of cells; cells hit in > 10 % of frames: {100 * (im > 0.1).mean():4.1f} %;"
              f"  depth change vs standing, median {100 * np.nanmedian(chg[m]):.1f} %  p90 {100 * np.nanpercentile(chg[m], 90):.1f} %")
    # where in the image the intrusions are (thirds: rows top/mid/bottom x cols left/mid/right)
    if walk.sum() > 30:
        im = intr[walk].mean(0); vm = ok[walk].mean(0)
        H, W = im.shape
        print("  walking, by image third (rows top..bottom x cols left..right): intruding % | usable %")
        for a in range(3):
            rs = slice(a * H // 3, (a + 1) * H // 3)
            print("    " + "  ".join("%4.1f" % (100 * im[rs, b * W // 3:(b + 1) * W // 3].mean()) for b in range(3)) + "   |   " + "  ".join("%3.0f" % (100 * vm[rs, b * W // 3:(b + 1) * W // 3].mean()) for b in range(3)))
        panels.append((c, ok[stand].mean(0), vm, im, ref))
    # floor plane while standing: points in the camera frame (x right, y down, z forward)
    fx = inf["fx"] / pre.DECIMATE; cx = inf["cx"] / pre.DECIMATE; cy = inf["cy"] / pre.DECIMATE - r0
    v, u = np.mgrid[0:pre.OUT_H, 0:pre.OUT_W]
    m = np.isfinite(ref)
    P = np.stack([(u[m] - cx) / fx * ref[m], (v[m] - cy) / fx * ref[m], ref[m]], 1)
    for _ in range(3):                                                                     # plane fit, drop outliers twice
        cen = P.mean(0); n = np.linalg.svd(P - cen)[2][2]; dist = (P - cen) @ n
        P = P[np.abs(dist) < 2.5 * dist.std() + 1e-4]
    if n @ cen > 0: n = -n                                                                 # normal points from the floor to the camera
    h = -(n @ cen)
    ax = n / np.linalg.norm(n)
    down = np.degrees(np.arcsin(np.clip(ax[2], -1, 1)))                                   # optical axis below the horizon of the floor plane
    print(f"  floor plane while standing: camera {1000 * h:.0f} mm above the floor, optical axis {down:.1f} deg below the floor's horizon, normal in the image frame (x right, y down, z fwd) = {np.round(ax, 3)}, fit rms {1000 * dist.std():.1f} mm, {len(P)} cells")
    sb = (tl >= T0) & (tl <= T1) & (np.abs(cmd).sum(1) < 1e-3)
    print(f"  body while standing (IMU): pitch {pitch[sb].mean():+.1f} deg (nose down +), roll {roll[sb].mean():+.1f} deg")
if png and panels:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(panels), 4, figsize=(15, 3.2 * len(panels)))
    for r, (c, vs, vw, im, ref) in enumerate(panels):
        for k, (a, ttl, vmax) in enumerate(((vs, "usable, standing", 1), (vw, "usable, walking", 1), (im, "nearer than standing floor, walking", 0.5), (ref, "standing depth m", None))):
            h_ = axs[r, k].imshow(a, vmin=0, vmax=vmax, cmap="viridis"); axs[r, k].set_title(f"{c}: {ttl}"); fig.colorbar(h_, ax=axs[r, k], shrink=0.7)
    fig.tight_layout(); fig.savefig(png, dpi=90); print("wrote", png)
