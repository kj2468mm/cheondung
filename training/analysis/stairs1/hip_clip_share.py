"""Share of upright time with the hip-pitch targets on the action clip, per stairs level (0.31 m tread dumps).

Usage: python hip_clip_share.py <terrain_dump_*.npz> ...   (uv run --no-sync python, numpy). Clip = min / max of the targets in the dump."""
import sys, numpy as np
names = [f"{l}_{j}" for l in ("FL", "FR", "RL", "RR") for j in ("roll", "hip", "knee")]
for f in sys.argv[1:]:
    d = np.load(f, allow_pickle=True)
    tgt, g, lev = d["tgt"], d["g"], d["level"]
    up = g[:, :, 2] < -0.5
    lo, hi = tgt.reshape(-1, 12).min(0), tgt.reshape(-1, 12).max(0)
    print(f.split("dump_")[1], "levels:", np.unique(lev))
    for L in (5, 6, 7, 8):
        sel = lev == L
        m = up[:, sel]
        t = tgt[:, sel][m]
        row = []
        for j in (1, 4, 7, 10):
            at_hi = np.mean(t[:, j] > hi[j] - 0.005) * 100
            at_lo = np.mean(t[:, j] < lo[j] + 0.005) * 100
            row.append(f"{names[j]} hi {at_hi:4.1f} lo {at_lo:4.1f}")
        print(f"  L{L} h {10 + (L + 0.5) * 1.8:4.1f} cm | " + " | ".join(row))
    print("  hip range rad:", " ".join(f"{names[j]} {lo[j]:+.3f}..{hi[j]:+.3f}" for j in (1, 4, 7, 10)))
