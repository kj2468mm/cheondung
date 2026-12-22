"""Check a depth recording of depth_record.py (PC): lost frames, intervals, delay, usable pixels, clock to the Pi log.

python rec_check.py <rec folder> [--png out.png]
load(folder) returns dict: per camera raw / num / t_sensor / t_wall / t_mono / scale / full / full_num, 'clock', 'info';
and per camera 't_pi' = capture time on the Pi's wall clock (UTC seconds of the day).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jetson"))
import depth_pre as pre  # noqa: E402


def load(folder):
    parts, bad = [], []
    for p in sorted(glob.glob(os.path.join(folder, "part_*.npz"))):
        try:
            with np.load(p) as z:
                parts.append({k: z[k] for k in z.files})
        except Exception as e:  # noqa: BLE001
            bad.append((os.path.basename(p), str(e)))
    if not parts:
        raise SystemExit("no readable part in " + folder)
    out = {"bad": bad, "n_parts": len(parts), "clock": np.concatenate([p["clock"] for p in parts])}
    with open(os.path.join(folder, "info.json")) as f:
        out["info"] = json.load(f)
    for c in out["info"]["cams"]:
        d = {}
        for k in ("raw", "num", "t_sensor", "t_wall", "t_mono", "exp", "gain", "full", "full_num"):
            v = [p[c + "_" + k] for p in parts if len(p.get(c + "_" + k, ()))]       # exp, gain: since v191
            d[k] = np.concatenate(v) if v else np.zeros(0)
        d["scale"] = float(parts[0][c + "_scale"])
        age = d["t_wall"] - d["t_sensor"]
        fine = (age > -0.005) & (age < 0.5)                   # seen for ~1 s after the start of the D405: wrong stamps
        d["bad_stamp"] = int((~fine).sum())
        if fine.any():
            age = np.where(fine, age, np.median(age[fine]))   # those frames get the usual delay
            d["t_sensor"] = d["t_wall"] - age
        d["t_cap"] = d["t_mono"] - age                        # capture time, Jetson monotonic
        ck = out["clock"]
        if len(ck):
            off = np.unwrap(ck[:, 2] * 2 * np.pi / 864e5) * 864e5 / (2 * np.pi)
            pi = ((ck[:, 1] % 86400) + off / 1e3) - ck[:, 0]  # Pi seconds of the day minus Jetson monotonic
            d["t_pi"] = (d["t_cap"] + np.interp(d["t_cap"], ck[:, 0], pi)) % 86400
        out[c] = d
    return out


def cycles(d, rate=pre.RATE_HZ):
    """Index of the newest frame available at each cycle of the encoder (rate per second)."""
    t = np.arange(d["t_mono"][0], d["t_mono"][-1], 1.0 / rate)
    return np.searchsorted(d["t_mono"], t, side="right") - 1, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    r = load(a.folder)
    print("%d parts, unreadable: %s" % (r["n_parts"], r["bad"] or "none"))
    good, maps = True, {}
    for c, i in r["info"]["cams"].items():
        d = r[c]
        n = len(d["num"])
        if n < 2:
            print(c, "NO FRAMES")
            good = False
            continue
        ts, age = 1e3 * np.diff(d["t_cap"]), 1e3 * (d["t_wall"] - d["t_sensor"])
        miss = np.maximum(np.round(ts * pre.FPS / 1e3) - 1, 0).sum()      # by time: also counts a camera that was silent
        lost, again = miss / (miss + n), int((np.diff(d["num"]) < 0).sum())
        k, t = cycles(d)
        step = 1e3 * np.diff(d["t_cap"][k])
        old = 1e3 * (t - d["t_cap"][k])
        img, ok = pre.preprocess(d["raw"], d["scale"], c)
        near = (pre.crop(d["raw"]) > 0) & (pre.crop(d["raw"]) * d["scale"] < pre.RANGE[c][0])
        maps[c] = ok.mean(0)
        print("%s: %d frames, %.1f s, lost %.2f %%, interval ms median %.1f p99 %.1f max %.1f" % (
            c, n, d["t_cap"][-1] - d["t_cap"][0], 100 * lost, np.median(ts), np.percentile(ts, 99), ts.max()))
        if again:
            print("   camera was opened again %d time(s)" % again)
        if d["bad_stamp"]:
            print("   %d frame(s) with a wrong time stamp (set to read time - usual delay)" % d["bad_stamp"])
        print("   taken -> read ms: median %.1f p95 %.1f p99 %.1f max %.1f" % ((np.median(age),) + tuple(np.percentile(age, (95, 99, 100)))))
        print("   20 Hz cycles: %d, same frame twice %.1f %%, step ms mean %.1f p99 %.1f, frame age ms median %.1f p99 %.1f" % (
            len(k), 100 * (np.diff(k) == 0).mean(), step.mean(), np.percentile(step, 99), np.median(old), np.percentile(old, 99)))
        print("   usable pixels %.1f %% (frames p5 %.1f, p95 %.1f), no value %.1f %%, too near %.1f %%" % (
            (100 * ok.mean(),) + tuple(100 * np.percentile(ok.mean((1, 2)), (5, 95))) + (100 * (pre.crop(d["raw"]) == 0).mean(), 100 * near.mean())))
        good &= lost <= 0.05 and abs(step.mean() - 50) < 2.5
    ck = r["clock"]
    if len(ck):
        off = (ck[:, 2] + 432e5) % 864e5 - 432e5
        print("clock: %d points, Pi - Jetson %.3f s, spread %.1f ms, round trip median %.2f ms" % (len(ck), np.median(off) / 1e3, np.ptp(off), np.median(ck[:, 3])))
    else:
        print("clock: NO comparison with the Pi")
        good = False
    print("PASS" if good else "CHECK")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(maps), 3, figsize=(13, 3 * len(maps)), squeeze=False)
        for j, c in enumerate(maps):
            d = r[c]
            img, _ = pre.preprocess(d["raw"][[len(d["raw"]) // 2]], d["scale"], c)
            for x, (im, name) in enumerate(((img[0] * pre.RANGE[c][1], "middle frame [m]"), (maps[c], "share usable"),
                                            (pre.preprocess(d["raw"], d["scale"], c)[0].std(0) * pre.RANGE[c][1], "std over time [m]"))):
                fig.colorbar(ax[j][x].imshow(im), ax=ax[j][x])
                ax[j][x].set_title(c + " " + name)
        fig.tight_layout()
        fig.savefig(a.png, dpi=90)


if __name__ == "__main__":
    main()
