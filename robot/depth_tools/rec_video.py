"""Make a film from a recording: colour above, depth below, D415 left, D405 right (turned upright).

python rec_video.py <rec folder> [--out film.mp4] [--start s] [--seconds s]      needs ffmpeg
Depth colours: red near, blue far (D415 0.3-3 m, D405 0.07-1 m), black = no value or beyond the range.
"""
import argparse
import glob
import io
import json
import os
import subprocess

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

FPS = 15
SIZE = {"d415": (640, 480), "d405": (360, 480)}
LUT = (colormaps["turbo"](np.clip((255 - np.arange(256)) / 200, 0, 1) * 0.92 + 0.04)[:, :3] * 255).astype(np.uint8)
LUT[:35] = 0                                                 # no value (0; the values 1-54 are JPEG blur at the edges)


def pictures(folder, cam):
    for p in sorted(glob.glob(os.path.join(folder, "part_*.npz"))):
        try:
            with np.load(p) as z:
                if cam + "_rgb_t" not in z.files:
                    continue
                r, v, t = z[cam + "_rgb"], z[cam + "_view"], z[cam + "_rgb_t"]
                ro, vo = np.r_[0, np.cumsum(z[cam + "_rgb_len"])], np.r_[0, np.cumsum(z[cam + "_view_len"])]
        except Exception as e:  # noqa: BLE001
            print("skipped", os.path.basename(p), e)
            continue
        for i in range(len(t)):
            yield t[i], r[ro[i]:ro[i + 1]].tobytes(), v[vo[i]:vo[i + 1]].tobytes()


def tile(cam, rgb, view):
    a = np.asarray(Image.open(io.BytesIO(rgb)).convert("RGB"))[:, :, ::1]
    d = LUT[np.asarray(Image.open(io.BytesIO(view)).convert("L"))]
    if cam == "d405":
        a, d = np.rot90(a, -1), np.rot90(d, -1)
    w, h = SIZE[cam]
    return np.vstack([np.asarray(Image.fromarray(np.ascontiguousarray(x)).resize((w, h), f)) for x, f in ((a, Image.BILINEAR), (d, Image.NEAREST))])


def log_clock(folder):
    """(Pi log name, Jetson monotonic time of t = 0 in that log) or ('', None)."""
    try:
        with open(os.path.join(folder, "pi.jsonl")) as f:
            m = [json.loads(x) for x in f if x.endswith("\n")]
    except OSError:
        return "", None
    m = [x for x in m if x["phase"] == 1 and x.get("t0") is not None and x["mono"] >= x["t0"]]
    if not m:
        return "", None
    m = [x for x in m if x["log"] == m[-1]["log"]]
    return m[-1]["log"], m[-1]["t0"] + min(x["j"] - x["mono"] for x in m)      # smallest delay = best clock comparison


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=1e9)
    a = ap.parse_args()
    out = a.out or os.path.join(a.folder, os.path.basename(os.path.normpath(a.folder)) + ".mp4")
    src = {c: pictures(a.folder, c) for c in SIZE}
    nxt = {c: next(s, None) for c, s in src.items()}
    if not any(nxt.values()):
        raise SystemExit("no pictures in " + a.folder)
    log, t_log = log_clock(a.folder)
    t0 = min(x[0] for x in nxt.values() if x)
    now = {c: np.zeros((960, SIZE[c][0], 3), np.uint8) for c in SIZE}
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1000x960", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n = 0
    k = int(a.start * FPS)
    while any(nxt.values()) and k < (a.start + a.seconds) * FPS:
        t = t0 + k / FPS
        for c in SIZE:
            new = None
            while nxt[c] and nxt[c][0] <= t:
                new, nxt[c] = nxt[c], next(src[c], None)
            if new:
                now[c] = tile(c, *new[1:])
        im = Image.fromarray(np.hstack([now["d415"], now["d405"]]))
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, 330, 16), fill=(0, 0, 0))
        dr.text((4, 2), "film %.1f s" % (k / FPS) + ("   %s t = %.1f s" % (log, t - t_log) if t_log else ""), fill=(255, 255, 255))
        for x, s in ((4, "D415 depth 0.3-3 m"), (644, "D405 depth 0.07-1 m")):
            dr.text((x, 484), s + ", red = near", fill=(255, 255, 255))
        ff.stdin.write(im.tobytes())
        k += 1
        n += 1
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print("%s  %.1f s, %.1f MB" % (out, n / FPS, os.path.getsize(out) / 1e6))


if __name__ == "__main__":
    main()
