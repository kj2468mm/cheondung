"""Jetson: take one depth + colour snapshot from the D415 and the D405 and save a 2 x 2 panel image.

Run on the Jetson: python3 ~/enc_test/depth_snapshot.py [out dir, default ~/enc_test/snap]
Panel: top = colour images, bottom = depth (near = red, far = blue, black = no value). Depth range shown:
D415 0.2-3.0 m, D405 0.05-1.0 m (the planned clipping ranges). Also saves the raw depth in metres (.npy).
"""
import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

OUT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/enc_test/snap")
os.makedirs(OUT, exist_ok=True)
RANGE = {"d415": (0.2, 3.0), "d405": (0.05, 1.0)}
W, H = 640, 480


def colorize(z, lo, hi):
    v = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
    img = cv2.applyColorMap((255 - v * 255).astype(np.uint8), cv2.COLORMAP_JET)      # near = red
    img[z <= 0] = 0
    img[z > hi] = (60, 0, 0)                                                         # beyond the range: dark blue
    return img


ctx = rs.context()
tiles = {}
for d in ctx.query_devices():
    name = d.get_info(rs.camera_info.name).split()[-1].lower()
    cfg = rs.config()
    cfg.enable_device(d.get_info(rs.camera_info.serial_number))
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30)
    pipe = rs.pipeline(ctx)
    prof = pipe.start(cfg)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    for _ in range(45):                       # let exposure settle
        fs = pipe.wait_for_frames(5000)
    z = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale
    col = np.asanyarray(fs.get_color_frame().get_data()).copy()
    pipe.stop()
    lo, hi = RANGE.get(name, (0.1, 3.0))
    valid = z > 0
    inr = valid & (z <= hi)
    print("%s: valid %.1f %% | within %.2f-%.2f m: %.1f %% | beyond: %.1f %% | median of valid %.3f m | nearest %.3f m"
          % (name, 100 * valid.mean(), lo, hi, 100 * inr.mean(), 100 * (valid & (z > hi)).mean(),
             float(np.median(z[valid])) if valid.any() else -1, float(z[valid].min()) if valid.any() else -1))
    np.save(os.path.join(OUT, "depth_%s_m.npy" % name), z)
    dep = colorize(z, lo, hi)
    for img, txt in ((col, "%s colour" % name.upper()), (dep, "%s depth %.2f-%.1f m (red near, black none)" % (name.upper(), lo, hi))):
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    tiles[name] = (col, dep)

names = sorted(tiles, reverse=True)           # d415 left, d405 right
blank = np.zeros((H, W, 3), np.uint8)
top = np.hstack([tiles[n][0] if n in tiles else blank for n in names] or [blank])
bot = np.hstack([tiles[n][1] if n in tiles else blank for n in names] or [blank])
panel = np.vstack([top, bot])
p = os.path.join(OUT, "depth_panel.png")
cv2.imwrite(p, panel)
print("saved", p, panel.shape)
