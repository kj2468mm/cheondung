"""Read depth from the D415 and the D405 at the same time on the Jetson and report rate and image statistics.

Run on the Jetson: python3 ~/enc_test/depth_grab_test.py [seconds, default 8]
Saves the last depth frame of each camera to ~/enc_test/depth_<name>.npy (uint16, depth units as reported).
"""
import sys
import time

import numpy as np
import pyrealsense2 as rs

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
W, H, FPS = 640, 480, 30
OUT_W, OUT_H = 80, 46

ctx = rs.context()
cams = {}
for d in ctx.query_devices():
    name = d.get_info(rs.camera_info.name).split()[-1].lower()       # d415 / d405
    serial = d.get_info(rs.camera_info.serial_number)
    usb = d.get_info(rs.camera_info.usb_type_descriptor) if d.supports(rs.camera_info.usb_type_descriptor) else "?"
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipe = rs.pipeline(ctx)
    prof = pipe.start(cfg)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    cams[name] = dict(pipe=pipe, n=0, last=None, scale=scale, t_pre=0.0)
    print("%s serial %s usb %s depth scale %.6f m/unit" % (name, serial, usb, scale))


def downsample(z):
    """Median over blocks to OUT_H x OUT_W (invalid 0 values are ignored; all-invalid blocks stay 0)."""
    h, w = z.shape
    bh, bw = h // OUT_H, w // OUT_W
    z = z[:bh * OUT_H, :bw * OUT_W].reshape(OUT_H, bh, OUT_W, bw).transpose(0, 2, 1, 3).reshape(OUT_H, OUT_W, -1)
    zf = np.where(z > 0, z, np.nan).astype(np.float32)
    with np.errstate(all="ignore"):
        m = np.nanmedian(zf, axis=2)
    return np.nan_to_num(m)


t0 = time.time()
while time.time() - t0 < DUR + 1.0:
    for name, c in cams.items():
        ok, fs = c["pipe"].try_wait_for_frames(50)
        if not ok:
            continue
        f = fs.get_depth_frame()
        if not f:
            continue
        z = np.asanyarray(f.get_data())
        if time.time() - t0 < 1.0:                # first second: warm-up, not counted
            continue
        t1 = time.time()
        small = downsample(z)
        c["t_pre"] += time.time() - t1
        c["n"] += 1
        c["last"], c["small"] = z.copy(), small

for name, c in cams.items():
    c["pipe"].stop()
    z = c["last"]
    if z is None:
        print("%s: NO FRAMES" % name)
        continue
    m = z[z > 0].astype(np.float64) * c["scale"]
    print("%s: %.1f fps | valid %.1f %% | depth m: min %.3f p5 %.3f median %.3f p95 %.3f max %.3f | "
          "80x46 valid %.1f %% | downsample %.1f ms/frame"
          % (name, c["n"] / DUR, 100.0 * (z > 0).mean(), m.min(), np.percentile(m, 5), np.median(m),
             np.percentile(m, 95), m.max(), 100.0 * (c["small"] > 0).mean(), 1000.0 * c["t_pre"] / max(c["n"], 1)))
    np.save("/home/user/enc_test/depth_%s.npy" % name, z)
