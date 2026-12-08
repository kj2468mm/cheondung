"""Jetson: rate of both depth cameras with the librealsense decimation filter (native code) instead of numpy.

Run on the Jetson: python3 ~/enc_test/depth_rate_test.py [seconds, default 8]
"""
import sys
import time

import numpy as np
import pyrealsense2 as rs

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
ctx = rs.context()
cams = {}
for d in ctx.query_devices():
    name = d.get_info(rs.camera_info.name).split()[-1].lower()
    cfg = rs.config()
    cfg.enable_device(d.get_info(rs.camera_info.serial_number))
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipe = rs.pipeline(ctx)
    pipe.start(cfg)
    dec = rs.decimation_filter()
    dec.set_option(rs.option.filter_magnitude, 8)
    cams[name] = dict(pipe=pipe, dec=dec, n=0, t=0.0, shape=None, valid=0.0)

t0 = time.time()
while time.time() - t0 < DUR + 1.0:
    for name, c in cams.items():
        f = c["pipe"].poll_for_frames()
        if not f:
            continue
        d = f.get_depth_frame()
        if not d or time.time() - t0 < 1.0:
            continue
        t1 = time.time()
        z = np.asanyarray(c["dec"].process(d).get_data())
        c["t"] += time.time() - t1
        c["n"] += 1
        c["shape"], c["valid"] = z.shape, float((z > 0).mean())
    time.sleep(0.002)
for name, c in cams.items():
    c["pipe"].stop()
    print("%s: %.1f fps | decimated %s valid %.1f %% | filter %.2f ms/frame"
          % (name, c["n"] / DUR, c["shape"], 100 * c["valid"], 1000 * c["t"] / max(c["n"], 1)))
