"""Depth preprocessing of Cheondung, the ONE reference for robot and simulator (numpy only, Python 3.6+).

The Jetson (depth_pipeline.py, depth_record.py) and the simulator must use these numbers and preprocess().
    1. 640x480 z16 depth, x8 librealsense decimation filter -> 80x60, z16 raw units (metres = raw * scale)
    2. centre crop to 46 rows (rows 7 .. 52) -> 80x46
    3. no value (0) / nearer than NEAR / farther than FAR -> FAR
    4. divide by FAR -> float32 0 .. 1, array [row, column]
The D405 image is NOT rotated (camera mounted rolled 90 deg: image right = robot down / back, image down = robot left).
Not included: leg mask, D415-over-D405 rule in the overlap, validity channel.
"""
import numpy as np

RATE_HZ = 20.0
W, H, FPS = 640, 480, 30
DECIMATE = 8
OUT_H, OUT_W = 46, 80
RANGE = {"d415": (0.30, 3.0), "d405": (0.07, 1.0)}          # NEAR, FAR in metres


def crop(small):
    """Centre crop of a decimated image (rows and, for a wider stream, columns)."""
    r0, c0 = (small.shape[-2] - OUT_H) // 2, (small.shape[-1] - OUT_W) // 2
    return small[..., r0:r0 + OUT_H, c0:c0 + OUT_W]


def preprocess(small, scale, name):
    """Decimated raw image(s) [..., 60, 80] -> (encoder input 0..1 [..., 46, 80], mask of usable pixels)."""
    near, far = RANGE[name]
    d = crop(small).astype(np.float32) * np.float32(scale)
    ok = (d >= near) & (d <= far)
    return np.where(ok, d, np.float32(far)) / np.float32(far), ok
