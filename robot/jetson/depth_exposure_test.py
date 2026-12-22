"""D405 depth against exposure time, robot standing still (Jetson Nano, Python 3.6). Ends by itself after about a minute.

    sudo systemctl stop depth-auto; python3 -u ~/depth/depth_exposure_test.py; sudo systemctl start depth-auto

Steps: automatic exposure, fixed exposure times (gain raised to keep the brightness, up to the limit), automatic exposure
with an upper limit. Nothing is stored in the camera: the options are put back at the end.
Result file ~/depth/exposure_test.npz: per step 80x60 raw depth of 45 frames, exposure / gain, one colour picture."""
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

import depth_pre as pre

FIXED_MS = (16.0, 8.0, 4.0, 2.0, 1.0)
LIMIT_MS = (8.0, 4.0, 2.0)

ctx = rs.context()
dev = [d for d in ctx.query_devices() if "405" in d.get_info(rs.camera_info.name)][0]
cfg = rs.config()
cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
cfg.enable_stream(rs.stream.depth, pre.W, pre.H, rs.format.z16, pre.FPS)
cfg.enable_stream(rs.stream.color, pre.W, pre.H, rs.format.bgr8, pre.FPS)
pipe = rs.pipeline(ctx)
prof = pipe.start(cfg)
s = prof.get_device().first_depth_sensor()
print("firmware", dev.get_info(rs.camera_info.firmware_version), "usb", dev.get_info(rs.camera_info.usb_type_descriptor))
O = rs.option
for name in ("exposure", "gain", "enable_auto_exposure", "auto_exposure_limit", "auto_exposure_limit_toggle", "auto_gain_limit",
             "auto_gain_limit_toggle", "emitter_enabled", "laser_power", "visual_preset"):
    o = getattr(O, name, None)
    if o is None or not s.supports(o):
        print("  option %-27s not there" % name)
        continue
    r = s.get_option_range(o)
    print("  option %-27s now %-8g range %g .. %g step %g default %g" % (name, s.get_option(o), r.min, r.max, r.step, r.default))
dec = rs.decimation_filter()
dec.set_option(O.filter_magnitude, pre.DECIMATE)
M = rs.frame_metadata_value
out = {}


def meta(f, k):
    return f.get_frame_metadata(k) if f.supports_frame_metadata(k) else -1


def put(o, v):
    """set_option with a second try: the camera sometimes refuses a value right after the automatic was switched off."""
    for k in range(5):
        try:
            s.set_option(o, v)
            return
        except RuntimeError as e:
            print("  %s = %g: %s, again" % (str(o).split(".")[-1], v, e), flush=True)
            time.sleep(0.2)
    raise SystemExit("option not accepted")


def grab(label, wait=1.2, n=45):
    t = time.time()
    while time.time() - t < wait:
        pipe.wait_for_frames(3000)
    raw, ex, ga, br, pic = [], [], [], [], None
    for _ in range(n):
        fs = pipe.wait_for_frames(3000)
        f, c = fs.get_depth_frame(), fs.get_color_frame()
        if not f:
            continue
        raw.append(np.array(dec.process(f).get_data(), dtype=np.uint16))
        ex.append(meta(f, M.actual_exposure))
        ga.append(meta(f, M.gain_level))
        if c:
            pic = np.array(c.get_data())
            br.append(pic[::8, ::8].mean())
    raw = np.array(raw)
    z = raw * SCALE
    lo, hi = pre.RANGE["d405"]
    ok = (z >= lo) & (z <= hi)
    noise = np.where(ok.all(0), z.std(0), np.nan)
    print("%-16s exposure %7.2f ms gain %5.0f brightness %5.1f usable %5.1f %%  noise over time, median %.2f mm"
          % (label, np.median(ex) / 1e3, np.median(ga), np.mean(br) if br else -1, 100 * ok.mean(), 1e3 * np.nanmedian(noise)), flush=True)
    out[label + "/raw"], out[label + "/meta"] = raw, np.array([ex, ga])
    if pic is not None:
        out[label + "/jpg"] = cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].reshape(-1)
    return np.median(ex), np.median(ga)


SCALE = s.get_depth_scale()
tog = [getattr(O, k, None) for k in ("auto_exposure_limit_toggle", "auto_exposure_limit")]
old = {o: s.get_option(o) for o in tog if o is not None and s.supports(o)}
try:
    put(O.enable_auto_exposure, 1)
    ex0, ga0 = grab("auto", 2.0)
    g = s.get_option_range(O.gain)
    for ms in FIXED_MS:
        if ms * 1e3 >= ex0 * 1.2:
            continue
        put(O.enable_auto_exposure, 0)
        put(O.exposure, ms * 1e3)
        put(O.gain, float(int(min(g.max, max(g.min, ga0 * ex0 / (ms * 1e3))))))
        grab("fixed %.0f ms" % ms)
    put(O.enable_auto_exposure, 1)
    if len(old) == 2:
        for ms in LIMIT_MS:
            put(tog[1], ms * 1e3)
            put(tog[0], 1)
            grab("limit %.0f ms" % ms, 2.0)
finally:
    for o, v in sorted(old.items(), key=lambda x: x[0] == tog[0]):      # the value first, then the switch
        put(o, v)
    put(O.enable_auto_exposure, 1)
    pipe.stop()
    i = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    np.savez(os.path.expanduser("~/depth/exposure_test.npz"), scale=SCALE, intr=np.array([i.fx, i.fy, i.ppx, i.ppy]), **out)
print("done")
