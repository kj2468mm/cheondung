"""Depth pipeline for the Jetson Nano: D415 + D405 -> preprocessing -> encoder (TensorRT) -> latent to the Pi (UDP).

Runs with a placeholder encoder until the depth student is trained; only the engine file changes afterwards.
Python 3.6 / numpy 1.13 / TensorRT 8.2 (no pycuda: device memory through libcudart with ctypes).

Run on the Jetson:
    python3 ~/depth/depth_pipeline.py --engine ~/enc_test/test_encoder_fp16.engine          (sends to the Pi)
    python3 ~/depth/depth_pipeline.py --engine ... --seconds 30 --send none                  (no network)
    python3 ~/depth/depth_pipeline.py --engine ... --dump ~/depth/dump          (save one preprocessed pair per report)

Preprocessing (must be the SAME in the simulator):
    1. depth in metres = raw * depth scale of the camera
    2. block downsample by 8 with the librealsense decimation filter (640x480 -> 80x60)
    3. centre crop to 46 rows (80x46)
    4. no value / nearer than NEAR / farther than FAR -> FAR
    5. scale to 0..1 by FAR
    The D405 image is NOT rotated (it is mounted rolled 90 deg; the simulated camera is rolled the same way).
All timing uses the monotonic clock (the wall clock jumps when the time server appears after a boot without router).
Not in here yet: mask of the robot's own legs, D415-over-D405 rule in the overlap (needs the camera poses).

Link to the Pi (wired, static addresses on eth0 next to DHCP: Pi 10.0.0.1, Jetson 10.0.0.2; works without a router):
    Jetson -> Pi, UDP 10.0.0.1:5606, every cycle (20 Hz since 2026-12-11), little endian, 149 bytes:
        magic "CDL1", uint32 sequence, double capture time (Jetson clock, s), uint8 flags (bit0 D415 fresh,
        bit1 D405 fresh), uint32 previous loop time in microseconds, 32 float32 latent.
    Pi -> Jetson, UDP 10.0.0.2:5607, optional acknowledgement, 21 bytes:
        magic "CDA1", uint32 sequence of the latent packet it answers, double Pi clock (s), uint8 Pi flags
        (bit0 policy uses the latent), uint32 reserved.
    The Jetson never depends on the acknowledgement: it only reports whether the Pi answers and the round trip time.
    The Pi must not depend on the Jetson either (no packet for 0.3 s -> latent = 0, see docs/pi_depth_link_plan.md).
"""
import argparse
import ctypes
import os
import select
import socket
import struct
import time

import numpy as np
import pyrealsense2 as rs
import tensorrt as trt

RATE_HZ = 20.0
W, H, FPS = 640, 480, 30
DECIMATE = 8
OUT_H, OUT_W = 46, 80
RANGE = {"d415": (0.30, 3.0), "d405": (0.07, 1.0)}          # NEAR, FAR in metres
STALE_S = 0.30                                              # a camera without a new frame for this long is "not fresh"
PACK = struct.Struct("<4sIdBI32f")
ACK = struct.Struct("<4sIdBI")
PI_ADDR, PI_PORT, ACK_PORT = "10.0.0.1", 5606, 5607
ACK_WAIT_S = 0.005                                          # per cycle, only while the Pi may answer
CAM_DEAD_S = 10.0                                           # with --exit-on-loss
PI_LOST_S = 1.0                                             # no acknowledgement for this long -> "pi: no answer"

# ---------------------------------------------------------------------------------------------------------------
# TensorRT engine with device buffers from libcudart
# ---------------------------------------------------------------------------------------------------------------
cuda = ctypes.CDLL("libcudart.so")
cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cuda.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
H2D, D2H = 1, 2


def check(err, what):
    if err != 0:
        raise RuntimeError("%s failed with CUDA error %d" % (what, err))


class Engine:
    def __init__(self, path):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.host, self.dev, self.ptrs, self.is_in = {}, {}, [], {}
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            arr = np.zeros(shape, dtype=trt.nptype(self.engine.get_binding_dtype(i)))
            p = ctypes.c_void_p()
            check(cuda.cudaMalloc(ctypes.byref(p), arr.nbytes), "cudaMalloc")
            self.host[name], self.dev[name], self.is_in[name] = arr, p, self.engine.binding_is_input(i)
            self.ptrs.append(int(p.value))
            print("binding %-8s %-6s %s %s" % (name, "input" if self.is_in[name] else "output", shape, arr.dtype))

    def run(self):
        for n, a in self.host.items():
            if self.is_in[n]:
                check(cuda.cudaMemcpy(self.dev[n], a.ctypes.data, a.nbytes, H2D), "copy in")
        if not self.ctx.execute_v2(self.ptrs):
            raise RuntimeError("TensorRT execute failed")
        for n, a in self.host.items():
            if not self.is_in[n]:
                check(cuda.cudaMemcpy(a.ctypes.data, self.dev[n], a.nbytes, D2H), "copy out")


# ---------------------------------------------------------------------------------------------------------------
# cameras
# ---------------------------------------------------------------------------------------------------------------
class Camera:
    def __init__(self, ctx, dev):
        self.name = dev.get_info(rs.camera_info.name).split()[-1].lower()      # d415 / d405
        serial = dev.get_info(rs.camera_info.serial_number)
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
        self.pipe = rs.pipeline(ctx)
        prof = self.pipe.start(cfg)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.dec = rs.decimation_filter()
        self.dec.set_option(rs.option.filter_magnitude, DECIMATE)
        self.near, self.far = RANGE[self.name]
        self.img = np.ones((OUT_H, OUT_W), dtype=np.float32)                   # all FAR until the first frame
        self.t_frame, self.n_frames, self.valid = 0.0, 0, 0.0
        self.t_sensor, self.domain = 0.0, ""                                   # frame timestamp (s) and its clock
        print("%s serial %s scale %.4f m/unit range %.2f-%.2f m" % (self.name, serial, self.scale, self.near, self.far))

    def update(self):
        """Take the newest waiting frame (if any) and preprocess it. Returns True if a new frame was used."""
        newest = None
        while True:
            fs = self.pipe.poll_for_frames()
            if not fs:
                break
            f = fs.get_depth_frame()
            if f:
                newest = f
                self.n_frames += 1
        if newest is None:
            return False
        small = np.asanyarray(self.dec.process(newest).get_data())             # 60 x 80 uint16
        r0 = (small.shape[0] - OUT_H) // 2
        d = small[r0:r0 + OUT_H, :OUT_W].astype(np.float32) * self.scale
        bad = (d < self.near) | (d > self.far)
        self.valid = 1.0 - float(bad.mean())
        d[bad] = self.far
        self.img = d / self.far
        self.t_frame = time.monotonic()
        self.t_sensor = newest.get_timestamp() / 1e3
        self.domain = str(newest.get_frame_timestamp_domain()).split(".")[-1]
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = run until stopped")
    ap.add_argument("--send", default="%s:%d" % (PI_ADDR, PI_PORT), help="host:port of the Pi, or 'none'")
    ap.add_argument("--dump", default="", help="folder for preprocessed images (one pair per report)")
    ap.add_argument("--report", type=float, default=5.0)
    ap.add_argument("--rate", type=float, default=RATE_HZ, help="cycles per second (default 20)")
    ap.add_argument("--repeat", type=int, default=1, help="run the encoder this many times per cycle (load test)")
    ap.add_argument("--exit-on-loss", action="store_true", help="exit when a camera is missing / silent (service)")
    a = ap.parse_args()

    eng = Engine(os.path.expanduser(a.engine))
    ctx = rs.context()
    cams = {}
    for dev in ctx.query_devices():
        c = Camera(ctx, dev)
        cams[c.name] = c
    for n in ("d415", "d405"):
        if n not in cams:
            print("WARNING: %s not found; its input stays at FAR" % n)
    if not cams and a.exit_on_loss:
        print("no camera found: exiting so the service restarts and looks again", flush=True)
        raise SystemExit(1)
    sock, dest = None, None
    if a.send and a.send != "none":
        host, port = a.send.split(":")
        sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
        sock.bind(("0.0.0.0", ACK_PORT))                   # acknowledgements come back to this socket
        sock.setblocking(False)
        print("sending to %s:%s, acknowledgements on port %d" % (host, port, ACK_PORT))
    sent_at, t_ack, pi_flags = {}, 0.0, 0                  # send time per sequence, time of the last acknowledgement
    if a.dump:
        a.dump = os.path.expanduser(a.dump)
        os.makedirs(a.dump, exist_ok=True)

    h = np.zeros_like(eng.host["h"])
    period = 1.0 / a.rate
    seq, t_start = 0, time.monotonic()
    t_next, t_rep = t_start, t_start
    acc = dict(n=0, pre=0.0, inf=0.0, loop=0.0, worst=0.0, late=0, age=0.0, stale=0, acks=0, rtt=0.0, err=0, sens=[])
    last_loop_us = 0
    try:
        while a.seconds <= 0 or time.monotonic() - t_start < a.seconds:
            now = time.monotonic()
            if now < t_next:
                time.sleep(t_next - now)
            elif now - t_next > period:                    # fell behind by more than one period: do not try to catch up
                acc["late"] += 1
                t_next = now
            t_next += period

            t0 = time.monotonic()
            flags, t_cap = 0, t0
            for bit, n in enumerate(("d415", "d405")):
                if n not in cams:
                    continue
                cams[n].update()
                if t0 - cams[n].t_frame < STALE_S:
                    flags |= 1 << bit
                    t_cap = min(t_cap, cams[n].t_frame)
                eng.host[n][0, 0] = cams[n].img
            if flags != 3:
                acc["stale"] += 1
            for n in cams:                                 # a camera silent for CAM_DEAD_S: restart to re-open it
                if t0 - max(cams[n].t_frame, t_start) > CAM_DEAD_S and a.exit_on_loss:
                    print("%s gave no frame for %.0f s: exiting so the service restarts" % (n, CAM_DEAD_S), flush=True)
                    raise SystemExit(1)
            t1 = time.monotonic()
            eng.host["h"][:] = h
            eng.run()
            h = eng.host["h_out"].copy()
            for _ in range(a.repeat - 1):                  # load test only: same inputs again, result unused
                eng.run()
            latent = eng.host["latent"].reshape(-1)
            t2 = time.monotonic()
            if sock is not None:
                try:
                    sock.sendto(PACK.pack(b"CDL1", seq, time.time() - (time.monotonic() - t_cap), flags, last_loop_us, *latent.tolist()), dest)
                    sent_at[seq] = time.monotonic()
                except OSError:                            # cable out / no route: keep running, count it
                    acc["err"] += 1
                while True:                                # wait up to ACK_WAIT_S for the answer to this packet
                    if not select.select([sock], [], [], ACK_WAIT_S)[0]:
                        break
                    try:
                        data, _ = sock.recvfrom(256)
                    except (BlockingIOError, OSError):
                        break
                    if len(data) == ACK.size and data[:4] == b"CDA1":
                        _, aseq, _, pi_flags, _ = ACK.unpack(data)
                        t_ack = time.monotonic()
                        if aseq in sent_at:
                            acc["acks"] += 1
                            acc["rtt"] += t_ack - sent_at.pop(aseq)
                        if aseq == seq:
                            break
                for k in [k for k in sent_at if k < seq - 50]:
                    del sent_at[k]
            t3 = time.monotonic()
            last_loop_us = int((t3 - t0) * 1e6)
            seq += 1
            acc["n"] += 1
            acc["pre"] += t1 - t0
            acc["inf"] += t2 - t1
            acc["loop"] += t3 - t0
            acc["worst"] = max(acc["worst"], t3 - t0)
            acc["age"] += t3 - t_cap
            wall = time.time()                             # age of the frames by their own timestamps (at send time)
            acc["sens"].append([wall - cams[n].t_sensor if n in cams else 0.0 for n in ("d415", "d405")])

            if t3 - t_rep >= a.report:
                n = max(acc["n"], 1)
                if sock is None:
                    link = "pi: not sending"
                elif t3 - t_ack < PI_LOST_S:
                    link = "pi: answers %d/%d, round trip %.1f ms, flags %d" % (
                        acc["acks"], acc["n"], 1e3 * acc["rtt"] / max(acc["acks"], 1), pi_flags)
                else:
                    link = "pi: no answer (send errors %d)" % acc["err"]
                print("%6.1f s | %.1f Hz | pre %.1f ms | encoder %.1f ms | loop %.1f ms (worst %.1f) | since grab %.0f ms | "
                      "late %d | not fresh %d | valid d415 %.0f %% d405 %.0f %% | frames used per s %s | latent[0:3] %s | %s"
                      % (t3 - t_start, acc["n"] / (t3 - t_rep), 1e3 * acc["pre"] / n, 1e3 * acc["inf"] / n,
                         1e3 * acc["loop"] / n, 1e3 * acc["worst"], 1e3 * acc["age"] / n, acc["late"], acc["stale"],
                         100 * cams["d415"].valid if "d415" in cams else -1,
                         100 * cams["d405"].valid if "d405" in cams else -1,
                         "/".join("%.0f" % (c.n_frames / (t3 - t_rep)) for c in cams.values()),
                         np.round(latent[:3], 3), link), flush=True)
                sa = np.array(acc["sens"]) * 1e3
                print("         frame age by sensor timestamp ms (d415 / d405; clock %s): mean %s  p99 %s  max %s"
                      % ("/".join(c.domain for c in cams.values()), np.round(sa.mean(0), 1),
                         np.round(np.percentile(sa, 99, axis=0), 1), np.round(sa.max(0), 1)), flush=True)
                if a.dump:
                    np.savez(os.path.join(a.dump, "pre_%06d.npz" % seq),
                             **{k: c.img for k, c in cams.items()})
                for c in cams.values():
                    c.n_frames = 0
                acc = dict(n=0, pre=0.0, inf=0.0, loop=0.0, worst=0.0, late=0, age=0.0, stale=0, acks=0, rtt=0.0, err=0, sens=[])
                t_rep = t3
    except KeyboardInterrupt:
        pass
    finally:
        for c in cams.values():
            c.pipe.stop()
    print("stopped after %d cycles" % seq)


if __name__ == "__main__":
    main()
