"""Record the depth pictures of the D415 and the D405 while the robot walks (Jetson Nano, Python 3.6).

    python3 -u ~/depth/depth_record.py [--minutes 40] [--out ~/depth/rec]      stop: Ctrl-C, SIGTERM or `touch <out>/STOP`

Every camera frame (30 fps) is kept at the encoder's size before the crop (80x60 raw units, x8 decimation filter);
depth_pre.preprocess() gives the encoder input from it, a 20 Hz cycle is a subset. One full 640x480 frame per second.
A part file is written every 5 s (tmp file, fsync, rename), so a power cut costs at most the last part.
Only one program can use the cameras: depth_pipeline.py must not run at the same time.

<out>/rec_<Jetson start time>/part_NNNN.npz, <c> = d415 / d405:
    <c>_raw [n,60,80] uint16   <c>_num frame counter of the camera (starts again when the camera was reopened)   <c>_scale metres per unit
    <c>_t_sensor / <c>_t_wall / <c>_t_mono: sensor timestamp (Jetson wall clock), wall and monotonic time when read [s]
    <c>_full [k,480,640] uint16, <c>_full_num
    <c>_rgb, <c>_view: pictures for people to watch, 15 per second, JPEG files one after the other (uint8);
        <c>_rgb_len bytes per picture, <c>_rgb_t (Jetson monotonic) - _rgb 640x480 colour, _view 320x240 depth as grey
        (0 no value / out of range, 55 near .. 255 far limit). Only for watching: use _raw / _full for numbers. Off with --no-color.
    <c>_exp [us], <c>_gain (16 = x1): exposure of each frame as the camera reports it, -1 unknown (D405 exposure, class Exposure)
    clock [m,4]: Jetson monotonic [s], Jetson wall [s], Pi minus Jetson wall [ms, modulo one day], round trip [ms]
Live pictures (KJ 2026-12-22): the newest _rgb / _view pictures also go to TCP 127.0.0.1:5612, only from this Jetson itself;
live_view.py on the PC reads them through ssh. A slow viewer misses pictures, the recording does not wait for it.
The clock comparison uses the ICMP time stamps the Pi's kernel answers by itself (no program on the Pi, needs sudo here).
"""
import argparse
import json
import os
import queue
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

PI = "10.0.0.1"
DAY = 86400000.0
SILENT_S = 1.5                                               # no frame for this long: close and open that camera again
LIVE_PORT = 5612                                             # newest pictures for live_view.py, loopback only
EXPO_FILE = "~/depth/d405_exposure.txt"                      # D405: "auto", or the longest exposure in ms and the one for the dark
                                                             # ("4 16", also "4"); "compare 4 16" = in turn with "auto"
EXPO_DARK = 75.0                                             # longer than the first limit only as far as this brightness needs
EXPO_BRIGHT = 110.0                                          # wanted mean brightness of the picture (0 .. 255)
EXPO_SWAP_S = 4.0                                            # compare: this long the camera's automatic, then this long limited
MIN_FREE = 2e9                                               # bytes that stay free on the card


def exposure_step(us, gain, bright, ms_max, ms_dark=0.0):
    """Next (exposure us, gain) from those of the newest frame and its brightness: the exposure time first, up to ms_max,
    then the gain (16 .. 248), then in the dark the exposure again, up to ms_dark and only as far as EXPO_DARK needs.
    Walk of 2026-12-22 on polished tiles: 4 ms 3 % bad cells, 32 ms 14 %, but 4 ms at a brightness below 45 about 50 %."""
    light = max(bright, 2.0) / (us * max(gain, 16.0))        # brightness per exposure x gain
    want = EXPO_BRIGHT / light
    if want <= ms_max * 1e3 * 248:
        t = max(min(ms_max * 1e3, want / 16), 100.0)
        return int(t), int(min(max(want / t, 16), 248))
    return int(max(ms_max * 1e3, min(ms_dark * 1e3, EXPO_DARK / light / 248))), 248


class Exposure(threading.Thread):
    """Keeps the exposure of the D405 short (2026-12-22, KJ): its automatic takes ~32 ms indoors, so the floor texture smears
    while the robot walks, and it has neither a projector nor an exposure limit. Own thread; an option the camera refuses
    is tried again, a camera that is gone is left alone until it was opened again."""
    def __init__(self, rs, cam, mode):
        super(Exposure, self).__init__(daemon=True)
        w = mode.split()
        ms = [float(x) for x in w if x != "compare"]
        self.rs, self.cam, self.compare, self.ms, self.dark, self.auto = rs, cam, w[0] == "compare", ms[0], ms[-1], None
        self.set_to = None

    def put(self, *todo):
        s = self.cam.pipe.get_active_profile().get_device().first_depth_sensor()
        for o, v in todo:
            for k in range(4):
                try:
                    s.set_option(o, v)
                    break
                except RuntimeError:                         # normal right after the automatic was switched off
                    if k == 3:
                        raise
                    time.sleep(0.15)

    def step(self, now):
        O, c = self.rs.option, self.cam
        want = self.compare and int(now / EXPO_SWAP_S) % 2 == 0
        if want:
            if self.auto is not True:
                self.put((O.enable_auto_exposure, 1))
                self.auto, self.set_to = True, None
            return
        if c.exp <= 0 or c.bright is None:
            return
        us, g = exposure_step(c.exp, c.gain, c.bright, self.ms, self.dark)
        if self.auto is not False:
            self.put((O.enable_auto_exposure, 0))
            self.auto = False
        elif 0.87 < us * g / (c.exp * max(c.gain, 16.0)) < 1.15 and c.exp <= max(self.ms * 1e3, us) * 1.15:
            return
        if (us, g) != self.set_to:
            self.put((O.exposure, us), (O.gain, g))
            self.set_to = (us, g)

    def run(self):
        n = self.cam.restarts
        while True:
            time.sleep(0.3)
            c = self.cam
            if c.busy or c.off or not c.open or time.monotonic() - c.t_last > 0.5:
                continue
            if c.restarts != n:
                n, self.auto, self.set_to = c.restarts, None, None
            try:
                self.step(time.monotonic())
            except RuntimeError as e:
                print("d405 exposure: %s" % e, flush=True)
                time.sleep(1.0)


def exposure_mode():
    try:
        with open(os.path.expanduser(EXPO_FILE)) as f:
            w = f.read().split()
        ms = [float(x) for x in w[w[:1] == ["compare"]:]] if w and w[0] != "auto" else []
        if 1 <= len(ms) <= 2 and 0.2 <= ms[0] <= ms[-1] <= 33:
            return " ".join(w)
    except (OSError, ValueError):
        pass
    return "auto"


def _sum16(b):
    s = sum(struct.unpack("!%dH" % (len(b) // 2), b))
    s = (s >> 16) + (s & 0xFFFF)
    return ~(s + (s >> 16)) & 0xFFFF


def clock_probe(host):
    """Child process (root): one line per second 'mono wall offset_ms rtt_ms', best of 5 questions."""
    s = socket.socket(socket.AF_INET, socket.SOCK_RAW, 1)
    ident, seq = os.getpid() & 0xFFFF, 0
    while True:
        best = None
        for _ in range(5):
            seq = (seq + 1) & 0xFFFF
            b = struct.pack("!BBHHHIII", 13, 0, 0, ident, seq, 0, 0, 0)
            b = b[:2] + struct.pack("!H", _sum16(b)) + b[4:]
            m0, w0 = time.monotonic(), time.time()
            try:
                s.sendto(b, (host, 0))
            except OSError:
                break
            while time.monotonic() - m0 < 0.1:
                if not select.select([s], [], [], 0.1)[0]:
                    break
                d = s.recv(256)[20:]
                if len(d) >= 20 and d[0] == 14 and struct.unpack("!HH", d[4:8]) == (ident, seq):
                    rtt = time.monotonic() - m0
                    off = (struct.unpack("!I", d[12:16])[0] - (w0 + rtt / 2) * 1e3) % DAY
                    if best is None or rtt < best[3]:
                        best = (m0 + rtt / 2, w0 + rtt / 2, off, rtt)
                    break
        if best:
            try:
                os.write(1, ("%.6f %.6f %.3f %.3f\n" % (best[0], best[1], best[2], best[3] * 1e3)).encode())
            except OSError:                                  # the recorder closed the pipe
                return
        time.sleep(1.0)
        if os.getppid() == 1:                                # the recorder is gone
            return


class Cam:
    def __init__(self, rs, ctx, dev, pre, color):
        self.name = dev.get_info(rs.camera_info.name).split()[-1].lower()
        cfg = rs.config()
        cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
        cfg.enable_stream(rs.stream.depth, pre.W, pre.H, rs.format.z16, pre.FPS)
        self.color, self.pics, self.t_pic = color, [], 0.0
        if color:
            cfg.enable_stream(rs.stream.color, pre.W, pre.H, rs.format.bgr8, pre.FPS)
        self.rs, self.ctx, self.cfg = rs, ctx, cfg
        self.exp, self.gain, self.bright = -1, -1, None      # newest frame: exposure [us], gain, mean brightness of the picture
        self.pipe = rs.pipeline(ctx)
        prof = self.pipe.start(cfg)
        self.restarts, self.busy, self.off, self.open = 0, False, False, True
        self.short, self.since = 0, 0                        # reopenings in a row that brought < 5 s of frames
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.info = dict(scale=self.scale, width=i.width, height=i.height, fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy,
                         firmware=dev.get_info(rs.camera_info.firmware_version))
        self.dec = rs.decimation_filter()
        self.dec.set_option(rs.option.filter_magnitude, pre.DECIMATE)
        self.near, self.far = pre.RANGE[self.name]
        self.t_full, self.last, self.domain = 0.0, None, ""
        self.total = self.lost = 0
        self.t_last = time.monotonic() + 3.0                 # the first frame may take longer
        self.clear()

    def clear(self):
        self.rows = {k: [] for k in ("raw", "num", "t_sensor", "t_wall", "t_mono", "exp", "gain", "full", "full_num")}

    def reopen(self):
        """Own thread: the other camera keeps recording."""
        self.open = False
        try:
            try:
                self.pipe.stop()
            except RuntimeError:
                pass
            self.pipe = self.rs.pipeline(self.ctx)
            self.pipe.start(self.cfg)
            self.open = True
        except RuntimeError as e:
            print("%s: %s" % (self.name, e), flush=True)
        self.last, self.t_last = None, time.monotonic() + 1.5
        self.busy = False

    def meta(self, f, name):
        k = getattr(getattr(self.rs, "frame_metadata_value", None), name, None)
        try:
            return int(f.get_frame_metadata(k)) if k is not None and f.supports_frame_metadata(k) else -1
        except RuntimeError:
            return -1

    def poll(self, full_s, may_reopen=True):
        if self.busy or self.off:
            return False
        if time.monotonic() - self.t_last > SILENT_S:
            if not may_reopen:
                return False
            self.restarts += 1
            self.short = self.short + 1 if self.since < 150 else 1
            self.since = 0
            self.busy = True
            print("%s silent for %.1f s: opening it again" % (self.name, SILENT_S), flush=True)
            threading.Thread(target=self.reopen, daemon=True).start()
            return False
        if not self.open:                                    # the last opening failed: the next try comes after SILENT_S
            return False
        try:
            fs = self.pipe.poll_for_frames()
        except RuntimeError:                                 # device gone: counts as silence
            return False
        f = fs.get_depth_frame() if fs else None
        if not f:
            return False
        m, w, n, r = time.monotonic(), time.time(), f.get_frame_number(), self.rows
        if self.last is not None:
            if n == self.last:
                return False
            self.lost += max(n - self.last - 1, 0)
        self.last, self.t_last = n, m
        self.total += 1
        self.since += 1
        self.domain = str(f.get_frame_timestamp_domain()).split(".")[-1]
        r["raw"].append(np.array(self.dec.process(f).get_data(), dtype=np.uint16))
        r["num"].append(n)
        r["t_sensor"].append(f.get_timestamp() / 1e3)
        r["t_wall"].append(w)
        r["t_mono"].append(m)
        self.exp, self.gain = self.meta(f, "actual_exposure"), self.meta(f, "gain_level")
        r["exp"].append(self.exp)
        r["gain"].append(self.gain)
        if self.color is not None and m - self.t_pic > 0.05 and self.color.qsize() < 8:       # every second frame
            c = fs.get_color_frame()
            if c:
                self.t_pic = m
                pic = np.array(c.get_data())
                self.bright = float(pic[::16, ::16].mean())
                self.color.put((self, m, pic, np.array(f.get_data())[::2, ::2]))
        if m - self.t_full >= full_s:
            self.t_full = m
            r["full"].append(np.array(f.get_data(), dtype=np.uint16))
            r["full_num"].append(n)
        return True


class Live:
    """Newest pictures of each camera for people who watch: 'name t_mono rgb_bytes view_bytes near far' line + both JPEGs."""
    def __init__(self):
        self.cond, self.new, self.n, self.viewers = threading.Condition(), {}, 0, 0

    def push(self, name, m, rgb, view, near, far):
        with self.cond:
            self.n += 1
            self.new[name] = (self.n, m, rgb, view, near, far)
            self.cond.notify_all()

    def client(self, s):
        seen = 0
        try:
            s.settimeout(3.0)
            while True:
                with self.cond:
                    self.cond.wait_for(lambda: self.n > seen, 1.0)
                    todo = [(k,) + v for k, v in self.new.items() if v[0] > seen]
                    seen = self.n
                if not todo:
                    s.sendall(b"idle\n")                     # notices a viewer that went away
                for k, _, m, rgb, view, near, far in todo:
                    s.sendall(("%s %.3f %d %d %.2f %.2f\n" % (k, m, len(rgb), len(view), near, far)).encode()
                              + rgb.tobytes() + view.tobytes())
        except OSError:
            pass
        finally:
            s.close()
            with self.cond:
                self.viewers -= 1

    def serve(self, port):
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", port))
            srv.listen(2)
            while True:
                s = srv.accept()[0]
                with self.cond:
                    ok = self.viewers < 2
                    self.viewers += ok
                if ok:
                    threading.Thread(target=self.client, args=(s,), daemon=True).start()
                else:
                    s.close()
        except OSError as e:
            print("no live pictures: %s" % e, flush=True)


def encode_pictures(q, live=None):
    """Own thread (OpenCV works outside the Python lock): colour and depth pictures -> JPEG."""
    import cv2
    cv2.setNumThreads(1)
    while True:
        j = q.get()
        if j is None:
            return
        c, m, rgb, z = j
        d = z.astype(np.float32) * c.scale
        v = np.where((d < c.near) | (d > c.far), 0, 55 + 200 * (d - c.near) / (c.far - c.near)).astype(np.uint8)
        jr = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].reshape(-1)
        jv = cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].reshape(-1)
        c.pics.append((m, jr, jv))
        if live:
            live.push(c.name, m, jr, jv, c.near, c.far)


def sync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def write_part(folder, k, data):
    p = os.path.join(folder, "part_%04d.npz" % k)
    with open(p + ".tmp", "wb") as f:
        np.savez(f, **data)
        f.flush()
        os.fsync(f.fileno())
    os.rename(p + ".tmp", p)
    if os.name == "posix":
        sync_dir(folder)


def new_folder(out):
    base = folder = os.path.join(out, time.strftime("rec_%Y%m%d_%H%M%S"))     # the Jetson's clock may repeat after a boot
    r = 1
    while os.path.exists(folder):
        r += 1
        folder = "%s_r%d" % (base, r)
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="~/depth/rec")
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--part", type=float, default=5.0, help="seconds per part file")
    ap.add_argument("--full", type=float, default=1.0, help="seconds between full-size frames")
    ap.add_argument("--name", default="", help="folder name inside <out> (depth_auto.py)")
    ap.add_argument("--give-up", action="store_true", help="go on without a camera that keeps failing (default: exit, code 3)")
    ap.add_argument("--no-color", action="store_true", help="depth only")
    ap.add_argument("--clock-probe", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.clock_probe:
        return clock_probe(a.clock_probe)
    import pyrealsense2 as rs

    import depth_pre as pre
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    stopfile = os.path.join(out, "STOP")
    if os.path.exists(stopfile):
        os.remove(stopfile)
    folder = os.path.join(out, a.name) if a.name else new_folder(out)
    ctx, cams = rs.context(), []
    color = None if a.no_color else queue.Queue()
    for attempt in range(4):                                 # a camera may need a second try right after another program
        try:
            found = list(ctx.query_devices())
        except RuntimeError as e:                            # seen while a camera drops off the USB bus
            print("camera search failed: %s" % e, flush=True)
            found = []
        for d in found:
            try:
                if d.get_info(rs.camera_info.name).split()[-1].lower() not in [c.name for c in cams]:
                    cams.append(Cam(rs, ctx, d, pre, color))
            except RuntimeError as e:
                print("camera did not open: %s" % e, flush=True)
        if len(cams) == 2:
            break
        time.sleep(1.5)
    if not cams:
        raise SystemExit("no camera found")
    for n in pre.RANGE:
        if n not in [c.name for c in cams]:
            print("WARNING: %s MISSING, recording without it" % n.upper(), flush=True)
    os.makedirs(folder, exist_ok=True)
    for c in cams:                                           # opening the second camera took a while
        c.t_last = max(c.t_last, time.monotonic() + 2.0)
    with open(os.path.join(folder, "info.json"), "w") as f:
        json.dump(dict(cams={c.name: c.info for c in cams}, decimate=pre.DECIMATE, fps=pre.FPS, range=pre.RANGE), f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    print("recording %s -> %s" % (" + ".join(c.name for c in cams), folder), flush=True)

    mode = exposure_mode()
    print("d405 exposure: %s" % mode, flush=True)
    for c in cams:
        if c.name == "d405" and mode != "auto" and color is not None:
            Exposure(rs, c, mode).start()
    clock, stop = [], [""]
    probe = None
    if os.name == "posix":
        probe = subprocess.Popen(["sudo", "-n", sys.executable, os.path.abspath(__file__), "--clock-probe", PI],
                                 stdout=subprocess.PIPE, universal_newlines=True)

        def read_clock():
            try:
                for ln in probe.stdout:
                    v = ln.split()
                    if len(v) == 4:
                        clock.append([float(x) for x in v])
            except ValueError:                               # pipe closed at the end of the recording
                pass
        threading.Thread(target=read_clock, daemon=True).start()

    def on_signal(*_):
        stop[0] = "signal"
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    live = Live()
    et = threading.Thread(target=encode_pictures, args=(color, live), daemon=True)
    if color is not None:
        et.start()
        threading.Thread(target=live.serve, args=(LIVE_PORT,), daemon=True).start()
    jobs, failed = queue.Queue(), []

    def writer():
        while True:
            j = jobs.get()
            if j is None:
                return
            t = time.monotonic()
            try:
                write_part(folder, *j)
            except OSError as e:
                failed.append(str(e))
                print("write failed", e, flush=True)
            if time.monotonic() - t > a.part:
                print("slow card: part took %.1f s" % (time.monotonic() - t), flush=True)
    wt = threading.Thread(target=writer)
    wt.start()

    def flush_part(k):
        data = {}
        line = []
        for c in cams:
            for key, v in c.rows.items():
                data["%s_%s" % (c.name, key)] = np.array(v)
            data[c.name + "_scale"] = np.float64(c.scale)
            n = len(c.pics)
            for key, x in (("rgb", 1), ("view", 2)):
                data["%s_%s" % (c.name, key)] = np.concatenate([q[x] for q in c.pics[:n]] or [np.zeros(0, np.uint8)])
                data["%s_%s_len" % (c.name, key)] = np.array([len(q[x]) for q in c.pics[:n]], dtype=np.int64)
            data[c.name + "_rgb_t"] = np.array([q[0] for q in c.pics[:n]])
            del c.pics[:n]
            if c.rows["raw"]:
                img, ok = pre.preprocess(np.array(c.rows["raw"][::10]), c.scale, c.name)
                age = 1e3 * (np.array(c.rows["t_wall"]) - np.array(c.rows["t_sensor"]))
                line.append("%s %d frames pictures %d lost %d reopened %d usable %.0f %% age %.0f ms (%s) exposure %.1f ms gain %d" % (
                    c.name, c.total, n, c.lost, c.restarts, 100 * ok.mean(), np.median(age), c.domain,
                    np.median(c.rows["exp"]) / 1e3, np.median(c.rows["gain"])))
            else:
                line.append("%s NO FRAMES" % c.name)
            c.clear()
        n = len(clock)
        data["clock"] = np.array(clock[:n]).reshape(-1, 4)
        del clock[:n]
        jobs.put((k, data))
        print("part %d | %s | clock points %d | waiting to write %d" % (k, " | ".join(line), n, jobs.qsize()), flush=True)

    t0 = time.monotonic()
    t_part, k, t_loop, code = t0, 0, t0, 0
    try:
        while not stop[0]:
            got = False
            now = time.monotonic()
            if now - t_loop > 0.3:                           # opening a camera stops this loop for seconds: that is not
                for c in cams:                               # silence of the other camera (2026-12-22, first walk)
                    c.t_last += now - t_loop
            t_loop = now
            for c in cams:
                got = c.poll(a.full, not any(x.busy for x in cams)) or got
                if c.short >= 4 and not c.off:
                    print("%s keeps failing" % c.name, flush=True)
                    if a.give_up and sum(not x.off for x in cams) > 1:
                        c.off = True
                    else:
                        stop[0], code = "a camera keeps failing", 3
            now = time.monotonic()
            if now - t_part >= a.part:
                flush_part(k)
                k, t_part = k + 1, now
                if now - t0 > a.minutes * 60:
                    stop[0] = "time limit"
                elif os.path.exists(stopfile):
                    stop[0] = "STOP file"
                elif os.name == "posix" and os.statvfs(out).f_bavail * os.statvfs(out).f_frsize < MIN_FREE:
                    stop[0] = "card nearly full"
                elif failed or jobs.qsize() > 10:
                    stop[0] = "writing does not keep up"
            if not got:
                time.sleep(0.002)
    finally:
        if color is not None:
            color.put(None)
            et.join(3.0)
        flush_part(k)
        jobs.put(None)
        wt.join()
        for c in cams:
            try:
                c.pipe.stop()
            except RuntimeError:
                pass
        if probe:
            probe.stdout.close()
        print("stopped: %s, %.0f s, %s" % (stop[0] or "error", time.monotonic() - t0, folder), flush=True)
    if code:
        os._exit(code)                                       # a fresh process is the surest way to get the USB side clean


if __name__ == "__main__":
    main()
