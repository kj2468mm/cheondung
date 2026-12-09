"""Show the progress of the librealsense build on the Jetson (~/rs_build) in the terminal. Read-only.

Run: python robot/jetson/build_watch.py [poll seconds, default 10]
Redraws every second; asks the Jetson over ssh every poll period (step from ~/rs_build/STATE, make percentage and
last line from ~/rs_build/build.log). The percentage counts compiled files, not time, so the ETA is rough.
"""
import datetime as dt
import os
import re
import subprocess
import sys
import time

HOST = "user@192.168.1.20"  # example: account and address of your Jetson
REMOTE = ("tail -1 ~/rs_build/STATE; grep -a -o '^\\[ *[0-9]*%\\]' ~/rs_build/build.log | tail -1; "
          "tail -1 ~/rs_build/build.log | cut -c1-110; pgrep -x make | wc -l; "
          "cat /sys/devices/virtual/thermal/thermal_zone1/temp; date +%s")


def poll():
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "LogLevel=ERROR", HOST, REMOTE],
                           capture_output=True, text=True, timeout=15)
    except Exception as e:
        return dict(err=f"{type(e).__name__}")
    lines = [x for x in r.stdout.splitlines() if not x.startswith("**")]
    if r.returncode != 0 or len(lines) < 6:
        return dict(err=(r.stderr.strip().splitlines() or ["no answer"])[-1][:80])
    m = re.search(r"(\d+)%", lines[1])
    return dict(err="", state=lines[0], pct=int(m.group(1)) if m else None, last=lines[2], makes=int(lines[3] or 0),
                temp=int(lines[4]) / 1000.0, t=time.monotonic())


def main():
    period = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    os.system("")
    sys.stdout.write("\x1b[2J")
    cur, hist, t_poll = None, [], -1e9
    while True:
        if time.monotonic() - t_poll >= period:
            t_poll = time.monotonic()
            p = poll()
            if not p["err"]:
                cur = p
                if p["pct"] is not None and (not hist or hist[-1][1] != p["pct"]):
                    hist.append((p["t"], p["pct"]))
            err = p["err"]
        now = dt.datetime.now()
        lines = [f"jetson librealsense build   {now:%m-%d %H:%M:%S}   {HOST}", ""]
        if cur is None:
            lines.append(f"no answer yet ({err})")
        else:
            step = cur["state"].split()[0]
            lines.append(f"STEP     {cur['state']}   ({'running' if cur['makes'] else 'no make process'})")
            if cur["pct"] is not None:
                bar = "#" * (cur["pct"] * 40 // 100)
                eta = ""
                if step == "MAKE" and len(hist) >= 2 and hist[-1][1] > hist[0][1]:
                    rate = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0])      # percent per second
                    left = (100 - cur["pct"]) / rate - (time.monotonic() - hist[-1][0])
                    left = max(0, left)
                    eta = f"   rough ETA {int(left) // 60} min (ends ~{now + dt.timedelta(seconds=left):%H:%M})"
                lines.append(f"MAKE     [{bar:<40}] {cur['pct']:3d}%{eta}")
            lines.append(f"LAST     {cur['last']}")
            lines.append(f"TEMP     {cur['temp']:.1f} C   data age {int(time.monotonic() - cur['t'])} s")
            if err:
                lines.append(f"LINK     last poll failed: {err}")
            if step in ("DONE", "FAILED"):
                lines.append("")
                lines.append("BUILD FINISHED" if step == "DONE" else "BUILD FAILED - see ~/rs_build/build.log")
        sys.stdout.write("\x1b[H" + "".join(line + "\x1b[K\n" for line in lines) + "\x1b[J")
        sys.stdout.flush()
        if "--once" in sys.argv:
            return
        time.sleep(1.0)


if __name__ == "__main__":
    main()
