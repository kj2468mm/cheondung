#!/usr/bin/env python3
"""USB black box for the Jetson: what happened in the seconds before the USB controller stopped (2026-12-22).

Run as root:  sudo systemd-run --unit usb-blackbox python3 -u /home/user/depth/usb_blackbox.py      (gone after a reboot)
Stop:         sudo systemctl stop usb-blackbox

Keeps the last KEEP_S seconds of
  U  every USB transfer of all buses (usbmon text lines: submission S, completion C, error E, with the first data bytes),
  K  kernel messages (with the xHCI debug lines for cancelled / reset endpoints switched on while this runs),
  S  10 x per second: memory clock, CPU clock, temperatures, memory, CPU time by kind, USB / SD card interrupts,
  T  10 x per second: every thread of the recorder (state, CPU time used, time it waited for a CPU),
in memory and writes them to OUT/dump_<uptime>.txt when the kernel reports a USB problem (TRIG), AFTER_S later.
All times are seconds since boot (the clock of the kernel messages).
"""
import collections
import glob
import os
import re
import subprocess
import threading
import time

KEEP_S, AFTER_S, MAX_DUMPS = 45.0, 6.0, 80
OUT = "/home/user/depth/usbwatch"
TRIG = re.compile(r"smmu_dump|firmware hang|no TDs queued|CLEAR_HALT|HC died|error -71|not accepting address|reset SuperSpeed")
DEBUG_FUNCS = ("xhci_urb_dequeue", "xhci_handle_cmd_stop_ep", "xhci_find_new_dequeue_state", "xhci_queue_new_dequeue_state",
               "xhci_handle_cmd_set_deq", "xhci_cleanup_stalled_ring", "xhci_endpoint_reset", "xhci_handle_cmd_reset_ep",
               "handle_tx_event", "xhci_cleanup_halted_endpoint", "finish_td", "xhci_stop_endpoint_command_watchdog")
DYN = "/sys/kernel/debug/dynamic_debug/control"

ring, lock, due = collections.deque(), threading.Lock(), [0.0, ""]


def put(kind, text, t=None):
    t = time.monotonic() if t is None else t
    with lock:
        ring.append((t, kind, text))
        while ring and ring[0][0] < t - KEEP_S - AFTER_S - 2:
            ring.popleft()


def read(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return ""


def usbmon():
    subprocess.call(["modprobe", "usbmon"])
    with open("/sys/kernel/debug/usb/usbmon/0u", "rb", buffering=0) as f:
        buf = b""
        while True:
            buf += f.read(65536)
            *lines, buf = buf.split(b"\n")
            t = time.monotonic()
            for x in lines:
                put("U", x.decode("ascii", "replace"), t)


def kmsg():
    fd = os.open("/dev/kmsg", os.O_RDONLY)
    os.lseek(fd, 0, os.SEEK_END)
    while True:
        try:
            rec = os.read(fd, 8192).decode("utf-8", "replace")
        except OSError:
            continue                                         # EPIPE: records were overwritten before we read them
        head, _, msg = rec.partition(";")
        msg = msg.split("\n")[0]
        try:
            t = int(head.split(",")[2]) / 1e6
        except (IndexError, ValueError):
            t = time.monotonic()
        if "soctherm" in msg:
            continue
        put("K", msg, t)
        if TRIG.search(msg) and not due[0]:
            due[0], due[1] = time.monotonic() + AFTER_S, msg[:60]


def irq(name):
    for x in read("/proc/interrupts").split("\n"):
        if name in x:
            return sum(int(v) for v in x.split()[1:5] if v.isdigit())
    return 0


def sampler():
    pid, t_pid = None, 0.0
    while True:
        t = time.monotonic()
        m = dict(x.split(":") for x in read("/proc/meminfo").strip().split("\n"))
        cpu = read("/proc/stat").split("\n")[0].split()[1:8]
        sd = [x.split() for x in read("/proc/diskstats").split("\n") if " mmcblk0 " in x]
        put("S", "emc %s cpu %s ao %s cput %s free %s cma %s dirty %s wb %s load %s stat %s irq_usb %d irq_mmc %d sd_w %s" % (
            read("/sys/kernel/debug/clk/emc/clk_rate").strip()[:-6], read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").strip()[:-3],
            read("/sys/class/thermal/thermal_zone0/temp").strip()[:-2], read("/sys/class/thermal/thermal_zone1/temp").strip()[:-2],
            m.get("MemFree", "").split()[0][:-3], m.get("CmaFree", "0 ").split()[0][:-3], m.get("Dirty", "").split()[0],
            m.get("Writeback", "").split()[0], read("/proc/loadavg").split()[0], ",".join(cpu), irq("xusb"), irq("mmc0"),
            sd[0][9] if sd else ""), t)
        if t - t_pid > 2:
            t_pid, pid = t, None
            for p in glob.glob("/proc/[0-9]*/cmdline"):
                c = read(p)
                if "depth_record.py" in c and "sudo" not in c and "clock-probe" not in c:
                    pid = p.split("/")[2]
                    break
        if pid:
            th = []
            for d in glob.glob("/proc/%s/task/*" % pid):
                s, w = read(d + "/stat").rsplit(")", 1)[-1].split(), read(d + "/schedstat").split()
                if len(s) > 13 and len(w) > 1:
                    th.append("%s:%s:%d:%d" % (d.rsplit("/", 1)[1], s[0], int(s[11]) + int(s[12]), int(w[1]) // 1000000))
            put("T", " ".join(sorted(th)), t)                # thread id : state : CPU time [10 ms] : waited for a CPU [ms]
        time.sleep(max(0.0, 0.1 - (time.monotonic() - t)))


def debug(on):
    for f in DEBUG_FUNCS:
        try:
            with open(DYN, "w") as c:
                c.write("func %s %sp" % (f, "+" if on else "-"))
        except OSError as e:
            print("dynamic debug %s: %s" % (f, e), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    debug(True)
    for f in (usbmon, kmsg, sampler):
        threading.Thread(target=f, daemon=True).start()
    print("black box running, dumps in", OUT, flush=True)
    n = 0
    try:
        while True:
            time.sleep(0.2)
            if due[0] and time.monotonic() >= due[0]:
                with lock:
                    rows = sorted(ring)
                name = os.path.join(OUT, "dump_%09.2f.txt" % (due[0] - AFTER_S))
                with open(name, "w") as f:
                    f.write("# trigger: %s\n" % due[1])
                    f.writelines("%.4f %s %s\n" % r for r in rows)
                os.chown(name, 1000, 1000)
                n += 1
                print("dump %d: %s (%d lines) %s" % (n, name, len(rows), due[1]), flush=True)
                if n >= MAX_DUMPS:
                    break
                time.sleep(4)                                # the lines of the next seconds belong to this event
                due[0] = 0.0
    finally:
        debug(False)


if __name__ == "__main__":
    main()
