"""Bring the USB cameras of the Jetson back without a reboot (root: sudo python3 usb_restart.py [--ports]).

2026-12-22: after a crash of the USB controller ("HC died") a driver restart alone shows the cameras again, but they stop
answering (error -71) as soon as a stream starts: they keep their power and stay in a bad state. Switching the ports of the
hub on the board off for a few seconds clears that. A Jetson reboot does not switch them off either.
Default: driver off / on, then the port power. --ports: port power only (the controller is alive). All four USB ports of
the board lose their power for OFF_S. Exit code 0 = at least one camera is there again.
"""
import glob
import os
import struct
import sys
import time

DEV, DRV = "70090000.xusb", "/sys/bus/platform/drivers/tegra-xusb"
SYS = "/sys/bus/usb/devices"
HUBS = ("2-1", "1-2")                                        # USB 3 and USB 2 side of the one hub: both must be switched
OFF_S = 4.0
CTRL = 0xC0185500                                            # USBDEVFS_CONTROL, 64 bit
SET, CLEAR, PORT_POWER = 3, 1, 8


def read(*p):
    try:
        with open(os.path.join(*p)) as f:
            return f.read().strip()
    except OSError:
        return ""


def cameras():
    return sum(read(p) == "8086" for p in glob.glob(SYS + "/*/idVendor"))


def hub_there():
    return any(os.path.exists(os.path.join(SYS, h)) for h in HUBS)


def wait(what, s):
    t = time.monotonic()
    while time.monotonic() - t < s:
        if what():
            return True
        time.sleep(0.2)
    return bool(what())


def write(path, text):
    try:
        with open(path, "w") as f:
            f.write(text)
    except OSError as e:
        print("%s: %s" % (path, e), flush=True)              # unbind fails when the driver is off already: fine


def port_power(on):
    import fcntl                                             # Linux only; the PC tests import this file
    for h in HUBS:
        p = os.path.join(SYS, h)
        if not os.path.exists(p):
            continue
        fd = os.open("/dev/bus/usb/%03d/%03d" % (int(read(p, "busnum")), int(read(p, "devnum"))), os.O_RDWR)
        try:
            for k in range(1, int(read(p, "maxchild")) + 1):
                fcntl.ioctl(fd, CTRL, struct.pack("=BBHHHIIQ", 0x23, SET if on else CLEAR, PORT_POWER, k, 0, 1000, 0, 0))
        finally:
            os.close(fd)


def main():
    if "--ports" not in sys.argv:
        write(DRV + "/unbind", DEV)
        time.sleep(1.0)
        write(DRV + "/bind", DEV)
        if not wait(lambda: all(os.path.exists(os.path.join(SYS, h)) for h in HUBS), 8.0) and not hub_there():
            print("no hub after the driver restart", flush=True)
            return 1
        time.sleep(1.0)
    try:
        port_power(False)
        time.sleep(OFF_S)
    finally:
        port_power(True)
    wait(lambda: cameras() >= 2, 6.0)
    time.sleep(1.0)
    print("cameras: %d" % cameras(), flush=True)
    return 0 if cameras() else 1


if __name__ == "__main__":
    sys.exit(main())
