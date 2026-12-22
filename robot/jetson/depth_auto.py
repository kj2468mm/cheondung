"""Record the depth cameras by itself while the robot runs its policy (Jetson, service depth-auto).

The Pi (RL61 and newer) reports its phase twice a second by UDP to port 5611: 0 start-up, 1 policy running, 2 stopped,
3 ready. Phase 1 starts depth_record.py, any other phase or 5 s without a message ends it. The cameras are off otherwise.
Every message is kept in <recording>/pi.jsonl with the Jetson's monotonic time 'j'; 't0' (Pi monotonic at t = 0 of the
walking log) and 'log' tie the pictures to rl_log_*.npz.
The Jetson's USB controller can crash (kernel: "controller firmware hang", "HC died"; 2026-12-22 twice): then even the
hub on the board is gone. UsbWatch sees that (or, while the policy runs, that no camera is left), ends the recording,
runs usb_restart.py and a new recording begins.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import usb_restart
from depth_record import MIN_FREE, new_folder

PORT = 5611
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rec")
LOST_S = 5.0                                                 # no message for this long: the Pi's program is gone
RETRY_S = 5.0
USB_GONE_S = {"dead": 2.0, "none": 6.0}                      # hub gone / hub there but no camera, for this long: act
USB_WAIT_S = (10.0, 30.0, 60.0, 300.0)                       # pause after the 1st, 2nd, ... restart without 60 s of peace


def free_bytes(path):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize


def drop_empty(folder):
    """A start without a camera leaves only the phase messages: remove that folder (2026-12-22: 30 of them in 4 min)."""
    try:
        if folder and set(os.listdir(folder)) <= {"pi.jsonl"}:
            for n in os.listdir(folder):
                os.remove(os.path.join(folder, n))
            os.rmdir(folder)
            return True
    except OSError as e:
        print("empty folder kept:", folder, e, flush=True)
    return False


def usb_state():
    """'dead' controller, 'none' = no camera on the living bus, 'ok' = at least one camera."""
    return "dead" if not usb_restart.hub_there() else "ok" if usb_restart.cameras() else "none"


def run_restart(state):
    c = ["sudo", "-n", sys.executable, os.path.join(HERE, "usb_restart.py")] + (["--ports"] if state == "none" else [])
    try:
        return subprocess.run(c, timeout=60).returncode == 0
    except subprocess.TimeoutExpired:
        return False


class UsbWatch:
    """check() every round; True while USB is dead or being restarted (no recording possible)."""
    def __init__(self, look=usb_state, restart=run_restart):
        self.look, self.restart = look, restart
        self.state, self.since, self.tries, self.t_next, self.t_end = "ok", 0.0, 0, 0.0, 0.0
        self.job, self.ok = None, False

    def _run(self, child, state):
        try:
            if child and child.poll() is None:               # let it write its last part, then make sure it is gone
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            self.ok = self.restart(state)
        except OSError as e:
            print("USB restart:", e, flush=True)

    def check(self, now, child, want):
        if self.job:
            if self.job.is_alive():
                return True
            self.job, self.t_end = None, now
            self.t_next = now + USB_WAIT_S[min(self.tries, len(USB_WAIT_S)) - 1]
            print("USB is back" if self.ok else "USB still without a camera, next try in %.0f s" % (self.t_next - now), flush=True)
            self.state = "ok"
        s = self.look()
        if s == "none" and not want:                         # nobody needs the cameras now
            s = "ok"
        if s != self.state:
            self.state, self.since = s, now
        if s == "ok":
            if self.tries and now - self.t_end > 60.0:
                self.tries, self.t_next = 0, 0.0
            return False
        if now - self.since >= USB_GONE_S[s] and now >= self.t_next:
            self.tries += 1
            print("%s: restarting USB, try %d" % ("USB controller dead" if s == "dead" else "no camera on USB", self.tries), flush=True)
            self.ok = False
            self.job = threading.Thread(target=self._run, args=(child, s), daemon=True)
            self.job.start()
            return True
        return s == "dead"


def step(st, phase, now, alive, rc):
    """Decision of one round: 'start', 'stop' or None. st keeps 'phase', 't_msg', 'done', 't_try'."""
    if phase is not None:
        st["phase"], st["t_msg"] = phase, now
    running = st["phase"] == 1 and now - st["t_msg"] < LOST_S
    if not running:
        st["done"], st["t_try"] = False, 0.0
        return "stop" if alive else None
    if alive or st["done"]:
        return None
    if rc == 0 and st["t_try"] > 0:                          # ended by itself (time limit, card full): not again in this walk
        st["done"] = True
        return None
    if now - st["t_try"] < RETRY_S and st["t_try"] > 0:
        return None
    st["t_try"] = now
    return "start"


def main():
    os.makedirs(OUT, exist_ok=True)
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sk.bind(("0.0.0.0", PORT))
    sk.settimeout(0.5)
    st = {"phase": 0, "t_msg": 0.0, "done": False, "t_try": 0.0}
    child, notes, early, starts, folder = None, None, [], 0, None          # starts: recordings begun in this walk
    usb, down = UsbWatch(), False
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("waiting for the policy (UDP %d)" % PORT, flush=True)
    try:
        while True:
            msg, now = None, time.monotonic()
            try:
                msg = json.loads(sk.recv(1024).decode("ascii"))
                now = time.monotonic()
                msg["j"] = now
                phase = int(msg["phase"])
            except socket.timeout:
                phase = None
            except (ValueError, KeyError, TypeError):
                continue
            if msg:
                early = (early + [msg])[-4:]
            rc = child.poll() if child else None
            alive = child is not None and rc is None
            if phase is not None:
                st["phase"], st["t_msg"] = phase, now
            if usb.check(now, child, st["phase"] == 1 and now - st["t_msg"] < LOST_S):
                down, do = True, None
            else:
                if down:                                         # USB restarted: begin anew, whatever the old recording returned
                    down, starts, st["done"], st["t_try"] = False, 0, False, 0.0
                    child, rc, alive = (child, rc, True) if alive else (None, None, False)
                do = step(st, phase, now, alive, rc)
            if do == "start":
                if free_bytes(OUT) < MIN_FREE + 1e9:
                    print("card nearly full: not recording", flush=True)
                    st["done"] = True
                    continue
                if notes:                                        # the start before this one failed
                    notes.close()
                    drop_empty(folder)
                folder = new_folder(OUT)
                os.makedirs(folder)
                notes = open(os.path.join(folder, "pi.jsonl"), "w")
                child = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "depth_record.py"), "--out", OUT,
                                          "--name", os.path.basename(folder)] + (["--give-up"] if starts >= 2 else []))
                starts += 1
                print("policy runs: recording", folder, flush=True)
                for e in early[:-1]:
                    notes.write(json.dumps(e) + "\n")
            if msg and notes:
                notes.write(json.dumps(msg) + "\n")
                notes.flush()
                os.fsync(notes.fileno())
            if do == "stop":
                print("policy stopped: ending the recording", flush=True)
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                child, st["t_try"], starts = None, 0.0, 0
                notes.close()
                drop_empty(folder)
                notes = None
    finally:
        if child and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            child.wait(20)


if __name__ == "__main__":
    main()
