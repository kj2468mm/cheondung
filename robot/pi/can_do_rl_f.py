CTRL_VER = 'RL64'          # RL-only controller: homing + stand-up, then RUN_MODE
RUN_MODE = 'rl'         # 'check': passive sensor / mapping check (nothing is sent after stand-up)
                          # 'rl'   : policy walking (rl_ctrl.py), stop with the button -> damping mode
                          # 'hold' : static test, hold the default pose and log angles + all drive currents
                          #          (robot lifted, feet free; rl_ctrl.run_hold), stop with the button
                          # 'chirp': actuator identification sweep on all joints, ends by itself
                          #          (robot lifted, feet free; rl_ctrl.run_chirp), button = stop
POLICY_FILE = 'policy_flat1_32199.npz'   # in the same folder as this file (Flat1 32199). RL59 (2026-12-22, KJ): flat-ground policy, first robot test; back = policy_s2r9b_29600.npz (RL58)
TILT_POLICY_FILE = 'policy_tilt_ty1_7300.npz'   # tilt mode (controller m = 1); missing file -> tilt mode stands still
# emote policies (RL23, controller a = 2 wave / 3 bow / 4 sit held); a missing file -> that emote does nothing
EMOTE_FILES = {'bow': 'policy_emote_bow_e2_5000.npz',    # E2 multi-emote policy, used for the bow only (4.4 deg RMS)
               'sit': 'policy_emote_sit_e3_5625.npz',    # E3 in-place half sit (6.5 deg RMS)
               'wave': 'policy_emote_wave_e6_11324.npz'}  # E6, action clip 9 (4.9 deg RMS, stand after 2.6 deg; was E5 10125)

import sys
#sys.exit(0)

import os
import math as m
rate1 = 250000
rate0 = 500000

print("a")
os.system('sudo ip link set can0 down')
os.system('sudo ip link set can1 down')
# listen-only off: a flag left on by a test (candump scan) is kept by 'ip link' and stops all ACKs (RL23)
os.system(f'sudo ip link set can0 up type can bitrate {rate0} listen-only off restart-ms 100')
os.system(f'sudo ip link set can1 up type can bitrate {rate1} listen-only off restart-ms 100')
os.system('sudo ifconfig can0 txqueuelen 65536')
os.system('sudo ifconfig can1 txqueuelen 65536')
print("b")
fuc_in = 23
fuc_out = 24
buz_pin = 12


import json
import queue
import signal
import threading
import RPi.GPIO as GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setup(fuc_in, GPIO.IN, pull_up_down=GPIO.PUD_UP)   # RL62: pressed = low; a loose wire must not float
GPIO.setup(fuc_out, GPIO.OUT) #can crash with 19

import can
import time as t
import struct

from fuc_io import (fuc_LED_init, fuc_LED_on, fuc_LED_off, fuc_LED_wait,
                    fuc_BUZ_init, fuc_BUZ_on, fuc_BUZ_off, fuc_BUZ_wait,
                    fuc_BUZ_tone, fuc_IO_close)

fuc_LED_init(fuc_out)
fuc_BUZ_init(12)
# RL47: silence the buzzer whenever the program ends (a stop during the endless warning beep left the
# hardware PWM output on: the buzzer kept sounding with the program gone, 2026-12-13)
import atexit
atexit.register(fuc_BUZ_off)

import serial
ser = serial.Serial('/dev/ttyAMA3', 115200,timeout=0.005)    
ser.close()    
ser.open()    

can1 = can.interface.Bus(channel = 'can1', interface = 'socketcan')# socketcan_native


can1.set_filters(None)

_raw_send = can1.send
# RL56 (2026-12-22): a full send queue no longer ends the program. 12-21 the re-run homing died with
# "Transmit buffer full" (ENOBUFS: the MCP2515 on can1 sends one frame at a time and was behind; the roll homing
# loop sends a remote request and a position frame per pass without a pause). The send is tried again for up to
# SEND_RETRY_S; only a queue that stays full that long (bus really stuck) still raises as before.
SEND_RETRY_S = 0.1
SEND_RETRY_DT = 0.002
_send_full = {'n': 0, 'frames': 0, 'last_print': 0.0}


def _send8(msg, timeout=None):
    # 0x00C Set_Input_Pos and 0x00D Set_Input_Vel have no DLC check in this firmware:
    # a 4-byte frame leaves the feed-forward fields full of stale bytes (with the
    # auto-sent encoder traffic those are other nodes' data). pad them to 8 with zeros.
    if (not msg.is_remote_frame and (msg.arbitration_id & 0x1F) in (0x00C, 0x00D)
            and len(msg.data) < 8):
        msg.data = bytearray(msg.data) + bytearray(8 - len(msg.data))
        msg.dlc = 8
    dl = None
    while True:
        try:
            return _raw_send(msg, timeout)
        except can.CanOperationError:
            now = t.monotonic()
            if dl is None:
                dl = now + SEND_RETRY_S
                _send_full['frames'] += 1
            elif now >= dl:
                raise
            _send_full['n'] += 1
            if now - _send_full['last_print'] > 1.0:
                _send_full['last_print'] = now
                print(f"can1 send queue full: frame 0x{msg.arbitration_id:03X} waits "
                      f"({_send_full['frames']} frames delayed, {_send_full['n']} retries so far)")
            t.sleep(SEND_RETRY_DT)


can1.send = _send8

import rl_io
print('version', CTRL_VER, rl_io.CTRL_VER_IO, 'mode', RUN_MODE)
if RUN_MODE in ('hold', 'chirp'):
    import rl_ctrl
if RUN_MODE == 'rl':
    # load (and self-test) the policy before anything moves
    import rl_ctrl
    import rl_policy
    policy = rl_policy.Policy(os.path.join(os.path.dirname(os.path.abspath(__file__)), POLICY_FILE))
    print('policy', POLICY_FILE, 'iter', policy.meta.get('iteration'), 'self-test err', f'{policy.selftest_err:.1e}')
    tilt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), TILT_POLICY_FILE)
    tilt_policy = None
    if os.path.exists(tilt_path):
        tilt_policy = rl_policy.Policy(tilt_path)
        assert tilt_policy.dims[2] == 4, f'{TILT_POLICY_FILE}: command size {tilt_policy.dims[2]}, expected 4'
        print('tilt policy', TILT_POLICY_FILE, 'iter', tilt_policy.meta.get('iteration'),
              'self-test err', f'{tilt_policy.selftest_err:.1e}')
    else:
        print('tilt policy', TILT_POLICY_FILE, 'not found: tilt mode = stand still')
    emote_policies = {}
    for _k, _f in EMOTE_FILES.items():
        _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), _f)
        if os.path.exists(_p):
            emote_policies[_k] = rl_policy.Policy(_p)
            assert emote_policies[_k].dims[2] == 7, f'{_f}: command size {emote_policies[_k].dims[2]}, expected 7'
            print('emote', _k, _f, 'iter', emote_policies[_k].meta.get('iteration'),
                  'clip', emote_policies[_k].clip, 'self-test err', f'{emote_policies[_k].selftest_err:.1e}')
        else:
            print('emote', _k, _f, 'not found: button ignored')
# RL55 (2026-12-22): IMU = Wheeltec / Yesense H30 on USB (rl_imu_h30.H30Reader, body frame, mount checked on the robot
# with imu_h30_steps.py tilt) instead of the MW-AHRS on can0. Same interface; no frames -> start refused (E6).
import rl_imu_h30
imu = rl_imu_h30.H30Reader()

# RL64 (2026-12-23, KJ): battery gauge = current sensor on I2C1 (rl_bat_ina228.py). Charge % (0 = 20.5 V) and minutes left go
# to the controller, voltage / current / used mAh / % into the walking log. Without the sensor everything works as before.
import rl_bat_ina228
bat = rl_bat_ina228.BatMeter()


def start_gauge():
    try:
        # I2C1 is off in config.txt (the face display would need its pins for SPI3): switched on here for this boot
        if not os.path.exists('/dev/i2c-1') and not os.path.exists('/dev/spidev3.0'):
            os.system('sudo dtparam i2c_arm=on')
            for _ in range(20):
                if os.access('/dev/i2c-1', os.R_OK | os.W_OK):
                    break
                t.sleep(0.1)
        ok = bat.start()
        print('battery gauge:', f'{bat.dev.name} at i2c-{bat.where[0]} 0x{bat.where[1]:02X}, {rl_bat_ina228.FIT_TEXT}' if ok
              else 'no sensor found, voltage from the drives only')
    except Exception as e:  # noqa: BLE001
        print('battery gauge off:', e)


start_gauge()

CMD_ZERO = {'m': 0, 'vx': 0, 'vz': 0, 'vr': 0,
       'tr': 0, 'tp': 0, 'ty': 0, 'a': 0, 'h': 0}

cmd      = dict(CMD_ZERO)
cmd_lock = threading.Lock()
cmd_last = 0.0

KEYS = ('m', 'vx', 'vz', 'vr', 'tr', 'tp', 'ty', 'a', 'h')
LIM  = {'vx': 1000, 'vz': 600, 'vr': 92,
        'tr': 20, 'tp': 14, 'ty': 21}
AD_LIM = 30.0
CMD_TIMEOUT = 0.5

VBAT_CUT = 20.0

_vb_last  = 0.0
_vb_flag  = 0
_vb_v     = None      # last bus voltage read by bat_low [V] (RL31: sent to the controller)

def parse_line(s):
    if len(s) < 5 or s[0] != '<':
        return None
    st = s.find('*')
    if st < 0:
        return None
    body = s[1:st]
    try:
        want = int(s[st+1:st+3], 16)
    except ValueError:
        return None
    c = 0
    for ch in body:
        c ^= ord(ch)
    if c != want:
        return None

    p = body.split(',')
    if len(p) != 9:
        return None
    try:
        v = [int(x) for x in p]
    except ValueError:
        return None

    d = dict(zip(KEYS, v))
    if d['m'] not in (0, 1):
        return None
    if not (0 <= d['a'] <= 9):
        return None
    for k, lim in LIM.items():
        if d[k] >  lim: d[k] =  lim
        if d[k] < -lim: d[k] = -lim
    d['h'] = d['h'] / 10.0
    if d['h'] >  AD_LIM: d['h'] =  AD_LIM
    if d['h'] < -AD_LIM: d['h'] = -AD_LIM
    return d


cmd_cnt = [0]                 # parsed controller lines (for the rate print)


# RL40: stop / homing buttons of the controller, sent in the action field of the command line:
#   a = 8 stop   : works in every phase. While the policy runs it is the same as the stop button on the robot
#                  (damping mode, log saved). During the start-up (homing, button waits, stand-up) the main
#                  thread is interrupted, all drives go to damping mode and the program waits like after a stop.
#   a = 9 homing : accepted only in the stopped state (after any stop: button, controller, battery, fall, ...).
#                  The program then restarts itself (same as a restart of quad.service): start-up check, beep,
#                  homing. Outside the stopped state the controller gets "homing refused" (W5, RL53).
#   a = 7 start  : (RL54) accepted only in the ready state = after a start that was refused for the tilt. The robot
#                  still stands on its legs (position control): the start checks run again and the policy starts, no
#                  homing. The button on the robot does the same (hold 0.4 s). Stop works in the ready state too.
# One valid stop line is enough; homing and start need HOME_LINES lines in a row (the controller repeats it).
A_START = 7
A_STOP = 8
A_HOME = 9
HOME_LINES = 3
_rem = {'phase': 'startup',   # 'startup' -> 'run' -> 'stopped'; 'run' <-> 'ready' (start refused for the tilt, RL54)
        'start': False, 'start_n': -1,       # start_n -1: the code must be gone once before it counts
        'stop': False, 'halt': False, 'home': False, 'home_n': 0}


def remote_buttons(d):
    """Handle the stop / homing codes of one parsed command line (any thread); the codes never reach the policy."""
    a = d['a']
    if a != A_HOME:
        _rem['home_n'] = 0
    if a != A_START:
        _rem['start_n'] = 0
    if a not in (A_START, A_STOP, A_HOME):
        return
    d['a'] = 0
    for k in ('vx', 'vz', 'vr', 'tr', 'tp', 'ty'):
        d[k] = 0
    if a == A_START:
        if _rem['phase'] == 'ready' and _rem['start_n'] >= 0:
            _rem['start_n'] += 1
            if _rem['start_n'] >= HOME_LINES:
                _rem['start'] = True
        return
    if a == A_STOP:
        if _rem['phase'] == 'stopped':
            return
        _rem['stop'] = True
        if _rem['phase'] == 'startup' and not _rem['halt']:
            _rem['halt'] = True
            print('controller stop during the start-up')
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)   # -> _halt_hook in the main thread
        return
    _rem['home_n'] += 1
    if _rem['home_n'] < HOME_LINES:
        return
    if _rem['phase'] == 'stopped':
        _rem['home'] = True
    else:
        send_err(5, 'homing refused: stop first', every=2.0, repeat=1, kind='W')   # the robot keeps going


def _damp_direct(nodes=None):
    # damping mode on all 12 drives (or only on nodes), sent directly (usable before the send queue exists)
    for _ in range(2):
        for n in idl + sidl if nodes is None else nodes:
            try:
                can1.send(can.Message(arbitration_id=((n << 5) | 0x00D),
                                      data=list(struct.pack('<ff', 0.0, 0.0)), is_extended_id=False))
                can1.send(can.Message(arbitration_id=((n << 5) | 0x00B),
                                      data=list(struct.pack('<II', 2, 1)), is_extended_id=False))
            except can.CanError as e:
                print('damp send failed', f'0x{n:03X}', e)
        t.sleep(0.05)


def restart_self():
    # replace this process by a fresh run of the same program (start-up check, beep, homing)
    print('restart for homing (controller)')
    sys.stdout.flush()
    bat.stop()                                  # RL64: keep the charge count
    try:
        fuc_BUZ_off()
    except Exception:  # noqa: BLE001
        pass
    for close in (ser.close, can1.shutdown, GPIO.cleanup):
        try:
            close()
        except Exception as e:  # noqa: BLE001
            print('restart: close failed', e)
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable] + sys.argv)


def wait_home_and_restart():
    # stopped state: all drives in damping mode; only the homing button of the controller leaves it
    _rem['phase'] = 'stopped'
    _rem['stop'] = False
    _rem['home'] = False
    _rem['home_n'] = 0
    print('stopped: waiting for the homing button of the controller')
    while not _rem['home']:
        t.sleep(0.05)
    send_err(0, 'homing: restarting')
    restart_self()


def _halt_hook(etype, value, tb):
    # uncaught exception in the main thread: a controller stop during the start-up ends here
    if etype is KeyboardInterrupt and _rem['halt'] and _rem['phase'] != 'stopped':
        try:
            fuc_BUZ_off()
        except Exception:  # noqa: BLE001
            pass
        t.sleep(0.05)
        _damp_direct()
        print('start-up stopped by the controller -> damping mode')
        send_err(0, 'stopped: controller (start-up)')
        wait_home_and_restart()
    sys.__excepthook__(etype, value, tb)


sys.excepthook = _halt_hook


def send_tel(line):
    # telemetry to the controller (leg odometry, RL21): the ESP32 bridge forwards UART lines to BLE notify;
    # a write error must never stop the walking loop
    try:
        ser.write(line.encode('ascii'))
    except Exception:  # noqa: BLE001
        pass


_err_t = {}


def send_err(code, text, every=0.0, repeat=3, kind='E', status=True):
    # error line to the controller, same format as rl_ctrl.err_line (RL28): <E,code,text*CS>
    # every > 0: at most once per that many seconds for this code (resent while a check keeps failing,
    # so a controller that connects later still gets it)
    # kind 'W' (RL53): warning line <W,code,text*CS>; the robot keeps going, so no status line with the code follows
    # status False (RL54): no status line either (the lines of a list before the last one)
    now = t.monotonic()
    if every > 0 and now - _err_t.get((kind, code), -1e9) < every:
        return
    _err_t[(kind, code)] = now
    txt = ''.join(ch if 32 <= ord(ch) < 127 and ch not in ',*<>' else ' ' for ch in str(text))[:80]    # RL54: 48 -> 80
    body = f'{kind},{int(code)},{txt}'
    c = 0
    for ch in body:
        c ^= ord(ch)
    for _ in range(repeat):
        send_tel(f'<{body}*{c:02X}\n')
        t.sleep(0.03)
    if kind != 'E' or not status:
        return
    vb = _vb_v
    st = f'T,{int(code)},-1,0,0,{int(round(vb * 100)) if vb is not None else -1}'   # RL31 status line: no speed
    c = 0
    for ch in st:
        c ^= ord(ch)
    send_tel(f'<{st}*{c:02X}\n')

def uart_thread():
    global cmd_last
    buf = ''
    while True:
        n = ser.in_waiting
        if n:
            buf += ser.read(n).decode('ascii', 'ignore')
        while '\n' in buf:
            line, buf = buf.split('\n', 1)
            d = parse_line(line.strip('\r'))
            if d is None:
                continue
            remote_buttons(d)
            now = t.monotonic()
            active = any(d[k] for k in ('m', 'vx', 'vz', 'vr', 'tr', 'tp', 'ty', 'a'))
            with cmd_lock:
                cmd_cnt[0] += 1
                if active:
                    _term['hold'] = now + TERM_HOLD_S     # the controller is in use: terminal lines are dropped
                elif now - _term['last'] < CMD_TIMEOUT:
                    continue                              # neutral controller line while the terminal drives
                cmd.update(d)
                cmd_last = now
        if len(buf) > 256:
            buf = ''
        t.sleep(0.005)


# RL37: test input from a terminal on the Pi (ssh). Lines in the UART format <m,vx,vz,vr,tr,tp,ty,a,h*CS> sent as
# UDP datagrams to 127.0.0.1:TERM_PORT (sender: cmd_term.py) go through parse_line like controller lines, with the
# same limits and the same CMD_TIMEOUT (no line for 0.5 s = zero command). The socket is bound to the loopback
# address only. Any non-neutral controller line takes over for TERM_HOLD_S; the stop button works as always.
TERM_CMD = True
TERM_PORT = 5599
TERM_HOLD_S = 2.0
_term = {'last': -1e9, 'hold': -1e9, 'n': 0}


def term_thread():
    global cmd_last
    import socket
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sk.bind(('127.0.0.1', TERM_PORT))
    while True:
        try:
            data = sk.recv(256)
        except OSError:
            t.sleep(0.05)
            continue
        for line in data.decode('ascii', 'ignore').split('\n'):
            d = parse_line(line.strip('\r '))
            if d is None:
                continue
            remote_buttons(d)
            now = t.monotonic()
            with cmd_lock:
                if now < _term['hold']:
                    continue
                cmd.update(d)
                cmd_last = now
                _term['last'] = now
                cmd_cnt[0] += 1
                _term['n'] += 1
                first = _term['n'] == 1
            if first:
                print('terminal command input in use (127.0.0.1:%d)' % TERM_PORT)

print('h')

def flush_can():
    # drain only what is already queued; auto-sent frames never leave a quiet gap
    while can1.recv(0) is not None:
        pass


def rtr(node, cmd, timeout=0.05):
    # send one RTR and wait for the matching answer, skipping auto-sent frames
    want = (node << 5) | (cmd & 0x1F)
    flush_can()
    try:
        can1.send(can.Message(arbitration_id=want, is_remote_frame=True,
                              dlc=8, is_extended_id=False))
    except can.CanError:
        return None
    dl = t.monotonic() + timeout
    while True:
        left = dl - t.monotonic()
        if left <= 0:
            return None
        g = can1.recv(left)
        if g is None:
            return None
        if g.arbitration_id == want and not g.is_remote_frame:
            return g

HB_WAIT = 0.25          # s, wait for one cyclic heartbeat (default rate 100 ms)


def _rtr(node, cmd, timeout=0.03):
    # one RTR request, returns the reply data or None
    want = (node << 5) | cmd
    flush_can()
    try:
        can1.send(can.Message(arbitration_id=want, is_remote_frame=True,
                              dlc=8, is_extended_id=False))
    except can.CanError:
        return None
    dl = t.monotonic() + timeout
    while t.monotonic() < dl:
        g = can1.recv(0.005)
        if g is not None and g.arbitration_id == want and not g.is_remote_frame:
            return bytes(g.data)
    return None


def node_check(node, need_closed=False):
    # True only when the node answers and reports no error
    # need_closed: also require the axis to be in CLOSED_LOOP (state 8)
    hb_id = (node << 5) | 0x001
    hb = None
    flush_can()
    dl = t.monotonic() + HB_WAIT
    while t.monotonic() < dl:
        g = can1.recv(0.01)
        if g is not None and g.arbitration_id == hb_id and len(g.data) >= 8:
            hb = bytes(g.data)
            break

    me = _rtr(node, 0x003)              # motor error
    ee = _rtr(node, 0x004)              # encoder error

    if hb is None and me is None and ee is None:
        return False, 'no answer'

    # RL54: 'err axis 0x40 motor 0x8 encoder 0x100 controller flag state 1'; 'motor flag' / 'encoder flag' only when
    # the heartbeat shows the error but its number did not come
    errs = []
    mv = ev = 0
    if me is not None:
        mv = struct.unpack('<Q', me[:8])[0] if len(me) >= 8 else struct.unpack('<I', me[:4])[0]
    if ee is not None:
        ev = struct.unpack('<I', ee[:4])[0]
    ax_err = m_f = e_f = c_f = 0
    ax_st = 8
    if hb is not None:
        ax_err, ax_st, m_f, e_f, c_f = struct.unpack('<IBBBB', hb[:8])
    if ax_err:
        errs.append(f'axis 0x{ax_err:X}')
    if mv or m_f:
        errs.append(f'motor 0x{mv:X}' if mv else 'motor flag')
    if ev or e_f:
        errs.append(f'encoder 0x{ev:X}' if ev else 'encoder flag')
    if c_f & 0x01:
        errs.append('controller flag')
    if need_closed and hb is None:
        errs.append('no heartbeat')
    elif need_closed and ax_st != 8:
        errs.append(f'state {ax_st}')             # 8 = closed loop

    if errs:
        return False, 'err ' + ' '.join(errs)
    return True, 'ok'


# RL63 (2026-12-22): the front hip belts had skipped (0x016 by 6 teeth = 41.7 deg) between two homings and nothing said so.
# The drives count on from homing to homing while they have power, so the end stops must read the same again. Every leg
# homing is compared with the previous one of the same power-on (boot id of the Pi): W6 for each joint that moved by
# HOME_MOVED_DEG or more, resent while the program waits for the confirm press. The new homing itself is used as before.
# A skipped belt and a leg that was blocked in one of the two homings look the same here.
HOME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'home_last.json')
HOME_MOVED_DEG = 4.0            # deg at the joint; one hip belt tooth = 6.9 deg, normal scatter up to ~1.5 deg
HOME_DEG = (18.0, 22.5) * 4 + (10.0,) * 4             # joint degrees per motor turn: hip, knee x 4, roll x 4
HOME_NAME = ('RL_hip', 'RL_knee', 'RR_hip', 'RR_knee', 'FL_hip', 'FL_knee', 'FR_hip', 'FR_knee',
             'RL_roll', 'RR_roll', 'FL_roll', 'FR_roll')
HOME_WARN_S = 8.0               # s between two rounds of W6 lines


def home_moved(homes):
    """[(index, deg)] of the joints whose homing result moved since the last homing of this power-on; stores the new one.
    Never raises: a broken or missing file only means that there is nothing to compare with."""
    moved, last = [], None
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            boot = f.read().strip()
    except OSError:
        boot = ''
    try:
        with open(HOME_FILE) as f:
            d = json.load(f)
        if boot and d['boot'] == boot and len(d['home']) == len(homes):
            last = [float(x) for x in d['home']]
    except Exception:  # noqa: BLE001
        last = None
    if last is None:
        print('homing check: no earlier homing of this power-on')
    else:
        diff = [(h - o) * k for h, o, k in zip(homes, last, HOME_DEG)]
        print('homing check [deg]:', ' '.join(f'{n} {x:+.1f}' for n, x in zip(HOME_NAME, diff)))
        moved = [(i, abs(x)) for i, x in enumerate(diff) if abs(x) >= HOME_MOVED_DEG]
        if len(moved) > 8:
            print('homing check: nearly all joints moved = the drives were switched off in between, not compared')
            moved = []
    try:
        with open(HOME_FILE + '.tmp', 'w') as f:
            json.dump({'boot': boot, 'home': [float(h) for h in homes], 'time': t.strftime('%Y-%m-%d %H:%M:%S')}, f)
        os.replace(HOME_FILE + '.tmp', HOME_FILE)
    except OSError as e:
        print('homing check: file not written', e)
    return moved


def warn_moved(moved):
    for i, x in moved:
        n = (idl + sidl)[i]
        send_err(6, f'end stop moved 0x{n:03X} {HOME_NAME[i]} {x:.1f} deg', kind='W', repeat=2)


def scan_after_homing():
    # one error scan over all 12 nodes before the legs extend.
    # any error -> beep like the start-up check and stop here (homing must be redone)
    bad = []
    for n in idl + sidl:
        ok, why = node_check(n, need_closed=True)
        if not ok:
            ok, why = node_check(n, need_closed=True)      # second look, rules out a missed frame
        if not ok:
            bad.append((n, ('roll ' if n in sidl else '') + f'0x{n:03X} {why}'))
    if not bad:
        print('scan ok: all 12 nodes')
        return
    for _, txt in bad:
        print('scan', txt)
    print('scan failed - fix the drive(s) and restart the program')
    fuc_BUZ_on(0, 0.1, 0.05)
    while True:
        send_list(8, bad, 'scan ')                  # RL29: the controller shows the failed scan (RL54: every drive, E8)
        t.sleep(2.0)


#can1 = can.interface.Bus(channel = 'can1', bustype = 'socketcan')# socketcan_native
#can1.set_filters(None)

# ---- homing move: ramped position target instead of velocity mode ----------
# with the soft RL gains a velocity command pushes with only vel_gain * v
# (about 0.03 Nm). a position target that runs ahead of the joint pushes with
#   torque ~ vel_gain * (pos_gain * lead + v)
# and CREEP_LEAD caps that lead, so the push at the end stop is bounded.
CREEP_LEAD = 0.6      # turn, max lead of the target over the measured position
_cr = {}              # node -> [target, speed, last update time]


def _pos_cmd(node, pos, vff=0.0):
    v = max(-32767, min(32767, int(round(vff*1000))))
    can1.send(can.Message(arbitration_id=((node << 5) | 0x00C),
                          data=list(struct.pack('<fhh', pos, v, 0)), is_extended_id=False))


def vel(id,val):
    # start a homing move at val [turn/s] on this node
    g = None
    while g is None:
        g = rtr(id, 0x009, 0.02)
    p = struct.unpack('<f', bytes(g.data[0:4]))[0]
    _cr[id] = [p, val, t.monotonic()]
    _pos_cmd(id, p)
    can1.send(can.Message(arbitration_id=((id << 5) | (0x00b & 0x1F)), data=list(struct.pack('<II', 3, 1)), is_extended_id=False))


def creep_step(node, pos_meas):
    # advance the target at the homing speed, never more than CREEP_LEAD ahead
    c = _cr.get(node)
    if c is None:
        return
    now = t.monotonic()
    tgt = c[0] + c[1]*(now - c[2])
    if c[1] > 0:
        tgt = min(tgt, pos_meas + CREEP_LEAD)
    else:
        tgt = max(tgt, pos_meas - CREEP_LEAD)
    c[0], c[2] = tgt, now
    _pos_cmd(node, tgt, c[1])
    
STALL_ARM  = 0.3      # s, ignore the start while the motor accelerates
STALL_FRAC = 0.3      # stalled when |vel| < this fraction of the peak speed
STALL_N    = 10        # consecutive slow samples
STALL_MIN  = 0.1      # turn/s, peak below this = never really moved
_st_t0, _st_pk, _st_n = {}, {}, {}


def stall_reset(node):
    # call right after the homing speed command for this node
    _st_t0[node] = t.monotonic()
    _st_pk[node] = 0.0
    _st_n[node] = 0


def stalled(node):
    # True once the encoder speed has stayed low after the motor was moving
    g = rtr(node, 0x009, 0.02)
    if g is None:
        return False
    p, v = struct.unpack('<ff', bytes(g.data[0:8]))
    creep_step(node, p)
    v = abs(v)
    if t.monotonic() - _st_t0.get(node, 0.0) < STALL_ARM:
        _st_pk[node] = max(_st_pk.get(node, 0.0), v)
        return False
    pk = max(_st_pk.get(node, 0.0), v)
    _st_pk[node] = pk
    if pk < STALL_MIN:
        print(f'stall 0x{node:03X}: never moved (peak {pk:.2f}) -> treated as end stop')
        return True
    _st_n[node] = _st_n.get(node, 0) + 1 if v < STALL_FRAC * pk else 0
    return _st_n[node] >= STALL_N


HOME_IQ_ROLL = None   # unused: homing uses the encoder stall only
HOME_IQ_LEG  = None


def home_hit(node, iq_thr=None):
    # end stop reached: the encoder speed stalled (Iq is not used)
    if stalled(node):
        print(f'hit 0x{node:03X} stall')
        return True
    return False

def vel_stop(id):
    _cr.pop(id, None)                   # end the homing move on this node
    while True:
        g = rtr(id, 0x009, 0.02)
        if g is not None:
            k = struct.unpack('<f', bytes(list(g.data)[0:4]))[0]
            break
        
    can1.send(can.Message(arbitration_id=((id << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (k))), is_extended_id=False))
    can1.send(can.Message(arbitration_id=((id << 5) | (0x00d & 0x1F)), data=list(struct.pack('<f', (0))), is_extended_id=False))
    can1.send(can.Message(arbitration_id=((id << 5) | (0x00b & 0x1F)), data=list(struct.pack('<II', 3, 5)), is_extended_id=False))
    return k




print('call')
idl = [0x010,0x011,0x012,0x013,0x014,0x015,0x016,0x017]
# roll drives per code leg (RL, RR, FL, FR). KJ 2026-12-01 had the four roll motors remounted turned 180 deg about
# yaw (ids on the diagonal leg, [0x021,0x020,0x019,0x018], RL27 .. RL53). KJ 2026-12-21: back to the old mounting and
# the old ids: RL 0x018, RR 0x019, FL 0x020, FR 0x021 (check with node_wiggle.py before the first walk).
# Diagonal legs share the ccw_list sign (RL/FR cw, RR/FL ccw), so homing and signs stay as they are.
sidl = [0x018,0x019,0x020,0x021]
tgl = 0

# RL60 (2026-12-22, KJ: thigh and knee start in damping mode): the 8 hip / knee drives do not hold their position from
# the program start until the leg homing; they only resist motion. vel_stop() at the start of the leg homing reads the
# position of that moment and switches them back to position control (as after a stop + homing from the controller).
# Sent here for the drives that are already up and again after the start check, when all 12 answer.
_damp_direct(idl)
print('hip / knee drives in damping mode until the leg homing')




# RL54: every round looks at all 12 drives and the IMU and reports every failing part (before: only the first one).
# The program goes on only when one whole round is clean. RL34: all three IMU streams must be fresh.
IMU_NAMES = {0x33: 'acc', 0x34: 'gyro', 0x35: 'euler'}
CHECK_SEND_S = 2.0        # s, the list is sent again this often (at once when it changed)


def start_check_round(last_bad=()):
    """One look at every drive and the IMU -> list of (part, text), empty when everything is fine."""
    bad = []
    for n in idl + sidl:
        ok, why = node_check(n)
        if not ok and n not in last_bad:
            ok, why = node_check(n)               # second look, rules out a missed frame
        if not ok:
            bad.append((n, ('roll ' if n in sidl else '') + f'0x{n:03X} {why}'))
    now = t.monotonic()
    with imu.lock:
        miss = [IMU_NAMES[k] for k in sorted(imu.tk) if imu.cnt[k] == 0 or now - imu.tk[k] > 0.3]
    if miss:
        bad.append(('imu', 'imu no data ' + ' '.join(miss)))
    return bad


def send_list(code, bad, prefix=''):
    """One error line per failing part: '<prefix>k/N text'; the status line follows the last one only."""
    for k, (_, txt) in enumerate(bad, 1):
        send_err(code, f'{prefix}{k}/{len(bad)} {txt}', repeat=1, status=k == len(bad))


start_err = False         # RL29: a failed start-up check was sent to the controller
_bad, _sent, _sent_t = [], None, -1e9
while True:
    _bad = start_check_round([p for p, _ in _bad])
    if not _bad:
        break
    print(f'start check: {len(_bad)} failing: ' + ' | '.join(x for _, x in _bad))
    if _bad != _sent or t.monotonic() - _sent_t >= CHECK_SEND_S:
        send_list(7, _bad)
        _sent, _sent_t = _bad, t.monotonic()
    if not start_err:
        fuc_BUZ_on(0, 0.1, 0.05)
    start_err = True
    t.sleep(0.1)
print('start check ok: 12 drives, imu', dict(imu.cnt))
_damp_direct(idl)         # RL60: also the drives that came up during the check
if start_err:
    send_err(0, 'actuator check ok')          # replaces the red banner on the controller
#t.sleep(3)

ccw_list =[1,2,5,6,9,10]

fuc_BUZ_off()

# RL40: controller lines are read from here on, so its stop button works during the homing and the stand-up
threading.Thread(target=uart_thread, daemon=True).start()


JETSON_ADDR = ('10.0.0.2', 5611)


def phase_thread():
    # RL46: program phase to the controller twice a second, <P,n*CS>: 0 start-up (check, homing, stand-up),
    # 1 running (RUN_MODE), 2 stopped (damping, waiting for the homing button), 3 ready (RL54: start refused for the
    # tilt; the legs hold the robot, waiting for a new start or the stop). The controller page (v55) enables
    # its homing button only in phase 2; homing in another phase is refused here anyway (remote_buttons).
    # RL61 (KJ 2026-12-22): the same phase goes to the Jetson (wired link, UDP, no answer expected), which records the
    # depth cameras while the policy runs (~/depth/depth_auto.py). Without a Jetson nothing changes here.
    import json
    import socket
    code = {'startup': 0, 'run': 1, 'stopped': 2, 'ready': 3}
    js = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    js.setblocking(False)
    while True:
        try:
            js.sendto(json.dumps({'phase': code.get(_rem['phase'], 0), 'mono': t.monotonic(), 'wall': t.time(),
                                  't0': rl_ctrl.RUN_INFO['t0'], 'log': rl_ctrl.RUN_INFO['log'],
                                  'ver': CTRL_VER}).encode('ascii'), JETSON_ADDR)
        except Exception:  # noqa: BLE001
            pass                                    # cable out / no Jetson: the robot does not care
        body = f"P,{code.get(_rem['phase'], 0)},2"      # 2 = error numbers of RL54 (E5 split, E7 check, E8 scan)
        try:                                            # RL64: charge [%] and minutes left at the average load, -1 unknown
            b, mi = bat.get_bat(), bat.get_minutes()
            body += f",{-1 if b is None else round(b)},{-1 if b is None or mi is None else min(999, round(mi))}"
        except Exception:  # noqa: BLE001
            body += ',-1,-1'
        c = 0
        for ch in body:
            c ^= ord(ch)
        send_tel(f'<{body}*{c:02X}\n')
        t.sleep(0.5)


threading.Thread(target=phase_thread, daemon=True).start()
if TERM_CMD:
    threading.Thread(target=term_thread, daemon=True).start()

# RL34: checks done -> 3 s continuous beep, 1 s pause, then the homing starts
print('homing starts after the beep')
fuc_BUZ_on(1, 0.1, 0.0, 3)
fuc_BUZ_wait()
t.sleep(1)
chtf = True

while chtf:
    print('i')
    cl = None
    sel = [True,True,True,True]
    home_list = [None,None,None,None,None,None,None,None,None,None,None,None]
    si = 0
    while si < len(sidl):
        #print(si + 8)
        #print(si+8 in ccw_list)
        if si+8 in ccw_list:
            can1.send(can.Message(arbitration_id=((sidl[si] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(sidl[si]) - 1))), is_extended_id=False))
        
        else:
            can1.send(can.Message(arbitration_id=((sidl[si] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(sidl[si]) + 1))), is_extended_id=False))
        
        si = si + 1
    t.sleep(0.2)
    svi = 0
    while svi < len(sidl):
        t.sleep(0.01)
        print(svi + 8)
        print(svi+8 in ccw_list)
    
        if svi+8 in ccw_list:
            vel(sidl[svi],4)
        else:
            vel(sidl[svi],-4)
        stall_reset(sidl[svi])
        svi = svi + 1



    while True:
    #print('ss')
        print(sel)
        i = 0
        while i < len(sidl):
            if sel[i]:
                ir = i
                if sel[ir]:
                    if home_hit(sidl[ir], HOME_IQ_ROLL):
                        if ir+8 in ccw_list:
                            home_list[ir+8] = vel_stop(sidl[ir]) -0.8
                            print("r")
                        else:
                            home_list[ir+8] = vel_stop(sidl[ir]) +0.8
                            print("l")
                        print(home_list)
                        mm = can.Message(arbitration_id=((sidl[ir] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[ir+8]))), is_extended_id=False)
                        can1.send(mm)
                        sel[ir] = False
        
            i = i + 1
    #ir = 0
    
  
    
   
       
        if ((True in sel[0:len(sidl)]) == False) and ((None in home_list[8:len(sidl)+8]) == False):
            #t.sleep(0.1)
            break
    fuc_BUZ_on(1, 0.1, 0.05,3)
    print(home_list)
    tm = None
    while True:
        print(GPIO.input(fuc_in))
        t.sleep(0.1)
        if GPIO.input(fuc_in) ==tgl:
            if tm == None:
                tm = t.monotonic()
            elif 1< t.monotonic() - tm:
                    chtf = False
                    fuc_BUZ_on(1, 0.1, 0.0,0.6)
                    break
                
                
        else:
            if tm != None:
                if 1>= t.monotonic() - tm >=0.2:
                    fuc_BUZ_on(1, 0.1, 0.05,2)
                    break
                
                elif 1< t.monotonic() - tm:
                    chtf = False
                    fuc_BUZ_on(1, 0.1, 0.0,0.6)
                    break
                else:
                    tm = None
                    
                    
                
            
            
    


    print("confrim")
    t.sleep(1)
    
    
t.sleep(1)
chtf = True    

dist_list1 = [-45,179,22,134]
dist_list2 = [-35,35]
start_list1 = [180,21]
start2 = 35

def motor_to(id,deg):
    if id < 8:
        idx = idl[id]
    else:
        idx = sidl[id-8]
        
    if id < 8:
        start = start_list1[id%2]
    else:
        start = start2
        
    if id < 8:
        if id == 0:
            dist0 = dist_list1[0]
            dist1 = dist_list1[1]
        elif id%2 == 0:
            dist0 = dist_list1[0]
            dist1 = dist_list1[1]
        else:
            dist0 = dist_list1[2]
            dist1 = dist_list1[3]
    else:
        dist0 = dist_list2[0]
        dist1 = dist_list2[1]
    if deg <= dist1 or deg >= dist0:
        
        if id in ccw_list:
            can1.send(can.Message(arbitration_id=((idx << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[id] - ((start - float(deg))/10)))), is_extended_id=False))
        else:
            can1.send(can.Message(arbitration_id=((idx << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[id] + ((start - float(deg))/10)))), is_extended_id=False))
    else:
        print("out of range")
        


def read_vbus(mid, timeout=0.05):
    with rtr_lock:
        while can1.recv(0.0) is not None:
            pass
        try:
            can1.send(can.Message(arbitration_id=((mid << 5) | (0x017 & 0x1F)),
                      is_remote_frame=True, dlc=8, is_extended_id=False))
        except can.CanError:
            return None
        dl = t.monotonic() + timeout
        while t.monotonic() < dl:
            g = can1.recv(0.005)
            if g != None and g.arbitration_id == ((mid << 5) | (0x017 & 0x1F)):
                return struct.unpack('<f', bytes(list(g.data)[0:4]))[0]
    return None

def get_vbat():
    # battery voltage [V]: the gauge (RL64), else the last bus voltage from bat_low; None before the first read
    v = bat.get_vbat()
    return _vb_v if v is None else v


def bat_low(period=10.0):
    global _vb_last, _vb_flag, _vb_v
    if _vb_flag:
        return 1
    now = t.monotonic()
    if now - _vb_last < period:
        return 0
    _vb_last = now
    for nid in idl:
        v = read_vbus(nid)
        if v is not None:
            _vb_v = v
            if v < VBAT_CUT:
                _vb_flag = 1
                print('battery %.2f V' % v)
                return 1
            return 0
    return 0

motor_to(8,0)
motor_to(9,0)
motor_to(10,0)
motor_to(11,0)

while chtf:
    cl = None
    el = [True,True,True,True,True,True,True,True]
    home_list[:8] = [None,None,None,None,None,None,None,None]
    
    t.sleep(1)

    pi = 1
    while pi < len(idl):
        print("h")
        if pi in ccw_list:
            can1.send(can.Message(arbitration_id=((idl[pi] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(idl[pi]) - 1))), is_extended_id=False))
            #t.sleep(0.05)
            can1.send(can.Message(arbitration_id=((idl[pi-1] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(idl[pi-1]) + 0.5))), is_extended_id=False))
        
        else:
            can1.send(can.Message(arbitration_id=((idl[pi] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(idl[pi]) + 1))), is_extended_id=False))
            #t.sleep(0.05)
            can1.send(can.Message(arbitration_id=((idl[pi-1] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(idl[pi-1]) - 0.5))), is_extended_id=False))
        pi = pi + 2
    t.sleep(0.2)

    #pl = [None,None,None,None,None,None,None,None,None,None,None,None]
    vi = 1
    while vi < len(idl):
        if vi in ccw_list:
            vel(idl[vi],7)
        else:
            vel(idl[vi],-7)
        stall_reset(idl[vi])
        vi = vi + 2
    
    
    print("g")    
    t.sleep(0.01)
    
    i = 1
    lc = 0
    while True:
        #print('ss')
        i = 1
        while i < len(idl):
            if el[i]:
                ir = i
                if el[ir]:
                    if home_hit(idl[ir], HOME_IQ_LEG):
                        lc = lc + 1
                        if ir in ccw_list:
                            mm = can.Message(arbitration_id=((idl[ir] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(idl[ir]) -1.5))), is_extended_id=False)
                        else:
                            mm = can.Message(arbitration_id=((idl[ir] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (vel_stop(idl[ir]) +1.5))), is_extended_id=False)
                    
                        can1.send(mm)
                        el[ir] = False
        
            i = i + 2
        if lc == (3 if len(idl)>8 else m.floor(len(idl)/2)):        
            break
    
    
    t.sleep(0.5)    
    el = [True,True,True,True,True,True,True,True]   
    vi = 0
    while vi < len(idl):
        if (vi % 2) == 0:
            cve = 6
        else:
            cve = 4.8
            
        if vi in ccw_list:
            vel(idl[vi],cve)
        else:
            vel(idl[vi],-1*cve)
        stall_reset(idl[vi])
        vi = vi + 1
    
    
    
    t.sleep(0.01)


    while True:
        #print('ss')
        i = 0
        while i < len(idl):
            if el[i]:
                ir = i
                if el[ir]:
                    if home_hit(idl[ir], HOME_IQ_LEG):
                        if ir in ccw_list:
                            home_list[ir] = vel_stop(idl[ir]) -0.15
                        else:
                            home_list[ir] = vel_stop(idl[ir]) +0.15
                        mm = can.Message(arbitration_id=((idl[ir] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[ir]))), is_extended_id=False)
                        can1.send(mm)
                        el[ir] = False
        
            i = i + 1
    #ir = 0
    
  
    
    
       
        if ((True in el[0:len(idl)]) == False) and ((None in home_list[0:len(idl)]) == False):
            #t.sleep(0.1)
            break
    
    
    print('clear',home_list)
    moved = home_moved(home_list)               # RL63: belt check against the previous homing
    warn_moved(moved)
    t_warn = t.monotonic()
    fuc_BUZ_on(1, 0.1, 0.05,3)
    tm = None
    while True:
        if moved and tm is None and t.monotonic() - t_warn > HOME_WARN_S:
            warn_moved(moved)
            t_warn = t.monotonic()
        print(GPIO.input(fuc_in))
        t.sleep(0.1)
        if GPIO.input(fuc_in) ==tgl:
            if tm == None:
                tm = t.monotonic()
            elif 1< t.monotonic() - tm:
                    fuc_BUZ_on(1, 0.1, 0.0,0.6)
                    chtf = False
                    break
        else:
            if tm != None:
                if 1>= t.monotonic() - tm >=0.2:
                    fuc_BUZ_on(1, 0.1, 0.05,2)
                    break
                
                elif 1< t.monotonic() - tm:
                    fuc_BUZ_on(1, 0.1, 0.0,0.6)
                    chtf = False
                    break
                else:
                    tm = None
            
            
print("confrim")
scan_after_homing()                     # errors -> beep and stop before the legs extend
t.sleep(2)
    
    
    
    
#home_deg = [180,21,180,21,180,21,180,21]
pos_xyz = [[-35.5,225,77],[-35.5,225,77],[-35.5,225,77],[-35.5,225,77]]  
l1 = 110
l2 = 95
l3 = 100
l4 = 83.25

def leg_to(leg_set,x,y):
    pos_xyz[leg_set][0] = x
    pos_xyz[leg_set][1] = y
    x = round(x,3)
    y = round(y,3)
    th1 = (m.asin((m.pow(x,2)+m.pow(y,2)-m.pow(l2,2)+m.pow(((-1*l3)-l1),2)) / (-2*((-1*l3)-l1)*m.sqrt(m.pow(x,2)+m.pow(y,2)))) - m.atan2(x, y))
    wpos1 = round(m.degrees(m.acos((m.pow(l3,2)+m.pow(l2,2)-(m.pow(x-(m.cos(th1)*l1),2)+m.pow(y-(m.sin(th1)*l1),2)))/(2*l3*l2))),3)
    wpos0 = round(m.degrees(th1),3)
    wpos0_o = wpos0
    wpos1_o = wpos1
    if ((-45 <= wpos0 <= 179) and (22 <= wpos1 <= 134)) == False:
        print('out')
        if -45 > wpos0:
            wpos0_o = -45
        if 179 < wpos0:
            wpos0_o = 179
        if 22 > wpos1:
            wpos1_o = 22
        if 134 < wpos1:
            wpos1_o = 134
    if ((leg_set*2) in ccw_list):
        can1.send(can.Message(arbitration_id=((idl[leg_set*2] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[leg_set*2] - ((180 - float(wpos0_o))/18)))), is_extended_id=False))
        can1.send(can.Message(arbitration_id=((idl[(leg_set*2)+1] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[(leg_set*2)+1] + ((float((180 - wpos0_o) + wpos1_o)-21)/22.5)))), is_extended_id=False))
    else:
        can1.send(can.Message(arbitration_id=((idl[leg_set*2] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[leg_set*2] + ((180 - float(wpos0_o))/18)))), is_extended_id=False))
        can1.send(can.Message(arbitration_id=((idl[(leg_set*2)+1] << 5) | (0x00c & 0x1F)), data=list(struct.pack('<f', (home_list[(leg_set*2)+1] - ((float((180 - wpos0_o) + wpos1_o)-21)/22.5)))), is_extended_id=False))
    t.sleep(0.005)


cq = queue.Queue()

def can_sender():
    while True:
        msg = cq.get()
        can1.send(msg)
        
threading.Thread(target=can_sender, daemon=True).start()
       
# ---- coordinate layers ----------------------------------------------
# base  : what the walk / tilt planners command (same as before)
# add   : correction offsets added on top (absolute, 0 = no correction)
# sent  : base + add, solved and sent once per timeline tick by out_legs()
state_x = [0.0]*4
state_y = [0.0]*4
state_z = [0.0]*4
add_x   = [0.0]*4
add_y   = [0.0]*4
add_z   = [0.0]*4
TL_RUN  = False                 # True while the master timeline owns CAN output


def leg_to_3d(leg_set,x,y,z,pause=0.002):
    # set the base coordinate. before the timeline starts it is sent at once
    pos_xyz[leg_set][0] = x
    pos_xyz[leg_set][1] = y
    pos_xyz[leg_set][2] = z
    state_x[leg_set] = x
    state_y[leg_set] = y
    state_z[leg_set] = z
    if not TL_RUN:
        _ik_send(leg_set, x + add_x[leg_set], y + add_y[leg_set], z + add_z[leg_set])

VFF_ON   = False                 # policy mode: vel_ff = 0
VFF_GAIN = 0.5                   # start at half, raise to 1.0 after checking

last_tgt = {}

def pos_msg(node, pos):
    # 0x00C Set_Input_Pos: pos [turn], vel_ff [0.001 turn/s], torque_ff = 0
    vff = 0
    if VFF_ON and TL_RUN and node in last_tgt:
        v = VFF_GAIN*(pos - last_tgt[node])/TICK
        vff = max(-32767, min(32767, int(round(v*1000))))
    last_tgt[node] = pos
    return can.Message(arbitration_id=((node << 5) | 0x00C),
                       data=list(struct.pack('<fhh', pos, vff, 0)),
                       is_extended_id=False)

def _ik_send(leg_set, x, y, z):
    x = round(x,3)
    y = round(y,3)
    z = round(z,3)

    r2 = z*z + y*y
    a2 = r2 - l4*l4
    if a2 < 1.0:                       # foot inside the hip offset circle
        a2 = 1.0
    a = m.sqrt(a2)
    d = m.sqrt(x*x + a*a)

    sv = (x*x + a*a - l2*l2 + ((-1*l3) - l1)**2) / (-2*((-1*l3) - l1)*d)
    cl = False
    if sv > 1.0:  sv = 1.0;  cl = True # target out of reach -> nearest pose
    if sv < -1.0: sv = -1.0; cl = True
    th1 = m.asin(sv) - m.atan2(x, a)

    cv = (l3*l3 + l2*l2 - ((x - m.cos(th1)*l1)**2 + (a - m.sin(th1)*l1)**2))/(2*l2*l3)
    if cv > 1.0:  cv = 1.0;  cl = True
    if cv < -1.0: cv = -1.0; cl = True
    wpos1 = round(m.degrees(m.acos(cv)), 3)
    wpos0 = round(m.degrees(th1), 3)

    s2 = a/m.sqrt(r2) if r2 > 1e-6 else 1.0
    if s2 > 1.0: s2 = 1.0
    wpos2 = round(m.degrees(m.atan2(z, y) + m.asin(s2)) - 90, 3)
    if cl:
        print(f'reach leg{leg_set} ({x:.0f}, {y:.0f}, {z:.0f})')

    wpos0_o = wpos0
    wpos1_o = wpos1
    wpos2_o = wpos2
    if ((-45 <= wpos0 <= 179) and (22 <= wpos1 <= 134) and (-35 <= wpos2 <= 35)) == False:
        print('out')
        if -45 > wpos0:
            wpos0_o = -45
        if 179 < wpos0:
            wpos0_o = 179
        if 22 > wpos1:
            wpos1_o = 22
        if 134 < wpos1:
            wpos1_o = 134
        if -35 > wpos2:
            wpos2_o = -35
        if 35 < wpos2:
            wpos2_o = 35
    if leg_set+8 in ccw_list:
        cq.put(pos_msg(sidl[leg_set], home_list[leg_set+8] - ((35 - float(wpos2_o))/10)))
    else:
        cq.put(pos_msg(sidl[leg_set], home_list[leg_set+8] + ((35 - float(wpos2_o))/10)))
    if ((leg_set*2) in ccw_list):
        cq.put(pos_msg(idl[leg_set*2],   home_list[leg_set*2]   - ((180 - float(wpos0_o))/18)))
        cq.put(pos_msg(idl[leg_set*2+1], home_list[leg_set*2+1] + ((float((180 - wpos0_o) + wpos1_o)-21)/22.5)))
    else:
        cq.put(pos_msg(idl[leg_set*2],   home_list[leg_set*2]   + ((180 - float(wpos0_o))/18)))
        cq.put(pos_msg(idl[leg_set*2+1], home_list[leg_set*2+1] - ((float((180 - wpos0_o) + wpos1_o)-21)/22.5)))
        
    #t.sleep(pause)
    

rtr_lock = threading.Lock()

pre_x = -25
pre_y = 240
pre_z = 80

trd = threading.Thread
axl_x = 301.5/2
axl_z = 99/2
axl_y = 60                       # CoM height above the hip plane [mm]

leg_mount = [(-axl_x,  axl_z),
             (-axl_x, -axl_z),
             ( axl_x,  axl_z),
             ( axl_x, -axl_z)]

TICK    = 0.02                   # control period [s]  (50 Hz)

t.sleep(0.3)



leg_to(0,-142.825,-67.175)
leg_to(1,-142.825,-67.175)
leg_to(2,-142.825,-67.175)
leg_to(3,-142.825,-67.175)



t.sleep(0.35)


leg_to_3d(0,pre_x,pre_y,pre_z)
leg_to_3d(1,pre_x,pre_y,pre_z)
leg_to_3d(2,pre_x,pre_y,pre_z)
leg_to_3d(3,pre_x,pre_y,pre_z)

t.sleep(1)

iid = 0
while iid < len(idl):
    can1.send(can.Message(arbitration_id=((idl[iid] << 5) | (0x00b & 0x1F)), data=list(struct.pack('<II', 3, 1)), is_extended_id=False))
    iid = iid + 1
iid = 0
while iid < len(sidl):
    can1.send(can.Message(arbitration_id=((sidl[iid] << 5) | (0x00b & 0x1F)), data=list(struct.pack('<II', 3, 1)), is_extended_id=False))
    iid = iid + 1


fuc_BUZ_on(1, 0.4, 0.05,2)

tm = None
while True:
        print(GPIO.input(fuc_in))
        t.sleep(0.1)
        if GPIO.input(fuc_in) ==tgl:
            if tm == None:
                tm = t.monotonic()
            elif t.monotonic() - tm >=0.4:
                    fuc_BUZ_on(1, 0.2, 0.0,0.1)
                    fuc_BUZ_wait()
                    t.sleep(0.1)
                    fuc_BUZ_on(1, 0.1, 0.0,0.8)
                    fuc_BUZ_wait()
                    break
        else:
            if tm != None:
                if t.monotonic() - tm >=0.4:
                    fuc_BUZ_on(1, 0.2, 0.0,0.1)
                    fuc_BUZ_wait()
                    t.sleep(0.1)
                    fuc_BUZ_on(1, 0.1, 0.0,0.8)
                    fuc_BUZ_wait()
                    break
                else:
                    tm = None    




def get_cmd():
    with cmd_lock:
        if t.monotonic() - cmd_last > CMD_TIMEOUT:
            return dict(CMD_ZERO)
        return dict(cmd)


can1.set_filters([{'can_id': 0x017, 'can_mask': 0x01F, 'extended': False}])   # only vbus answers from here on
TL_RUN = True

jmap = rl_io.JointMap(idl, sidl, home_list, ccw_list)
enc  = rl_io.EncoderReader(jmap.node, 'can1')



def send_pos(node, turn):
    cq.put(pos_msg(node, turn))                 # vel_ff = 0 (VFF_ON False), torque_ff = 0


def damp_all():
    # damping mode on all 12 drives: velocity control, input velocity 0 -> torque = -vel_gain * speed
    dl = t.monotonic() + 0.3
    while not cq.empty() and t.monotonic() < dl:  # let the queued position frames go first
        t.sleep(0.005)
    t.sleep(0.01)
    for n in idl + sidl:
        try:
            can1.send(can.Message(arbitration_id=((n << 5) | 0x00D),
                                  data=list(struct.pack('<ff', 0.0, 0.0)), is_extended_id=False))
            can1.send(can.Message(arbitration_id=((n << 5) | 0x00B),
                                  data=list(struct.pack('<II', 2, 1)), is_extended_id=False))
        except can.CanError as e:
            print('damp send failed', f'0x{n:03X}', e)


BTN_STOP_S = 0.2                # s, RL62 (KJ 2026-12-22): the robot's button held this long without a break = stop
_btn = {'armed': False, 'n': 0, 't0': None, 'low': 0.0, 'short': 0}      # low: s the line has read pressed so far


def btn_clear():
    _btn.update(armed=False, n=0, t0=None, low=0.0)


def stop_req():
    """'' = go on, 'controller' = stop code of the controller (RL40), 'body button' = the button on the robot was released
    once and then read pressed for BTN_STOP_S. RL62: the source goes to the log and the controller. On 2026-12-22 the
    robot stopped at 1.0 m/s on an unpressed button; until RL61 60 ms were enough and nothing told the two apart."""
    if _rem['stop']:
        return 'controller'
    p = GPIO.input(fuc_in) == tgl
    if not _btn['armed']:
        if not p:
            _btn['armed'] = True
        return ''
    now = t.monotonic()
    if p:
        if _btn['t0'] is None:
            _btn['t0'] = now
        _btn['n'] += 1
        _btn['low'] = max(now - _btn['t0'], 0.001)        # > 0 from the first pressed reading on
        if _btn['n'] >= 5 and now - _btn['t0'] >= BTN_STOP_S - 1e-3:       # 5 readings: one late step is not a press
            return 'body button'
    elif _btn['n']:
        _btn['short'] += 1
        if _btn['short'] <= 50:
            print(f"body button line pressed for {now - _btn['t0']:.2f} s only: ignored (stop needs {BTN_STOP_S} s)")
        _btn.update(n=0, t0=None, low=0.0)
    return ''


START_HOLD_S = 0.4              # s, the robot's button held this long = start (same as the first start press)


def wait_ready():
    """RL54: after a start refused for the tilt. The legs keep holding the standing pose, so the robot can be put on
    another spot. Returns True on a start (controller a = 7 or the button on the robot), False after a stop or a low
    battery (damping mode already set)."""
    _rem['start'] = False
    _rem['start_n'] = -1                        # a start code still being sent must end first
    _rem['phase'] = 'ready'
    print('ready: put the robot level, then press start (robot button or controller); no homing needed')
    released, t0 = False, None
    while True:
        if _rem['stop']:
            why, code = 'stopped: controller', 0
            break
        if bat_low():
            why, code = 'battery low', 1
            break
        now = t.monotonic()
        if GPIO.input(fuc_in) == tgl:
            if released:
                t0 = now if t0 is None else t0
        else:
            released, t0 = True, None
        if _rem['start'] or (t0 is not None and now - t0 >= START_HOLD_S):
            btn_clear()                           # this press must not count as the stop press
            _rem['phase'] = 'run'
            return True
        t.sleep(0.02)
    damp_all()
    print('ready state left:', why, '-> damping mode')
    send_err(code, why)
    return False


_rem['phase'] = 'run'                   # from here the controller stop goes through stop_req (damping, log saved)
if RUN_MODE == 'check':
    rl_io.run_check(enc, imu, jmap, last_tgt, get_cmd, cmd_cnt, bat_low, TICK, ver=CTRL_VER)
elif RUN_MODE == 'rl':
    while True:
        while GPIO.input(fuc_in) == tgl:         # the start press may still be held
            t.sleep(0.02)
        fuc_BUZ_on(1, 0.1, 0.05, 2)
        res = rl_ctrl.run_rl(policy, enc, imu, jmap, last_tgt, get_cmd, send_pos, damp_all, bat_low, stop_req,
                             TICK, ver=CTRL_VER, send_msg=cq.put, tilt_policy=tilt_policy, send_tel=send_tel,
                             get_vbat=get_vbat, emote_policies=emote_policies, get_btn=lambda: _btn['low'],
                             get_bat=bat.get_bat, get_batlog=bat.log_row)
        if res != rl_ctrl.REFUSED_TILT or not wait_ready():      # RL54: refused for the tilt -> start again
            break
    fuc_BUZ_on(1, 0.1, 0.0, 0.6)                # same long beep as the homing confirm
    fuc_BUZ_wait()
elif RUN_MODE == 'hold':
    while GPIO.input(fuc_in) == tgl:
        t.sleep(0.02)
    fuc_BUZ_on(1, 0.1, 0.05, 2)
    rl_ctrl.run_hold(enc, imu, jmap, last_tgt, send_pos, cq.put, damp_all, bat_low, stop_req, TICK, ver=CTRL_VER)
    fuc_BUZ_on(1, 0.1, 0.0, 0.6)
    fuc_BUZ_wait()
elif RUN_MODE == 'chirp':
    while GPIO.input(fuc_in) == tgl:
        t.sleep(0.02)
    fuc_BUZ_on(1, 0.1, 0.05, 2)
    rl_ctrl.run_chirp(enc, imu, jmap, last_tgt, send_pos, cq.put, damp_all, bat_low, stop_req, TICK, ver=CTRL_VER)
    fuc_BUZ_on(1, 0.1, 0.0, 0.6)
    fuc_BUZ_wait()

print("saik")
if RUN_MODE != 'check':
    wait_home_and_restart()             # RL40: stay alive in the stopped state; the homing button restarts
