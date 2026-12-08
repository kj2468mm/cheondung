CTRL_VER = 'RL33'          # RL-only controller: homing + stand-up, then RUN_MODE
RUN_MODE = 'rl'        # 'check': passive sensor / mapping check (nothing is sent after stand-up)
                          # 'rl'   : policy walking (rl_ctrl.py), stop with the button -> damping mode
                          # 'hold' : static test, hold the default pose and log angles + all drive currents
                          #          (robot lifted, feet free; rl_ctrl.run_hold), stop with the button
                          # 'chirp': actuator identification sweep on all joints, ends by itself
                          #          (robot lifted, feet free; rl_ctrl.run_chirp), button = stop
POLICY_FILE = 'policy_s2r9b_29600.npz'   # in the same folder as this file (S2R9b2 29600: stairs + roll; previous policy_s2r8_25398.npz)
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


import queue
import threading
import RPi.GPIO as GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setup(fuc_in, GPIO.IN)
GPIO.setup(fuc_out, GPIO.OUT) #can crash with 19

import can
import time as t
import struct

from fuc_io import (fuc_LED_init, fuc_LED_on, fuc_LED_off, fuc_LED_wait,
                    fuc_BUZ_init, fuc_BUZ_on, fuc_BUZ_off, fuc_BUZ_wait,
                    fuc_BUZ_tone, fuc_IO_close)

fuc_LED_init(fuc_out)
fuc_BUZ_init(12)

import serial
ser = serial.Serial('/dev/ttyAMA3', 115200,timeout=0.005)    
ser.close()    
ser.open()    

can1 = can.interface.Bus(channel = 'can1', interface = 'socketcan')# socketcan_native


can1.set_filters(None)

_raw_send = can1.send


def _send8(msg, timeout=None):
    # 0x00C Set_Input_Pos and 0x00D Set_Input_Vel have no DLC check in this firmware:
    # a 4-byte frame leaves the feed-forward fields full of stale bytes (with the
    # auto-sent encoder traffic those are other nodes' data). pad them to 8 with zeros.
    if (not msg.is_remote_frame and (msg.arbitration_id & 0x1F) in (0x00C, 0x00D)
            and len(msg.data) < 8):
        msg.data = bytearray(msg.data) + bytearray(8 - len(msg.data))
        msg.dlc = 8
    return _raw_send(msg, timeout)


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
imu = rl_io.ImuReader('can0')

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


def send_tel(line):
    # telemetry to the controller (leg odometry, RL21): the ESP32 bridge forwards UART lines to BLE notify;
    # a write error must never stop the walking loop
    try:
        ser.write(line.encode('ascii'))
    except Exception:  # noqa: BLE001
        pass


_err_t = {}


def send_err(code, text, every=0.0, repeat=3):
    # error line to the controller, same format as rl_ctrl.err_line (RL28): <E,code,text*CS>
    # every > 0: at most once per that many seconds for this code (resent while a check keeps failing,
    # so a controller that connects later still gets it)
    now = t.monotonic()
    if every > 0 and now - _err_t.get(code, -1e9) < every:
        return
    _err_t[code] = now
    txt = ''.join(ch if 32 <= ord(ch) < 127 and ch not in ',*<>' else ' ' for ch in str(text))[:48]
    body = f'E,{int(code)},{txt}'
    c = 0
    for ch in body:
        c ^= ord(ch)
    for _ in range(repeat):
        send_tel(f'<{body}*{c:02X}\n')
        t.sleep(0.03)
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
            with cmd_lock:
                cmd.update(d)
                cmd_last = t.monotonic()
                cmd_cnt[0] += 1
        if len(buf) > 256:
            buf = ''
        t.sleep(0.005)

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

    errs = []
    if hb is not None:
        ax_err, ax_st, m_f, e_f, c_f = struct.unpack('<IBBBB', hb[:8])
        if ax_err: errs.append(f'axis 0x{ax_err:X}')
        if m_f:    errs.append('motor flag')
        if e_f:    errs.append('encoder flag')
        if c_f & 0x01: errs.append('controller flag')
        if need_closed and ax_st != 8: errs.append(f'state {ax_st} (not closed loop)')
    elif need_closed:
        errs.append('no heartbeat')
    if me is not None:
        v = struct.unpack('<Q', me[:8])[0] if len(me) >= 8 else struct.unpack('<I', me[:4])[0]
        if v: errs.append(f'motor 0x{v:X}')
    if ee is not None:
        v = struct.unpack('<I', ee[:4])[0]
        if v: errs.append(f'encoder 0x{v:X}')

    if errs:
        return False, 'err ' + ', '.join(errs)
    return True, 'ok'


def scan_after_homing():
    # one error scan over all 12 nodes before the legs extend.
    # any error -> beep like the start-up check and stop here (homing must be redone)
    bad = []
    for n in idl + sidl:
        ok, why = node_check(n, need_closed=True)
        if not ok:
            ok, why = node_check(n, need_closed=True)      # second look, rules out a missed frame
        if not ok:
            bad.append((n, why))
    if not bad:
        print('scan ok: all 12 nodes')
        return
    for n, why in bad:
        print('scan', f'0x{n:03X}', why)
    print('scan failed - fix the drive(s) and restart the program')
    fuc_BUZ_on(0, 0.1, 0.05)
    msg = 'scan ' + ' | '.join(f'0x{n:03X} {why}' for n, why in bad)
    while True:
        send_err(7, msg, every=2.0)                 # RL29: the controller shows the failed scan
        t.sleep(1.0)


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
# roll drives per code leg (RL, RR, FL, FR). KJ 2026-12-01: the four roll motors were remounted turned 180 deg
# about yaw, so the ids moved to the diagonal leg (checked with node_wiggle.py). Was [0x018,0x019,0x020,0x021].
# Diagonal legs share the ccw_list sign (RL/FR cw, RR/FL ccw), so homing and signs stay as they were.
sidl = [0x021,0x020,0x019,0x018]
tgl = 0




start_err = False         # RL29: a failed start-up check was sent to the controller
kill_msg = 0
ci = 0
while ci < len(idl):
    ok, why = node_check(idl[ci])
    if ok:
        ci = ci + 1
    print('stand', f'0x{idl[ci-1 if ok else ci]:03X}', why, '['+str(ci)+'/'+str(len(idl))+']')
    if not ok:
        send_err(6, f'0x{idl[ci]:03X} {why} ({ci}/{len(idl)} ok)', every=2.0)
        start_err = True
    if not ok and kill_msg == 0:
        fuc_BUZ_on(0, 0.1, 0.05)
        kill_msg = 1
print('no er')


kill_msg = 0
ci = 0
while ci < len(sidl):
    ok, why = node_check(sidl[ci])
    if ok:
        ci = ci + 1
    print('stand', f'0x{sidl[ci-1 if ok else ci]:03X}', why, '['+str(ci)+'/'+str(len(sidl))+']')
    if not ok:
        send_err(6, f'roll 0x{sidl[ci]:03X} {why} ({ci}/{len(sidl)} ok)', every=2.0)
        start_err = True
    if not ok and kill_msg == 0:
        fuc_BUZ_on(0, 0.1, 0.05)
        kill_msg = 1
print('no er 2')
if start_err:
    send_err(0, 'actuator check ok')          # replaces the red banner on the controller
#t.sleep(3)

ccw_list =[1,2,5,6,9,10]

fuc_BUZ_off()

#fuc_BUZ_on(1, 0, 0 ,5)
#fuc_BUZ_wait()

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
    # last battery (bus) voltage [V] from bat_low, None before the first read
    return _vb_v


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
    fuc_BUZ_on(1, 0.1, 0.05,3)
    tm = None
    while True:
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


trd(target=uart_thread, daemon=True).start()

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


_btn = {'armed': False, 'n': 0}


def stop_req():
    # True after the button was released once and then held for 3 ticks (60 ms)
    p = GPIO.input(fuc_in) == tgl
    if not _btn['armed']:
        if not p:
            _btn['armed'] = True
        return False
    _btn['n'] = _btn['n'] + 1 if p else 0
    return _btn['n'] >= 3


if RUN_MODE == 'check':
    rl_io.run_check(enc, imu, jmap, last_tgt, get_cmd, cmd_cnt, bat_low, TICK, ver=CTRL_VER)
elif RUN_MODE == 'rl':
    while GPIO.input(fuc_in) == tgl:             # the start press may still be held
        t.sleep(0.02)
    fuc_BUZ_on(1, 0.1, 0.05, 2)
    rl_ctrl.run_rl(policy, enc, imu, jmap, last_tgt, get_cmd, send_pos, damp_all, bat_low, stop_req,
                   TICK, ver=CTRL_VER, send_msg=cq.put, tilt_policy=tilt_policy, send_tel=send_tel, get_vbat=get_vbat,
                   emote_policies=emote_policies)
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
