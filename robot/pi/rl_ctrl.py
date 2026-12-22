"""RL walking loop for Cheondung (runs after homing and stand-up in can_do_rl_f.py).

Sequence:
  1 checks: encoder frames from all 12 nodes, IMU frames, body upright (gravity z < UPRIGHT_GZ)
  2 ramp the joint targets from the stand pose to the policy default pose (q = 0) in RAMP_T
  3 policy loop at 50 Hz: observations -> MLP -> joint targets -> leg-body guard -> code IK clamps -> CAN
  4 stop (button, Ctrl+C, fall, sensor loss, battery low): all drives go to damping mode
    (velocity control, input velocity 0 -> torque = -vel_gain * speed) so the body settles slowly

Commands from the controller: vx = vx/1000 [m/s], vy = vz/1000 [m/s] (+ = left), wz = radians(vr) [rad/s]
(+ = left turn). CMD_MAX caps them for the first trials.
Tilt mode (RL20, controller m = 1, needs the tilt policy file): a second policy holds the body pose
(roll, pitch, yaw over the planted feet, height) from tr / tp / ty [deg] and h [mm] (TILT_SIGN, TILT_MAX).
Walk -> tilt only after the walking command has been zero for SWITCH_TO_TILT_S (the tilt policy starts from a
standing robot); tilt -> walk after the tilt command has ramped back to zero for SWITCH_TO_WALK_S. Both policies
keep their observation history every step (the one not in control sees a zero command and the applied action).
While walking, the new steps are also written every AUTOSAVE_S as rl_log_<start time>_partNNNN.npz (fsync'd), so a
power cut keeps everything but the last <= AUTOSAVE_S; a normal stop writes the full log and deletes the parts.
Join leftover parts on the PC with merge_rl_parts.py.
A log of every step is saved as rl_log_<start time>.npz when the loop ends, with every raw IMU frame (100 Hz,
body frame: imu_acc [m/s^2], imu_gyr [rad/s], imu_ang [deg] and their times imu_*_t) for offline speed / slip
estimates, and the motor currents of the IQ_LOG drives (iq_t, iq_node, iq_set, iq_meas [A], iq_nodes_policy).
RL21: leg odometry (rl_odo.LegOdometry) every step -> log key 'odo' (vx, vy [m/s], base frame, 0.5 s average)
and a telemetry line <O,vx_mm,vy_mm*CS> to the controller every TEL_EVERY steps (send_tel, the controller UART).
RL22: yaw hold (YawHold). While walking without a turn command, the measured yaw rate (gyro about the gravity
axis, minus a bias learned while standing) is integrated into the unintended heading change e_yaw and fed back as
a counter turn command for the walking policy: wz_policy = -K * e_yaw (clamped). A turn command or standing still
resets e_yaw, so the heading at the end of a turn is kept. The log keeps cmd (policy input, with the correction) and yaw
(e_yaw [rad], correction [rad/s], gyro bias [rad/s]).
RL23: emotes (KJ 2026-11-28). One policy per emote (emote_policies: 'bow', 'sit', 'wave'; a missing file = that
button does nothing). The controller field a (0..9, the old jump field) asks for one: a = 2 wave, 3 bow (rising
edge, one-shot), 4 sit (held: sit while a = 4, stand up when it goes back to 0). Walk -> emote only while standing
still in walk mode for SWITCH_TO_EMOTE_S (like the tilt switch); a request waits up to EMOTE_REQ_WAIT for that.
The emote policy sees the training command [one-hot (3), phase, sin(pi phase), cos(pi phase), hold] (EmoteRun,
same timing as emote_mdp.EmoteCommand): EMOTE_IDLE_S of all-zero command (stand) before and after the emote, bow
3.3 s / wave 6.6 s with phase = t / duration, sit with phase = sitting progress (EMOTE_SIT_TIME, the in-place half
sit of the E3 sit policy), hold = 1 at least SIT_MIN_HOLD (the shortest hold in training) and while a = 4. During an
emote the walking command is ignored; every policy keeps its observation history every step. Log keys: mode 2 =
emote, ecmd (the 7 command values).
RL25: RL24 roll slip fix removed again (KJ 2026-11-28): same behaviour as RL23, rl_slip.py is not used.
RL26 (2026-12-01): IMU remounted turned 180 deg about the pitch axis -> rl_io io8 IMU_MOUNT 'flipped'; wave emote E6 11324.
RL27 (2026-12-01): roll motors remounted turned 180 deg about yaw -> sidl = [0x021, 0x020, 0x019, 0x018] in can_do_rl_f.py.
RL28 (2026-12-01): every stop and start refusal is sent to the controller as <E,code,text*CS> (send_tel, 3 times):
  0 normal stop (button / Ctrl+C), 1 battery low, 2 drive fault, 3 sensor data missing, 4 fall, 5 start refused.
RL29: can_do_rl_f.py also sends the start-up actuator check (6, every 2 s while a node fails; 0 'actuator check ok'
  once it passes) and a failed error scan after homing (7, every 2 s until restart).
RL30: the 5 Hz odometry line <O,vx,vy*CS> is replaced by a status line <T,err,bat,vx_mm,vz_mm*CS> (err code as
  above, 0 while running; bat = battery % from get_bat(), -1 until a battery estimate exists; vx forward, vz left
  [mm/s] from the leg odometry). Each stop also sends T with its code and zero speed after the E lines.
RL31: 6th status field vbat_cV = battery (bus) voltage in 0.01 V from get_vbat() (-1 unknown): <T,err,bat,vx,vz,vbat*CS>.
  The voltage is read by bat_low every 10 s.
RL32: 'sensor data missing' names what stopped: 'IMU acc/gyro/euler' (the stale IMU streams) and / or the stale
  encoder nodes with their joint ('0x014 FL_hip'); the same list in a start refusal. Error text up to 80 chars.
RL33 (2026-12-01, KJ: a knee drive died after sprinting): knee heat warning. IQ_LOG 'knee' reads the measured Iq
  of the 4 knee drives (25 Hz each); HeatWatch keeps a first-order I^2 estimate per drive (HEAT_TAU) and warns
  the controller with <E,8,...> (HEAT_I_WARN) / <E,9,...> (HEAT_I_HIGH), resent every HEAT_RESEND_S while above;
  warnings only, the robot keeps walking. 7th status field heat = hottest drive in % of HEAT_I_HIGH^2 (-1 unknown),
  log key 'heat'. The thresholds are first guesses (no temperature sensor readable over CAN in firmware 0.5.1):
  tune them on the robot.
RL48 (2026-12-14, KJ: the log must survive a sudden power-off, saved every 5 s for certain): AUTOSAVE_S 20 -> 5;
  every log file write also flushes its folder entry (a renamed file is only on the card once the folder is);
  part files named _partNNNN (4 digits: 5 s parts pass 999 after 83 min); log names never reuse a name that has
  files (no battery clock: after a power cut the same start time can come again and would overwrite the parts);
  chirp and hold modes write part files too and their final file is flushed like the walking log.
RL49 (2026-12-14, KJ: FR roll motor burnt while standing / sitting; watch the phase current of every motor and warn
  the controller when it stays high, told apart from the load of walking / running): IQ_LOG 'all' polls all 12
  drives round robin (IQ_PER_TICK, 8.3 Hz each, same bus load as 'knee'). HeatWatch keeps two estimates per drive:
  heat (Iq^2 over HEAT_TAU, codes 8 / 9, thresholds per joint type) and stall (Iq^2 over STALL_TAU counted only
  while the joint's average |speed| is below STALL_V, code 10 <E,10,stall 0x018 FR_roll 5.6 A not moving (..%)>).
  Status line gets an 8th field stall %, log key 'stall'. Warnings only: the robot keeps doing what it does.
RL50 (2026-12-14, KJ: also warn on how long command and measured angle stay apart while idle): GapWatch, code 11
  <E,11,gap 0x018 FR_roll 13.7 deg for 24 s> when a joint that stands still keeps |target - measured| above
  GAP_DEG for GAP_S; log key 'gap' = longest held time [s]. Independent of the current readings. Warning only.
RL51 (2026-12-14): gap timer capped at GAP_S + GAP_CAP so the warning ends 2.5 s after the joint is free (RL50
  kept warning for half the held time: 4 min after a 500 s hold). The shown time still counts from the gap's start.
RL52 (2026-12-18, KJ: fix the control-loop pauses): the old robot logs show the longest 20 ms step growing with the
  run length (about 26 ms per minute of run: ~60 ms in 2 min runs, ~290 ms at 11 min, 1.0-1.3 s at 36-45 min) and
  a 30-60 ms step at every part save. Cause: the log was a Python list of per-step lists (1000 new list objects a
  second, never freed), so every full garbage collection walked all of them, and the part saver converted its
  slice with one long np.asarray call that kept the interpreter lock. Now: (1) LogCol keeps each log column in
  float32 numpy blocks (same file contents); (2) gc_quiet() before each control loop: collect once, freeze what
  exists, no automatic full collections during the run (young collections stay on); (3) log key 'gc' = longest
  garbage collection [ms] since the previous step, to check on the robot.
RL53 (2026-12-20, KJ: what only warns and does not stop the robot is W, not E): the warnings leave as <W,n,text*CS>
  (warn_line), numbered from 1: W1 heat warning (was E8), W2 heat high (E9), W3 stall load (E10), W4 position gap
  (E11), W5 homing refused because the robot is not stopped (was E5). E0 .. E7 stay: stops and refused starts. Older
  entries above that write codes 8 .. 11 describe the lines up to RL52. A warning never touches the err field of the
  status line. Controller page v59 reads both forms.
RL54 (2026-12-20, KJ: after a start refused for the tilt go straight to RL on the new spot, no new homing): run_rl
  returns REFUSED_TILT then; can_do_rl_f.py waits for the start button / the controller start (a = 7) and calls it
  again, all start checks from the beginning. Every other end of run_rl returns None (stopped state, as before).
  Codes (KJ: the refused start is split in two, the numbers behind it move up by one): 5 start refused for the tilt,
  6 start refused because IMU / encoder frames are missing, 7 start-up check (was 6), 8 scan after homing (was 7).
  The phase line carries the numbering for the controller page: <P,n,2*CS> (no 3rd field = the numbers up to RL53).
  E7 / E8 now name every failing part, one line each ("2/3 roll 0x019 err axis 0x40 motor 0x8"), and so do E2 / E3
  and the refused starts: 'drive fault 1/2 0x013 axis 0x40 motor state 1', 'sensor data missing 2/5 0x014 FL_hip',
  'refused: no frames 1/1 IMU acc/gyro/euler'. After a stop the drives are damped first; then (LATE_S later, for
  parts that failed a moment after the first one) the list is completed and sent, the whole list ERR_REPEAT times.
  Also in RL54 (2026-12-21, KJ: the roll motors go back to their old mounting): sidl = [0x018, 0x019, 0x020, 0x021] in
  can_do_rl_f.py again (RL 0x018, RR 0x019, FL 0x020, FR 0x021), the RL27 swap is undone. Joint names in the warning lines
  come from the map, so "0x018 FR_roll" of RL27 .. RL53 reads "0x018 RL_roll" now.
RL62 (2026-12-22, KJ: stopped by itself while walking): the stop reason names its source, 'stopped: body button' or
  'stopped: controller'; the body button must read pressed for 0.2 s without a break (was 60 ms); its input has the
  Pi's pull-up on; log key 'btn' = seconds the button line has read pressed so far (0 = not pressed).
RL63 (2026-12-22, KJ: the robot jumped a bit at the start): the first policy targets are up to ~47 deg away from the held
  pose, so the targets are faded in over BLEND_T: sent = e * policy target (the held pose is q = 0), e = 0 -> 1. The policy
  itself (observations, last action, log key 'a') is unchanged; log key 'tgt' is what was sent. New warning W6 comes from
  can_do_rl_f.py: a homing result that differs from the previous homing of the same power-on (hip belt skipped).
RL64 (2026-12-23, KJ): battery gauge (rl_bat_ina228.py, INA238 on the battery line). Log key 'bat' = [battery V, total
  current A (40 ms averages, discharge positive), used mAh since the program start, charge %], NaN without the sensor.
  The status line's charge field is filled; the phase line of can_do_rl_f.py carries charge and minutes left as well:
  <P,n,2,bat,min*CS> (-1 unknown). 0 % = 20.5 V. The low-battery stop is unchanged (drives' voltage below 20.0 V).
"""

import gc
import glob
import math as m
import os
import threading
import time as t

import numpy as np

import leg_body_guard
import rl_io
import rl_odo

RAMP_T = 1.5                    # s, stand pose -> q = 0
HOLD_T = 0.5                    # s, hold q = 0 before the policy starts
BLEND_T = 0.5                   # s, RL63: fade from the held pose into the policy targets at the start (0 = off)
REFUSED_TILT = 'tilt'           # run_rl result: start refused because of the tilt only (RL54)
UPRIGHT_GZ = -0.9               # start only when gravity z is below this (tilt < ~25 deg)
FALL_GZ = -0.5                  # stop when gravity z rises above this (tilt > 60 deg)
STALE_S = 0.1                   # encoder / IMU data older than this is missing
STALE_TICKS = 3                 # consecutive ticks with missing data before the stop
CMD_MAX = (1.0, 0.6, 1.6)       # caps: vx [m/s], vy [m/s], wz [rad/s] (training: 1.0..1.5, 0.6, 1.6)
# Command gain before the caps. The robot reached ~75 % of the commanded forward / backward speed (IMU and leg
# odometry, rl_log_20261123_205249 / 210727; sim 97 %), so vx is scaled up to test whether the shortfall is a
# constant ratio. The log keeps both: cmd (policy input) and cmd_raw (controller, after the dead band).
CMD_SCALE = (1.3, 1.0, 1.0)
CMD_ACC = (1.0, 1.0, 2.0)       # command slew while speeding up [m/s^2, m/s^2, rad/s^2]
CMD_DEC = (3.0, 3.0, 4.0)       # command slew while slowing down (toward 0 or reversing)
CMD_DEAD = 0.03                 # dead band on each command after scaling
PRINT_S = 1.0                   # status print period [s]
LOG = True
AUTOSAVE_S = 5.0                # write the new log steps to a part file this often (power-cut safety; RL48: was 20)
# Motor current logging with Get_Iq requests (cmd 0x014, one remote frame + one answer per read) on can1
# (250 kbit/s, ~70 % busy with position commands, encoder frames and heartbeats):
#   'off'
#   'hip'  : the 4 hip (thigh) drives every second tick (25 Hz each, +200 frames/s, bus ~78 %)
#   'FL' / 'FR' / 'RL' / 'RR' : roll, hip and knee drive of one leg every second tick (25 Hz each, +150 frames/s)
#   'knee' : the 4 knee drives every second tick (25 Hz each, +200 frames/s)
#   'all'  : all 12 drives, IQ_PER_TICK requests per tick round robin (8.3 Hz each, +200 frames/s like 'knee')
# The polled drives feed the current watch (heat + stall warnings, RL49); 'all' is needed to watch every motor.
IQ_LOG = 'all'
IQ_EVERY = 2                    # ticks between requests
# tilt mode: controller -> tilt policy command (roll, pitch, yaw [rad], height [m]); training frame: roll + = right
# side down, pitch + = nose down, yaw + = body turned left over the feet, height + = up. Controller: pad left
# (tr +) = lean left, pad up (tp +) = head up, yaw slider right (ty +) = turn right, height slider up = up.
TILT_SIGN = (-1.0, -1.0, -1.0, 1.0)
TILT_MAX = (m.radians(20.0), m.radians(14.0), m.radians(21.0), 0.030)    # training ranges
TILT_RATE = (TILT_MAX[0] / 0.125, TILT_MAX[1] / 0.125, TILT_MAX[2] / 0.3, TILT_MAX[3] / 0.3)  # per s (training)
SWITCH_TO_TILT_S = 1.0          # walking command zero this long (= the 50-step history) before the tilt policy
SWITCH_TO_WALK_S = 0.5          # tilt command back at zero this long before the walking policy
TEL_EVERY = 10                  # steps between telemetry lines to the controller (5 Hz)
ERR_REPEAT = 3                  # each error line is sent this often (BLE notify may drop one)
LATE_S = 0.15                   # s after the damping command before the list of failed parts is completed (RL54)
ERR_TEXT_MAX = 80               # characters of the reason text in an error line (RL32: 48 -> 80)


def err_line(code, text, kind='E'):
    """Error line to the controller: <E,code,text*CS>, same XOR checksum as the telemetry and command lines.
    The text is reduced to printable ASCII without the frame characters , * < >. kind 'W' = warning line."""
    txt = ''.join(ch if 32 <= ord(ch) < 127 and ch not in ',*<>' else ' ' for ch in str(text))[:ERR_TEXT_MAX]
    body = f'{kind},{int(code)},{txt}'
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f'<{body}*{c:02X}\n'


def warn_line(code, text):
    """Warning line <W,code,text*CS> (RL53): the robot keeps doing what it does."""
    return err_line(code, text, 'W')


BAT_UNKNOWN = -1                # battery field of the status line until the robot has a battery estimate


def status_line(err, bat, vx, vz, vbat=None, heat=None, stall=None):
    """Status line to the controller: <T,err,bat,vx_mm,vz_mm,vbat_cV,heat,stall*CS> (RL30, vbat RL31, heat RL33,
    stall RL49). bat [%] None -> BAT_UNKNOWN; vbat [V] None -> -1; heat / stall [% of the worst drive's own
    level] None or < 0 -> -1."""
    b = BAT_UNKNOWN if bat is None else int(round(max(0.0, min(100.0, bat))))
    vb = -1 if vbat is None else int(round(vbat * 100))
    hp = -1 if heat is None or heat < 0 else int(round(min(999.0, heat)))
    sp = -1 if stall is None or stall < 0 else int(round(min(999.0, stall)))
    body = f'T,{int(err)},{b},{int(round(vx * 1000))},{int(round(vz * 1000))},{vb},{hp},{sp}'
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f'<{body}*{c:02X}\n'


IMU_STREAM = {0x33: 'acc', 0x34: 'gyro', 0x35: 'euler'}


def missing_list(enc, imu, jmap, age=STALE_S):
    """Stale sensors as a list of (part, text): ('IMU', 'IMU acc/gyro/euler') with the stale streams and
    (node, '0x014 FL_hip') for every stale encoder node (RL54: never summarized). Empty when everything is fresh."""
    now = t.monotonic()
    out = []
    try:
        with imu.lock:
            gone = [IMU_STREAM.get(k, f'0x{k:02X}') for k, x in sorted(imu.tk.items()) if now - x >= age]
    except AttributeError:
        gone = [] if imu.ok(age) else ['?']
    if gone:
        out.append(('IMU', 'IMU ' + '/'.join(gone)))
    _, _, ts, _ = enc.snapshot()
    name = {n: rl_io.JOINT_NAMES[i] for i, n in enumerate(jmap.node)}
    return out + [(n, f'0x{n:03X} {name.get(n, "?")}') for n in enc.nodes if now - ts[n] > age]


def missing_sensors(enc, imu, jmap, age=STALE_S):
    """missing_list as one text (terminal prints)."""
    return ' '.join(x for _, x in missing_list(enc, imu, jmap, age))


def fault_list(enc):
    """Drive faults as a list of (part, text): ('0x013', '0x013 axis 0x40 motor state 1')."""
    return [(f.split(':')[0], f.replace(': ', ' ', 1)) for f in enc.drive_faults()]


def err_code(reason):
    """Stop reason text -> error code for the controller."""
    for key, code in (('battery', 1), ('drive fault', 2), ('sensor', 3), ('fall', 4),
                      ('refused: no frames', 6), ('refused', 5)):
        if reason.startswith(key) or key in reason:
            return code
    return 0


def report(send_tel, reason, vbat=None, items=()):
    """Send the stop reason to the controller (no-op without a telemetry path). Never raises.
    items: texts of the failed parts -> one line 'reason k/N text' per part (RL54)."""
    if send_tel is None:
        return
    try:
        code = err_code(reason)
        texts = [f'{reason} {k}/{len(items)} {x}' for k, x in enumerate(items, 1)] or [reason]
        for _ in range(ERR_REPEAT):
            for x in texts:
                send_tel(err_line(code, x))
                t.sleep(0.05)
        send_tel(status_line(code, None, 0.0, 0.0, vbat))
    except Exception:  # noqa: BLE001
        pass
# yaw hold (RL22): counter turn command from the unintended heading change while walking
YAW_HOLD = True
YAW_K = 1.5                     # correction [rad/s] per rad of heading error (time constant ~0.7 s)
YAW_CORR_MAX = 0.5              # correction limit [rad/s] (policy trained to +-1.6)
YAW_E_MAX = m.radians(20.0)     # heading error clamp [rad] (no wind-up after long blocked turns)
YAW_BIAS_WAIT = 1.0             # standing this long before the gyro bias is learned [s]
YAW_BIAS_TAU = 3.0              # gyro bias low-pass time constant while standing [s]
YAW_BIAS_MAX = m.radians(1.0)   # bias clamp [rad/s] (a robot turned by hand while standing must not teach a drift)
YAW_TURN_DEAD = 0.05            # |wz command| above this = intended turn: no hold, the heading at release is kept
# emotes (RL23)
EMOTE_OF_A = {2: 'wave', 3: 'bow', 4: 'sit'}    # controller field a -> emote
EMOTE_ID = {'wave': 0, 'bow': 1, 'sit': 2}       # one-hot slot (emote_mdp WAVE, BOW, SIT)
EMOTE_T = {'wave': 6.6, 'bow': 3.3}              # one-shot durations [s] (emote_mdp WAVE_TL, BOW_TL)
EMOTE_SIT_TIME = 1.5            # sit down / stand up [s]: E3 in-place half sit (emote_mdp SIT_TL_INPLACE)
SIT_MIN_HOLD = 3.5              # s, shortest hold in training (sit_hold_range 3.5..10 s)
EMOTE_IDLE_S = 0.5              # s of all-zero command before and after an emote (training idle 0.5..2.5 s)
SWITCH_TO_EMOTE_S = 1.0         # walking command zero this long before the emote policy takes over
EMOTE_REQ_WAIT = 2.0            # s, a request waits this long for the robot to stand still


# ---- log storage and garbage collection (RL52)
LOG_BLOCK = 3000                # steps per log block (1 min at 50 Hz)
GC_FULL_EVERY = 1000000         # young collections between two automatic full ones (= none during a run)


class LogCol:
    """One log column kept in float32 numpy blocks instead of a Python list of per-step lists.

    Supports what the loops and the savers use: append(value), len(), col[a:b] (a new array), np.asarray(col).
    A value that does not fit is stored as NaN and counted: a log write must never stop the control loop."""

    __slots__ = ('blocks', 'n', 'shape', 'bad')

    def __init__(self):
        self.blocks, self.n, self.shape, self.bad = [], 0, None, 0

    def append(self, v):
        i = self.n % LOG_BLOCK
        try:
            if i == 0:
                if self.shape is None:
                    self.shape = np.shape(v)
                self.blocks.append(np.empty((LOG_BLOCK,) + self.shape, np.float32))
            self.blocks[-1][i] = v
        except Exception as e:  # noqa: BLE001
            if self.shape is None:
                self.shape = ()
            if len(self.blocks) * LOG_BLOCK <= self.n:
                self.blocks.append(np.empty((LOG_BLOCK,) + self.shape, np.float32))
            self.blocks[-1][i] = np.nan
            self.bad += 1
            if self.bad == 1:
                print('log value dropped (stored as NaN):', e)
        self.n += 1

    def __len__(self):
        return self.n

    def __getitem__(self, s):
        if not isinstance(s, slice):
            i = s + self.n if s < 0 else s
            if not 0 <= i < self.n:
                raise IndexError(s)
            return self.blocks[i // LOG_BLOCK][i % LOG_BLOCK]
        a, b, step = s.indices(self.n)
        if step != 1:
            raise ValueError('LogCol slices need step 1')
        out = np.empty((max(b - a, 0),) + (self.shape or ()), np.float32)
        i = a
        while i < b:
            k, j = divmod(i, LOG_BLOCK)
            cnt = min(LOG_BLOCK - j, b - i)
            out[i - a:i - a + cnt] = self.blocks[k][j:j + cnt]
            i += cnt
        return out

    def __array__(self, dtype=None, copy=None):
        a = self[0:self.n]
        return a if dtype is None else a.astype(dtype, copy=False)


def new_log(keys):
    return {k: LogCol() for k in keys}


_gc_state = {'t': 0.0, 'max': 0.0}


RUN_INFO = {'t0': None, 'log': ''}      # RL61: monotonic time of t = 0 and the name of the newest walking log (for the Jetson)


def _gc_watch(phase, info):
    if phase == 'start':
        _gc_state['t'] = t.perf_counter()
    else:
        d = (t.perf_counter() - _gc_state['t']) * 1000.0
        if d > _gc_state['max']:
            _gc_state['max'] = d


def gc_quiet():
    """Call once right before a control loop starts (takes 0.1-0.3 s on the Pi; the drives hold their targets).

    Everything alive now (modules, policy weights, tables) is moved out of the collector's sight, and automatic
    FULL collections are switched off for the run: their time grows with everything the process has allocated
    and stopped the loop for up to 1.3 s in the logs before RL52. Young collections (new objects only, well
    below 1 ms here) stay on, so short-lived reference cycles are still freed."""
    if _gc_watch not in gc.callbacks:
        gc.callbacks.append(_gc_watch)
    gc.collect()
    gc.freeze()
    th = gc.get_threshold()
    gc.set_threshold(th[0], th[1], GC_FULL_EVERY)
    _gc_state['max'] = 0.0


def gc_take():
    """Longest garbage collection [ms] since the previous call."""
    v = _gc_state['max']
    _gc_state['max'] = 0.0
    return v


def _write_npz(name, arrays):
    """Write an .npz through a temporary file, flushed to the SD card (survives a power cut once returned)."""
    tmp = name + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, name)
    _fsync_dir(name)


def _fsync_dir(name):
    """Flush the folder entry of a file: after a rename the new name is only safe once the folder is on the card."""
    try:
        fd = os.open(os.path.dirname(os.path.abspath(name)), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        print('folder flush failed:', name, e)


def _log_base(prefix):
    """Log base name from the clock, e.g. rl_log_20261214_001500. The Pi has no battery clock: after a power cut
    the same time can come again, so a name that already has files (full log or parts) gets _r2, _r3, ..."""
    stamp = t.strftime(prefix + '_%Y%m%d_%H%M%S')
    base, k = stamp, 1
    while glob.glob(base + '.npz') or glob.glob(base + '_part*'):
        k += 1
        base = f'{stamp}_r{k}'
    return base


class PartSaver:
    """Power-cut safety for the chirp and hold logs: every AUTOSAVE_S the new steps (with the new IMU frames and
    current answers) go to <base>_partNNNN.npz in a thread. tick() costs a slice copy; a part is skipped while the
    previous one is still being written (its steps go into the next part)."""

    def __init__(self, base, enc, imu, iq_on, extra, t0):
        self.base, self.enc, self.imu, self.iq_on, self.extra, self.t0 = base, enc, imu, iq_on, extra, t0
        self.parts = []
        self.n = self.imu_i = self.iq_i = 0
        self.t_save = t0
        self.th = None

    def tick(self, now, log):
        if now - self.t_save < AUTOSAVE_S or (self.th is not None and self.th.is_alive()):
            return
        n = len(log['t'])
        chunk = {k: v[self.n:n] for k, v in log.items()}
        imu_rec, self.imu_i = self.imu.rec_slice(self.imu_i)
        iq_rec, self.iq_i = self.enc.iq_slice(self.iq_i) if self.iq_on else ([], self.iq_i)
        name = f'{self.base}_part{len(self.parts):04d}.npz'
        self.parts.append(name)
        self.th = threading.Thread(target=_save_part, daemon=True,
                                   args=(name, chunk, imu_rec, iq_rec, self.extra, self.t0))
        self.th.start()
        self.n, self.t_save = n, now

    def write_full(self, name, arrays):
        """Final log: wait for a running part, write the full file (flushed), then delete the parts."""
        if self.th is not None:
            self.th.join(timeout=3.0)
        try:
            _write_npz(name, arrays)
        except Exception as e:  # noqa: BLE001
            print('log save failed:', name, e, '- part files kept:', len(self.parts))
            return False
        for p in self.parts:
            try:
                os.remove(p)
            except OSError:
                pass
        return True


def _save_part(name, chunk, imu_rec, iq_rec, extra, t0):
    try:
        arrays = {k: np.asarray(v, np.float32) for k, v in chunk.items()}
        arrays.update(rl_io.imu_rec_arrays(imu_rec, t0))
        arrays.update(rl_io.iq_rec_arrays(iq_rec, t0))
        arrays.update(extra)
        _write_npz(name, arrays)
    except Exception as e:  # noqa: BLE001 - a failed part must never stop the walking loop
        print('part save failed:', name, e)


def _cmd_from(c, prev, tick):
    if c['m'] != 0:
        raw = (0.0, 0.0, 0.0)
    else:
        raw = (c['vx'] / 1000.0, c['vz'] / 1000.0, m.radians(c['vr']))
    out = []
    for k in range(3):
        v = max(-CMD_MAX[k], min(CMD_MAX[k], raw[k] * CMD_SCALE[k]))
        if abs(v) < CMD_DEAD:
            v = 0.0
        slowing = abs(v) < abs(prev[k]) or v * prev[k] < 0.0
        step = (CMD_DEC[k] if slowing else CMD_ACC[k]) * tick
        out.append(prev[k] + max(-step, min(step, v - prev[k])))
    return out


def _tilt_from(c, prev, tick):
    """Tilt policy command from the controller (zero outside tilt mode), slewed at the training rates."""
    if c['m'] == 1:
        raw = (m.radians(c['tr']), m.radians(c['tp']), m.radians(c['ty']), c['h'] / 1000.0)  # h [mm] after parse_line
    else:
        raw = (0.0, 0.0, 0.0, 0.0)
    out = []
    for k in range(4):
        v = max(-TILT_MAX[k], min(TILT_MAX[k], TILT_SIGN[k] * raw[k]))
        step = TILT_RATE[k] * tick
        out.append(prev[k] + max(-step, min(step, v - prev[k])))
    return out


def blend_in(tgt, tick_n, tick):
    """RL63: targets of the first BLEND_T seconds, faded in from the held pose q = 0 (cosine); after that unchanged."""
    n = int(round(BLEND_T / tick))
    if tick_n >= n:
        return tgt
    e = 0.5 - 0.5 * m.cos(m.pi * (tick_n + 1) / n)
    return [e * float(x) for x in tgt]


def _send_q(jmap, send, q):
    tg, clamped = jmap.joint_to_motor(q)
    for node, turn in tg:
        send(node, turn)
    return clamped


def _iq_nodes(jmap):
    nodes = list(jmap.node)                         # policy order: FL, FR, RL, RR x (roll, hip, knee)
    if IQ_LOG == 'hip':
        return nodes[1::3]
    if IQ_LOG == 'knee':
        return nodes[2::3]
    if IQ_LOG == 'all':
        return nodes
    legs = ('FL', 'FR', 'RL', 'RR')
    if IQ_LOG in legs:
        k = legs.index(IQ_LOG)
        return nodes[3 * k:3 * k + 3]
    return []


def _iq_probe(enc, send_msg, node, wait=0.1):
    c0 = enc.iq_cnt[node]
    send_msg(rl_io.iq_request(node))
    dl = t.monotonic() + wait
    while t.monotonic() < dl:
        if enc.iq_cnt[node] > c0:
            return True
        t.sleep(0.005)
    return False


# motor current watch on all 12 drives (RL33: knees only -> RL49), warnings to the controller only. Two estimates
# per drive from the measured Iq (phase current amplitude):
#   heat  : first-order average of Iq^2 over HEAT_TAU. Load that builds up while walking / running -> W1 / W2.
#   stall : the same average over STALL_TAU, but only the current that flows while the joint stands still counts
#           (average |joint speed| below STALL_V). A motor that pushes without moving heats the same windings all
#           the time and nothing in the gait relieves it -> W3. Walking and running keep every joint moving,
#           so their current never reaches this estimate, however high it is.
# All thresholds are first guesses (motor ratings unknown; FR roll burnt on 2026-12-12 at an estimated 5-6 A
# held for minutes without motion): tune them from the first logs with all 12 currents. Roll values chosen with
# the logs of 12-11 (two normal runs: no warning) and the failure run (stall warning 12 min before the collapse),
# using roll currents ESTIMATED from the position error (v117/rl49_replay.py).
HEAT_TAU = 60.0                 # s, heating time constant of a drive (board + motor, first guess)
HEAT_I_WARN = {'roll': 6.0, 'hip': 10.0, 'knee': 10.0}     # A rms over ~HEAT_TAU -> W1
HEAT_I_HIGH = {'roll': 8.0, 'hip': 13.0, 'knee': 13.0}     # A rms -> W2; heat % = estimate / high^2
HEAT_HYST = 0.85                # a level clears below this fraction of its threshold
HEAT_RESEND_S = 10.0            # warning line resent this often while the level holds
HEAT_IQ_MAX_AGE = 0.5           # s, an older Iq answer is not used
STALL_TAU = 15.0                # s: a step to 1.5 x the threshold warns after ~9 s, 1.2 x after ~18 s
STALL_I = {'roll': 4.5, 'hip': 6.0, 'knee': 6.0}           # A rms while not moving -> W3; stall % = est / this^2
STALL_V = 0.3                   # rad/s (joint side): average |speed| below this = the joint stands still
STALL_V_TAU = 0.5               # s, averaging of |joint speed| for that test (a gait reversal is not "still")
IQ_PER_TICK = 2                 # IQ_LOG 'all': Get_Iq requests per tick, round robin (12 drives -> 8.3 Hz each)


class HeatWatch:
    """Current watch of the polled drives: heat (load over time) and stall (current while not moving) per drive.
    check(enc, speed, send_tel) -> (heat %, stall %) of the worst drive, each relative to its own threshold."""

    def __init__(self, nodes, names):
        self.nodes = list(nodes)
        self.names = names
        self.kind = {n: str(names.get(n, 'x_knee')).split('_')[-1] for n in self.nodes}
        self.h = {n: 0.0 for n in self.nodes}       # heat estimate [A^2]
        self.s = {n: 0.0 for n in self.nodes}       # stall estimate [A^2]
        self.t_last = None
        self.level = 0
        self.t_sent = -1e9
        self.stall_on = False
        self.t_stall_sent = -1e9
        self.pct = -1.0
        self.stall_pct = -1.0

    def update(self, enc, speed=None):
        """speed: {node: average |joint speed| [rad/s]} (None = unknown: nothing counts as stall)."""
        now = t.monotonic()
        dt = 0.0 if self.t_last is None else now - self.t_last
        self.t_last = now
        kh = min(1.0, dt / HEAT_TAU)
        ks = min(1.0, dt / STALL_TAU)
        seen = False
        for n in self.nodes:
            v = enc.iq.get(n)
            if v is None or now - v[2] > HEAT_IQ_MAX_AGE:
                continue
            seen = True
            i2 = v[1] * v[1]
            self.h[n] += (i2 - self.h[n]) * kh
            still = speed is not None and speed.get(n, 1e9) < STALL_V
            self.s[n] += ((i2 if still else 0.0) - self.s[n]) * ks
        if not self.nodes:
            return
        if seen or self.pct >= 0:
            self.pct = max(100.0 * self.h[n] / HEAT_I_HIGH[self.kind[n]] ** 2 for n in self.nodes)
            self.stall_pct = max(100.0 * self.s[n] / STALL_I[self.kind[n]] ** 2 for n in self.nodes)

    def _send(self, code, txt, send_tel):
        if send_tel is None:
            return
        try:
            line = warn_line(code, txt)
            for _ in range(ERR_REPEAT):
                send_tel(line)
        except Exception:  # noqa: BLE001
            pass

    def check(self, enc, speed, send_tel):
        """Update and send warnings on a level rise or every HEAT_RESEND_S while warned."""
        self.update(enc, speed)
        if not self.nodes:
            return -1.0, -1.0
        now = t.monotonic()
        # heat: the drive closest to its own high level
        n = max(self.nodes, key=lambda x: self.h[x] / HEAT_I_HIGH[self.kind[x]] ** 2)
        i_rms, warn, high = m.sqrt(self.h[n]), HEAT_I_WARN[self.kind[n]], HEAT_I_HIGH[self.kind[n]]
        lvl = self.level
        if i_rms >= high:
            lvl = 2
        elif i_rms >= warn:
            lvl = max(1, lvl if i_rms >= HEAT_HYST * high else 1)
        elif i_rms < HEAT_HYST * warn:
            lvl = 0
        if lvl > 0 and (lvl > self.level or now - self.t_sent >= HEAT_RESEND_S):
            txt = f'heat 0x{n:03X} {self.names.get(n, "?")} {i_rms:.1f} A rms ({self.pct:.0f}%)'
            print(('HEAT HIGH: ' if lvl == 2 else 'heat warning: ') + txt)
            self._send(lvl, txt, send_tel)
            self.t_sent = now
        self.level = lvl
        # stall: the drive closest to its own stall level
        n = max(self.nodes, key=lambda x: self.s[x] / STALL_I[self.kind[x]] ** 2)
        i_st, lim = m.sqrt(self.s[n]), STALL_I[self.kind[n]]
        on = i_st >= lim or (self.stall_on and i_st >= HEAT_HYST * lim)
        if on and (not self.stall_on or now - self.t_stall_sent >= HEAT_RESEND_S):
            txt = f'stall 0x{n:03X} {self.names.get(n, "?")} {i_st:.1f} A not moving ({self.stall_pct:.0f}%)'
            print('STALL LOAD: ' + txt)
            self._send(3, txt, send_tel)
            self.t_stall_sent = now
        self.stall_on = on
        return self.pct, self.stall_pct


# position gap watch (RL50, KJ: warn when command and measured angle stay apart while the robot idles): a joint
# that stands still (same test as the stall estimate) with |target - measured| above GAP_DEG keeps a timer running;
# after GAP_S the controller gets <W,4,gap 0x018 FR_roll 13.7 deg for 24 s>, resent every HEAT_RESEND_S with the
# growing time. Needs no current reading, so it also works when a drive's Iq answers are missing. Warning only.
# Levels from the logs (largest gap held for 20 s while still): roll <= 3.5 deg in the normal runs of 12-11,
# 8-22 deg in the failure run of 12-12; hip <= 6.8 (failure 8.3); knee up to 23.5 in a normal run (the knees
# carry the weight and their gap includes linkage play), so the knee level only catches a gross miss.
GAP_DEG = {'roll': 6.0, 'hip': 12.0, 'knee': 30.0}
GAP_S = 20.0                    # s the gap has to be held before the first warning
GAP_DECAY = 2.0                 # the timer runs down this many times faster than it runs up (short dips do not reset)
GAP_CAP = 5.0                   # s the timer may run past GAP_S (RL51): after a long hold the warning still ends
                                # GAP_CAP / GAP_DECAY = 2.5 s after the joint is free; the shown time keeps counting


class GapWatch:
    """check() at the telemetry rate -> longest held gap time [s] over the joints (policy order)."""

    def __init__(self, names, nodes):
        self.names = list(names)
        self.nodes = list(nodes)
        self.lim = [m.radians(GAP_DEG[str(n).split('_')[-1]]) for n in self.names]
        self.over = [0.0] * len(self.names)         # timer [s], capped at GAP_S + GAP_CAP
        self.t0 = [None] * len(self.names)          # when the present gap began (timer left 0), for the shown time
        self.t_sent = -1e9
        self.on = False

    def check(self, q, tgt, spd, dt, send_tel):
        now = t.monotonic()
        worst, gap_w, held = 0, 0.0, 0.0
        for i in range(len(self.over)):
            gap = abs(tgt[i] - q[i])
            if spd[i] < STALL_V and gap >= self.lim[i]:
                if self.t0[i] is None:
                    self.t0[i] = now - dt
                self.over[i] = min(GAP_S + GAP_CAP, self.over[i] + dt)
            else:
                self.over[i] = max(0.0, self.over[i] - GAP_DECAY * dt)
                if self.over[i] <= 0.0:
                    self.t0[i] = None
            h = 0.0 if self.t0[i] is None or self.over[i] < GAP_S else now - self.t0[i]
            if i == 0 or (self.over[i], h) > (self.over[worst], held):
                worst, gap_w, held = i, gap, h
        on = self.over[worst] >= GAP_S
        if not on:
            held = self.over[worst]
        if on and gap_w >= self.lim[worst] and (not self.on or now - self.t_sent >= HEAT_RESEND_S):
            txt = (f'gap 0x{self.nodes[worst]:03X} {self.names[worst]} {m.degrees(gap_w):.1f} deg '
                   f'for {held:.0f} s')
            print('POSITION GAP: ' + txt)
            if send_tel is not None:
                try:
                    line = warn_line(4, txt)
                    for _ in range(ERR_REPEAT):
                        send_tel(line)
                except Exception:  # noqa: BLE001
                    pass
            self.t_sent = now
        self.on = on
        return held


class YawHold:
    """Heading hold for the walking policy: update(cmd, w, g) -> wz correction [rad/s] added to the turn command.

    yaw rate r = -(w . g) / |g| (gyro about the gravity axis); while walking without a turn command
    e += (r - bias) * dt and correction = clip(-YAW_K * e, +-YAW_CORR_MAX). The policy follows the correction as a
    turn command, so e decays with the time constant 1 / YAW_K. A turn command (|wz| > YAW_TURN_DEAD) or standing
    still resets e (the new heading is kept); standing still also learns the gyro bias."""

    def __init__(self, tick):
        self.dt = tick
        self.e = self.corr = self.bias = 0.0
        self.t_still = 0.0

    def reset(self):
        self.e = self.corr = 0.0

    def update(self, cmd, w, g):
        gn = m.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) or 1.0
        r = -(w[0] * g[0] + w[1] * g[1] + w[2] * g[2]) / gn
        if max(abs(x) for x in cmd) < 1e-3:
            self.t_still += self.dt
            if self.t_still >= YAW_BIAS_WAIT:
                self.bias += (r - self.bias) * self.dt / YAW_BIAS_TAU
                self.bias = max(-YAW_BIAS_MAX, min(YAW_BIAS_MAX, self.bias))
            self.e = self.corr = 0.0
            return 0.0
        self.t_still = 0.0
        if abs(cmd[2]) > YAW_TURN_DEAD:
            self.e = self.corr = 0.0
            return 0.0
        self.e = max(-YAW_E_MAX, min(YAW_E_MAX, self.e + (r - self.bias) * self.dt))
        self.corr = max(-YAW_CORR_MAX, min(YAW_CORR_MAX, -YAW_K * self.e))
        return self.corr


class EmoteRun:
    """Command for one emote, same rules as emote_mdp.EmoteCommand. update(a) once per tick -> 7 values;
    stage 'pre' / 'run' / 'post' / 'done' (pre and post = standing, all-zero command)."""

    def __init__(self, name, tick):
        self.name = name
        self.dt = tick
        self.stage = 'pre'
        self.t = 0.0
        self.phase = 0.0
        self.hold = 1.0 if name == 'sit' else 0.0

    def update(self, a):
        z = [0.0] * 7
        self.t += self.dt
        if self.stage == 'pre':
            if self.t >= EMOTE_IDLE_S:
                self.stage, self.t = 'run', 0.0
            else:
                return z
        if self.stage == 'run':
            if self.name == 'sit':
                if self.hold > 0.0 and self.t >= SIT_MIN_HOLD and a != 4:
                    self.hold = 0.0
                d = self.dt / EMOTE_SIT_TIME
                self.phase = min(1.0, max(0.0, self.phase + (d if self.hold > 0.0 else -d)))
                if self.hold <= 0.0 and self.phase <= 0.0 and self.t > EMOTE_SIT_TIME:
                    self.stage, self.t = 'post', 0.0
            else:
                self.phase = min(1.0, self.t / EMOTE_T[self.name])
                if self.t >= EMOTE_T[self.name]:
                    self.stage, self.t = 'post', 0.0
        if self.stage == 'run':
            c = [0.0, 0.0, 0.0, self.phase, m.sin(m.pi * self.phase), m.cos(m.pi * self.phase), self.hold]
            c[EMOTE_ID[self.name]] = 1.0
            return c
        if self.stage == 'post' and self.t >= EMOTE_IDLE_S:
            self.stage = 'done'
        self.phase = 0.0
        return z


def run_rl(policy, enc, imu, jmap, last_tgt, get_cmd, send, damp_all, bat_low, stop_req, tick=0.02, ver='',
           send_msg=None, tilt_policy=None, send_tel=None, emote_policies=None, get_bat=None, get_vbat=None,
           get_btn=None, get_batlog=None):
    """send(node, turn): queue one position command. damp_all(): put every drive in damping mode.
    stop_req(): '' or the source of a stop, 'body button' / 'controller' (RL62). send_msg(can.Message): queue a raw frame (current logging).
    tilt_policy: rl_policy.Policy for tilt mode (controller m = 1), or None (tilt mode = standing still).
    send_tel(str): write one telemetry line to the controller UART, or None (no telemetry).
    emote_policies: dict 'wave' / 'bow' / 'sit' -> rl_policy.Policy (command size 7), or None (no emotes).
    get_bat(): battery charge [%] for the status line, or None (not measured yet: the line carries -1).
    get_vbat(): last battery voltage [V] for the status line, or None.
    get_btn(): seconds the button line on the robot has read pressed so far (0 = not pressed), for the log (RL62).
    get_batlog(): [V, A, used mAh, %] of the battery gauge for the log, or None (RL64)."""
    vbat_of = (lambda: get_vbat()) if get_vbat is not None else (lambda: None)
    emote_policies = {k: v for k, v in (emote_policies or {}).items() if v is not None}
    print(f'[{ver}] RL mode: policy iter {policy.meta.get("iteration")} from {policy.meta.get("source")}')
    if tilt_policy is not None:
        print(f'  tilt policy iter {tilt_policy.meta.get("iteration")} from {tilt_policy.meta.get("source")}')
    print(f'  self-test error {policy.selftest_err:.1e}, cmd caps {CMD_MAX}, cmd scale {CMD_SCALE}')
    for k, p in emote_policies.items():
        print(f'  emote {k}: iter {p.meta.get("iteration")} from {p.meta.get("source")}, clip {p.clip}')
    rl_io.imu_set_mount(imu)

    # ---- 1 checks
    t0 = t.monotonic()
    while not (enc.ready(STALE_S) and imu.ok(STALE_S)):
        if t.monotonic() - t0 > 3.0:
            missing = [x for _, x in missing_list(enc, imu, jmap)]
            print(f'RL start refused: encoder or IMU frames missing ({" ".join(missing)})')
            report(send_tel, 'refused: no frames', vbat_of(), missing)
            return
        t.sleep(0.05)
    t0 = t.monotonic()
    while enc.drive_faults() and t.monotonic() - t0 < 1.0:     # heartbeats come every 100 ms
        t.sleep(0.05)
    faults = [x for _, x in fault_list(enc)]
    if faults:
        print('RL start refused: drive fault ' + ' | '.join(faults))
        report(send_tel, 'refused: drive fault', vbat_of(), faults)
        return
    _, _, ang, _ = imu.snapshot()
    g = rl_io.gravity_from_euler(ang)
    if g[2] > UPRIGHT_GZ:
        print(f'RL start refused: body not upright (gravity {g[0]:.2f} {g[1]:.2f} {g[2]:.2f})')
        report(send_tel, f'refused: body not upright (gz {g[2]:.2f})', vbat_of())
        return REFUSED_TILT

    iq_nodes = _iq_nodes(jmap) if send_msg is not None else []
    if iq_nodes:
        if _iq_probe(enc, send_msg, iq_nodes[0]):
            print(f'current logging {IQ_LOG}: nodes ' + ' '.join(f'0x{n:03X}' for n in iq_nodes)
                  + (f' {IQ_PER_TICK} per tick round robin' if IQ_LOG == 'all' else f' every {IQ_EVERY} ticks'))
        else:
            print(f'current logging off: node 0x{iq_nodes[0]:03X} did not answer Get_Iq (0x014)')
            iq_nodes = []

    log = new_log(('t', 'q', 'qd', 'w', 'g', 'acc', 'cmd', 'cmd_raw', 'a', 'tgt', 'comp', 'mode', 'tcmd',
                   'odo', 'yaw', 'ecmd', 'heat', 'stall', 'gap', 'gc', 'btn', 'bat'))
    gapw = GapWatch(rl_io.JOINT_NAMES, jmap.node)
    gap_s = 0.0
    print(f'  position gap watch: {GAP_S:.0f} s while still, '
          + ' '.join(f'{k} {GAP_DEG[k]:.0f} deg' for k in ('roll', 'hip', 'knee')))
    heat = HeatWatch(iq_nodes, {n: rl_io.JOINT_NAMES[i] for i, n in enumerate(jmap.node)})
    heat_pct = stall_pct = -1.0
    spd = [0.0] * 12                                # average |joint speed| [rad/s], policy order (stall test)
    spd_k = min(1.0, tick / STALL_V_TAU)
    k_iq = 0
    if heat.nodes:
        print(f'  current watch on {len(heat.nodes)} drives: heat tau {HEAT_TAU:.0f} s, warn / high [A rms] '
              + ' '.join(f'{k} {HEAT_I_WARN[k]:.0f}/{HEAT_I_HIGH[k]:.0f}' for k in ('roll', 'hip', 'knee'))
              + f'; stall tau {STALL_TAU:.0f} s below {STALL_V} rad/s: '
              + ' '.join(f'{k} {STALL_I[k]:.1f} A' for k in ('roll', 'hip', 'knee')))
    odo = rl_odo.LegOdometry(tick)
    ov = (0.0, 0.0)
    yaw = YawHold(tick)
    if YAW_HOLD:
        print(f'  yaw hold on: K {YAW_K} 1/s, limit {YAW_CORR_MAX} rad/s, error clamp {m.degrees(YAW_E_MAX):.0f} deg')
    reason = 'end'
    t_start = None
    base = None
    parts = []
    saver = None
    lost, lost_now = {}, None                   # failed parts {part: text} and the function that looks again (E2 / E3)
    try:
        # ---- 2 ramp to q = 0, then hold
        if all(n in last_tgt for n in jmap.node):
            q_start, _ = jmap.motor_to_joint({n: last_tgt[n] for n in jmap.node})
        else:
            pos, _, _, _ = enc.snapshot()
            q_start, _ = jmap.motor_to_joint(pos)
        print('ramp to the default pose')
        t_next = t.monotonic()
        n_ramp = max(1, int(round(RAMP_T / tick)))
        n_hold = int(round(HOLD_T / tick))
        for i in range(n_ramp + n_hold):
            u = min(1.0, (i + 1) / n_ramp)
            e = 0.5 - 0.5 * m.cos(m.pi * u)
            _send_q(jmap, send, [(1.0 - e) * x for x in q_start])
            by = stop_req()
            if by:
                reason = by if isinstance(by, str) else 'button'
                return
            t_next += tick
            dl = t_next - t.monotonic()
            if dl > 0.0:
                t.sleep(dl)
            else:
                t_next = t.monotonic()

        # ---- 3 policy loop
        print('policy running - press the button to stop')
        policy.reset()
        if tilt_policy is not None:
            tilt_policy.reset()
        for p in emote_policies.values():
            p.reset()
        E0 = [0.0] * 7
        ecmd = E0
        er = None                                   # EmoteRun while an emote policy is in control
        e_req = None                                # (emote, request time)
        a_prev = 0
        t_still = 0.0                               # walking command zero in walk mode [s]
        cmd = [0.0, 0.0, 0.0]
        tcmd = [0.0, 0.0, 0.0, 0.0]
        mode = 0                                    # 0 walk policy in control, 1 tilt policy, 2 emote policy
        t_calm = 0.0                                # how long the switch condition has held [s]
        bad = 0
        gc_quiet()
        t_start = t.monotonic()
        base = _log_base('rl_log')
        RUN_INFO['log'], RUN_INFO['t0'] = base, t_start
        imu.start_record()
        if iq_nodes:
            enc.start_iq_record()
        n_saved = imu_i = iq_i = 0
        t_save = t_start
        part_extra = {}
        if iq_nodes:
            part_extra['iq_nodes_policy'] = np.asarray([jmap.node.index(n) for n in iq_nodes], np.int16)
        tick_n = 0
        t_print = t_start
        t_next = t_start
        dt_max = comp_max = 0.0
        t_prev = t_start
        guard_hits = set()
        n_clamp = 0
        while True:
            now = t.monotonic()
            dt_max = max(dt_max, now - t_prev)
            t_prev = now

            by = stop_req()
            if by:
                reason = by if isinstance(by, str) else 'button'
                break
            if bat_low():
                reason = 'battery low'
                break

            faults = fault_list(enc)
            if faults:
                reason = 'drive fault'
                lost, lost_now = dict(faults), lambda: fault_list(enc)
                break

            pos, vel, ts, _ = enc.snapshot()
            acc, gyr, ang, _ = imu.snapshot()
            stale = any(now - ts[n] > STALE_S for n in enc.nodes) or not imu.ok(STALE_S)
            bad = bad + 1 if stale else 0
            if bad >= STALE_TICKS:
                reason = 'sensor data missing'
                lost, lost_now = dict(missing_list(enc, imu, jmap)), lambda: missing_list(enc, imu, jmap)
                break

            q, qd = jmap.motor_to_joint(pos, vel)
            w = rl_io.body_gyro(gyr)
            g = rl_io.gravity_from_euler(ang)
            if g[2] > FALL_GZ:
                reason = f'fall (gravity z {g[2]:.2f})'
                break
            ov = odo.update(q, w, g)
            c_in = get_cmd()
            cmd = _cmd_from(c_in, cmd, tick) if mode != 2 else [0.0, 0.0, 0.0]
            tcmd = _tilt_from(c_in if mode == 1 else {'m': 0}, tcmd, tick)
            # emote request: a = 2 / 3 on the rising edge, a = 4 (sit) while held
            a_in = int(c_in.get('a', 0))
            if a_in in EMOTE_OF_A and (a_in == 4 or a_in != a_prev) and mode != 2:
                name = EMOTE_OF_A[a_in]
                if name in emote_policies:
                    if e_req is None or e_req[0] != name:
                        print(f'[{ver}] emote request {name}')
                    e_req = (name, now)
                elif a_in != a_prev:
                    print(f'[{ver}] emote {name}: no policy file')
            a_prev = a_in
            if e_req is not None and now - e_req[1] > EMOTE_REQ_WAIT:
                print(f'[{ver}] emote {e_req[0]} dropped: robot not standing still')
                e_req = None
            if mode == 0:
                still = c_in['m'] == 0 and max(abs(x) for x in cmd) < 1e-3
                t_still = t_still + tick if still else 0.0
                if e_req is not None and t_still >= SWITCH_TO_EMOTE_S:
                    er = EmoteRun(e_req[0], tick)
                    mode, e_req, t_still = 2, None, 0.0
                    print(f'[{ver}] -> emote policy {er.name}')
            else:
                t_still = 0.0
            if mode == 2:
                ecmd = er.update(a_in)
                if er.stage == 'done':
                    mode, ecmd = 0, E0
                    print(f'[{ver}] emote {er.name} done -> walk policy')
                    er = None
            else:
                ecmd = E0
            # mode switch: walk -> tilt after standing still, tilt -> walk after the pose is back at zero
            if tilt_policy is not None and mode != 2:
                if mode == 0:
                    calm = c_in['m'] == 1 and max(abs(x) for x in cmd) < 1e-3
                    t_calm = t_calm + tick if calm else 0.0
                    if t_calm >= SWITCH_TO_TILT_S:
                        mode, t_calm = 1, 0.0
                        print(f'[{ver}] -> tilt policy')
                else:
                    calm = c_in['m'] != 1 and max(abs(x) for x in tcmd) < 1e-4
                    t_calm = t_calm + tick if calm else 0.0
                    if t_calm >= SWITCH_TO_WALK_S:
                        mode, t_calm = 0, 0.0
                        print(f'[{ver}] -> walk policy')

            # yaw hold: counter turn for the unintended heading change (walking policy only)
            if YAW_HOLD and mode == 0:
                wc = yaw.update(cmd, w, g)
            else:
                yaw.reset()
                wc = 0.0
            cmd_p = [cmd[0], cmd[1], cmd[2] + wc]

            tc = t.monotonic()
            if mode == 2:
                ep = emote_policies[er.name]
                tgt, a = ep.step(w, g, ecmd, q, qd)
                policy.observe(w, g, cmd, q, qd, a)
                if tilt_policy is not None:
                    tilt_policy.observe(w, g, tcmd, q, qd, a)
            elif mode == 1:
                tgt, a = tilt_policy.step(w, g, tcmd, q, qd)
                policy.observe(w, g, cmd, q, qd, a)
            else:
                tgt, a = policy.step(w, g, cmd_p, q, qd)
                if tilt_policy is not None:
                    tilt_policy.observe(w, g, tcmd, q, qd, a)
            for k, p in emote_policies.items():
                if mode != 2 or k != er.name:
                    p.observe(w, g, E0, q, qd, a)
            tgt = blend_in(tgt, tick_n, tick)                   # RL63: soft start
            tgt, hit = leg_body_guard.clamp_roll_targets([float(x) for x in tgt])
            guard_hits.update(hit)
            if _send_q(jmap, send, tgt):
                n_clamp += 1
            if iq_nodes and IQ_LOG == 'all':
                for _ in range(IQ_PER_TICK):
                    send_msg(rl_io.iq_request(iq_nodes[k_iq]))
                    k_iq = (k_iq + 1) % len(iq_nodes)
            elif iq_nodes and tick_n % IQ_EVERY == 0:
                for n in iq_nodes:
                    send_msg(rl_io.iq_request(n))
            spd = [s0 + (abs(v) - s0) * spd_k for s0, v in zip(spd, qd)]
            if tick_n % TEL_EVERY == 0 and heat.nodes:
                heat_pct, stall_pct = heat.check(enc, {n: spd[i] for i, n in enumerate(jmap.node)}, send_tel)
            if tick_n % TEL_EVERY == 0:
                gap_s = gapw.check(q, tgt, spd, TEL_EVERY * tick, send_tel)
            if send_tel is not None and tick_n % TEL_EVERY == 0:
                send_tel(status_line(0, get_bat() if get_bat is not None else None, ov[0], ov[1], vbat_of(),
                                     heat_pct, stall_pct))
            tick_n += 1
            comp = t.monotonic() - tc
            comp_max = max(comp_max, comp)

            if LOG:
                log['t'].append(now - t_start)
                log['q'].append(q)
                log['qd'].append(qd)
                log['w'].append(w)
                log['g'].append(g)
                log['acc'].append([x * 9.80665 for x in rl_io.map_vec(acc)])
                log['cmd'].append(list(cmd_p))
                log['cmd_raw'].append([0.0, 0.0, 0.0] if c_in['m'] != 0 else
                                      [c_in['vx'] / 1000.0, c_in['vz'] / 1000.0, m.radians(c_in['vr'])])
                log['a'].append(a.tolist())
                log['tgt'].append(tgt)
                log['comp'].append(comp)
                log['mode'].append(mode)
                log['tcmd'].append(list(tcmd))
                log['odo'].append(list(ov))
                log['yaw'].append([yaw.e, yaw.corr, yaw.bias])
                log['ecmd'].append(list(ecmd))
                log['heat'].append(heat_pct)
                log['stall'].append(stall_pct)
                log['gap'].append(gap_s)
                log['gc'].append(gc_take())
                log['btn'].append(get_btn() if get_btn is not None else 0.0)
                log['bat'].append(get_batlog() if get_batlog is not None else [float('nan')] * 4)
                # periodic part file: slice the new steps here (cheap), convert and write in a thread
                if now - t_save >= AUTOSAVE_S and (saver is None or not saver.is_alive()):
                    n = len(log['t'])
                    chunk = {k: v[n_saved:n] for k, v in log.items()}
                    imu_rec, imu_i = imu.rec_slice(imu_i)
                    iq_rec, iq_i = enc.iq_slice(iq_i) if iq_nodes else ([], iq_i)
                    name = f'{base}_part{len(parts):04d}.npz'
                    parts.append(name)
                    saver = threading.Thread(target=_save_part, daemon=True,
                                             args=(name, chunk, imu_rec, iq_rec, part_extra, t_start))
                    saver.start()
                    n_saved, t_save = n, now

            if now - t_print >= PRINT_S:
                mtxt = (f' TILT r {m.degrees(tcmd[0]):5.1f} p {m.degrees(tcmd[1]):5.1f} y {m.degrees(tcmd[2]):5.1f}'
                        f' h {tcmd[3] * 1000:4.0f}mm') if mode == 1 else ''
                if mode == 2:
                    mtxt = f' EMOTE {er.name} {er.stage} phase {er.phase:4.2f} hold {er.hold:.0f}'
                print(f'[{ver}] t {now - t_start:6.1f} cmd ({cmd[0]:5.2f} {cmd[1]:5.2f} {cmd[2]:5.2f}){mtxt}'
                      f' odo ({ov[0]:5.2f} {ov[1]:5.2f})'
                      f' g ({g[0]:5.2f} {g[1]:5.2f} {g[2]:5.2f}) |a|max {float(np.abs(a).max()):4.2f}'
                      f' comp {comp_max * 1000:4.1f} ms dt max {dt_max * 1000:5.1f} ms'
                      + (f' yaw e {m.degrees(yaw.e):+5.1f} deg corr {yaw.corr:+5.2f}' if YAW_HOLD and mode == 0 else '')
                      + (f' guard {",".join(sorted(guard_hits))}' if guard_hits else '')
                      + (f' clamp {n_clamp}' if n_clamp else ''))
                t_print = now
                dt_max = comp_max = 0.0
                guard_hits.clear()
                n_clamp = 0

            t_next += tick
            dl = t_next - t.monotonic()
            if dl > 0.0:
                t.sleep(dl)
            else:
                t_next = t.monotonic()
    except KeyboardInterrupt:
        reason = 'Ctrl+C'
    finally:
        damp_all()                                  # first of all: everything below may take its time
        if lost_now is not None:
            try:
                t.sleep(LATE_S)
                for k, x in lost_now():             # parts found later are added; the IMU line may name more streams
                    if k == 'IMU' or k not in lost:
                        lost[k] = x
            except Exception as e:  # noqa: BLE001
                print('list of failed parts incomplete:', e)
        items = list(lost.values())
        print(f'[{ver}] RL stopped: {reason} {" | ".join(items)} -> damping mode')
        report(send_tel, reason if err_code(reason) else f'stopped: {reason}', vbat_of(), items)
        imu_log = imu.stop_record(t_start) if t_start is not None else {}
        if iq_nodes and t_start is not None:
            imu_log.update(enc.stop_iq_record(t_start))
            imu_log['iq_nodes_policy'] = np.asarray([jmap.node.index(n) for n in iq_nodes], np.int16)
        if LOG and log['t']:
            if saver is not None:
                saver.join(timeout=3.0)
            name = (base or t.strftime('rl_log_%Y%m%d_%H%M%S')) + '.npz'
            try:
                _write_npz(name, {**{k: np.asarray(v, np.float32) for k, v in log.items()}, **imu_log})
                print('log saved:', name, f'({len(log["t"])} steps)')
                for p in parts:                      # the full log replaces the part files
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            except Exception as e:  # noqa: BLE001
                print('log save failed:', name, e, '- part files kept:', len(parts))


# ---- static hold test ---------------------------------------------------------------------------------------
HOLD_IQ_PER_TICK = 2            # Get_Iq requests per tick, round robin over the 12 drives (~8 Hz each)
LEGS = ('FL', 'FR', 'RL', 'RR')


def run_hold(enc, imu, jmap, last_tgt, send, send_msg, damp_all, bat_low, stop_req, tick=0.02, ver=''):
    """Static test: ramp to the policy default pose (q = 0), hold it, and log the joint angles, IMU and the current
    of every drive until the button is pressed. Lift the robot so the feet hang free, then load one foot at a time:
    wiggle it gently to find the free play, or pull it with a known horizontal force (luggage scale) forward /
    backward (hip, knee) and sideways (roll). A status line per leg (joint angle [deg], current [A]) is printed every
    second. Saved as rl_hold_<time>.npz (t, q, qd, w, g, acc and iq_t, iq_node, iq_set, iq_meas, nodes_policy)."""
    print(f'[{ver}] HOLD mode: default pose, logging angles and currents of all drives')
    t0 = t.monotonic()
    while not (enc.ready(STALE_S) and imu.ok(STALE_S)):
        if t.monotonic() - t0 > 3.0:
            print('HOLD start refused: encoder or IMU frames missing')
            return
        t.sleep(0.05)
    t0 = t.monotonic()
    while enc.drive_faults() and t.monotonic() - t0 < 1.0:
        t.sleep(0.05)
    faults = enc.drive_faults()
    if faults:
        print('HOLD start refused: drive fault ' + ' | '.join(faults))
        return
    nodes = list(jmap.node)
    iq_ok = send_msg is not None and _iq_probe(enc, send_msg, nodes[0])
    if not iq_ok:
        print('current logging off (no Get_Iq answer): angles only')

    log = new_log(('t', 'q', 'qd', 'w', 'g', 'acc'))
    reason = 'end'
    t_start = None
    try:
        if all(n in last_tgt for n in nodes):
            q_start, _ = jmap.motor_to_joint({n: last_tgt[n] for n in nodes})
        else:
            pos, _, _, _ = enc.snapshot()
            q_start, _ = jmap.motor_to_joint(pos)
        print('ramp to the default pose')
        t_next = t.monotonic()
        n_ramp = max(1, int(round(RAMP_T / tick)))
        for i in range(n_ramp):
            e = 0.5 - 0.5 * m.cos(m.pi * (i + 1) / n_ramp)
            _send_q(jmap, send, [(1.0 - e) * x for x in q_start])
            by = stop_req()
            if by:
                reason = by if isinstance(by, str) else 'button'
                return
            t_next += tick
            dl = t_next - t.monotonic()
            if dl > 0.0:
                t.sleep(dl)
            else:
                t_next = t.monotonic()

        print('holding - load one foot at a time, press the button to stop')
        zero = [0.0] * 12
        gc_quiet()
        t_start = t.monotonic()
        imu.start_record()
        if iq_ok:
            enc.start_iq_record()
        psave = PartSaver(_log_base('rl_hold'), enc, imu, iq_ok,
                          {'nodes_policy': np.asarray(nodes, np.int16)}, t_start)
        t_print = t_start
        t_next = t_start
        k_iq = 0
        bad = 0
        while True:
            now = t.monotonic()
            by = stop_req()
            if by:
                reason = by if isinstance(by, str) else 'button'
                break
            if bat_low():
                reason = 'battery low'
                break
            faults = enc.drive_faults()
            if faults:
                reason = 'drive fault ' + ' | '.join(faults)
                break
            pos, vel, ts, _ = enc.snapshot()
            acc, gyr, ang, _ = imu.snapshot()
            stale = any(now - ts[n] > STALE_S for n in enc.nodes)
            bad = bad + 1 if stale else 0
            if bad >= STALE_TICKS:
                reason = 'sensor data missing: ' + missing_sensors(enc, imu, jmap)
                break
            _send_q(jmap, send, zero)
            if iq_ok:
                for _ in range(HOLD_IQ_PER_TICK):
                    send_msg(rl_io.iq_request(nodes[k_iq]))
                    k_iq = (k_iq + 1) % len(nodes)
            q, qd = jmap.motor_to_joint(pos, vel)
            log['t'].append(now - t_start)
            log['q'].append(q)
            log['qd'].append(qd)
            log['w'].append(rl_io.body_gyro(gyr))
            log['g'].append(rl_io.gravity_from_euler(ang))
            log['acc'].append([x * 9.80665 for x in rl_io.map_vec(acc)])
            psave.tick(now, log)

            if now - t_print >= PRINT_S:
                lines = []
                for b, leg in enumerate(LEGS):
                    parts = []
                    for k, jn in enumerate(('roll', 'hip', 'knee')):
                        i = 3 * b + k
                        iq = enc.iq.get(nodes[i]) if iq_ok else None
                        cur = f'{iq[1]:+5.2f}A' if iq is not None else '   -  '
                        parts.append(f'{jn} {m.degrees(q[i]):+6.2f} {cur}')
                    lines.append(f'  {leg}: ' + ' | '.join(parts))
                print(f'[{ver}] t {now - t_start:6.1f}\n' + '\n'.join(lines))
                t_print = now

            t_next += tick
            dl = t_next - t.monotonic()
            if dl > 0.0:
                t.sleep(dl)
            else:
                t_next = t.monotonic()
    except KeyboardInterrupt:
        reason = 'Ctrl+C'
    finally:
        damp_all()
        print(f'[{ver}] HOLD stopped: {reason} -> damping mode')
        extra = imu.stop_record(t_start) if t_start is not None else {}
        if iq_ok and t_start is not None:
            extra.update(enc.stop_iq_record(t_start))
        extra['nodes_policy'] = np.asarray(nodes, np.int16)
        if log['t']:
            name = psave.base + '.npz'
            if psave.write_full(name, {**{k: np.asarray(v, np.float32) for k, v in log.items()}, **extra}):
                print('log saved:', name, f'({len(log["t"])} steps)')


# ---- chirp test (actuator identification) --------------------------------------------------------------------
# Robot lifted, feet free. All 12 joints follow a sine sweep around the default pose (q = 0) at 50 Hz with the
# same drive gains as walking; the log is replayed in Isaac Lab on a fixed-base robot to fit the actuator model
# (gain, friction, armature, joint offset, delay). Each plan entry: (amplitude scale, f0 [Hz], f1 [Hz], duration
# [s]); the first sweep is for fitting, the second (smaller, other band) for validation.
CHIRP_AMP = (0.10, 0.20, 0.20)              # rad: roll, hip, knee
CHIRP_PHASE = (0.0, 0.0, 0.5 * m.pi)        # knee a quarter cycle behind the hip, so hip / knee are separable
# RL42: third sweep 2 -> 6 Hz at 0.75 x (hip / knee 8.6 deg, peak target speed 5.7 rad/s; walking reaches 10-15) for the
# swing band of the gait (stride 2.2 Hz, swing harmonics 4-6 Hz). The first two sweeps are unchanged, so they
# compare directly with the chirp logs of 2026-11-24.
CHIRP_PLAN = ((1.0, 0.1, 2.0, 20.0), (0.6, 0.2, 2.5, 15.0), (0.75, 2.0, 6.0, 15.0),
              (0.75, 2.0, 6.0, 15.0), (0.75, 2.0, 6.0, 15.0), (1.5, 2.0, 4.0, 10.0), (0.75, 2.0, 6.0, 15.0))
# RL44: single-joint sweeps to separate the hip-knee coupling (the sim knee dips to 0.1-0.35 at 2-3.5 Hz in sweep 3
# where the robot knee holds 0.7-0.9; friction / inertia values do not remove it). Per sweep: amplitude mask
# (roll, hip, knee) and phase (None = CHIRP_PHASE). Sweeps 1-3 are unchanged (all joints, knee 90 deg behind).
#   4: knee only, hip / roll targets held at 0        5: hip only, knee / roll held at 0
#   6: knee only at twice the amplitude (17 deg, 2-4 Hz; peak target speed 7.5 rad/s): amplitude dependence
#   7: hip and knee in phase (no 90 deg shift), roll held
CHIRP_MASK = ((1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 1))
CHIRP_PHASES = (None, None, None, None, None, None, (0.0, 0.0, 0.0))
assert len(CHIRP_MASK) == len(CHIRP_PLAN) == len(CHIRP_PHASES)
CHIRP_TAPER = 1.0                           # s, amplitude ramp in / out of each sweep
CHIRP_GAP = 2.0                             # s, hold q = 0 before / between / after the sweeps
CHIRP_IQ_PER_TICK = 2                       # Get_Iq requests per tick, round robin over the 12 drives


def _chirp_schedule(tick):
    """Joint target offsets [n, 12] (policy order) and sweep index per tick (-1 = hold)."""
    rows, seg = [], []
    gap = [[0.0] * 12] * int(round(CHIRP_GAP / tick))
    rows += gap
    seg += [-1] * len(gap)
    for s, (a, f0, f1, dur) in enumerate(CHIRP_PLAN):
        n = int(round(dur / tick))
        for i in range(n):
            tt = i * tick
            ph = 2.0 * m.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
            env = min(1.0, tt / CHIRP_TAPER, (dur - tt) / CHIRP_TAPER)
            env = 0.5 - 0.5 * m.cos(m.pi * max(0.0, env))
            row = []
            for _leg in range(4):
                for k in range(3):
                    phase = CHIRP_PHASE if CHIRP_PHASES[s] is None else CHIRP_PHASES[s]
                    row.append(a * env * CHIRP_MASK[s][k] * CHIRP_AMP[k] * m.sin(ph - phase[k]))
            rows.append(row)
            seg.append(s)
        rows += gap
        seg += [-1] * len(gap)
    return rows, seg


def run_chirp(enc, imu, jmap, last_tgt, send, send_msg, damp_all, bat_low, stop_req, tick=0.02, ver=''):
    """Actuator identification sweep (robot lifted, feet free): ramp to q = 0, run CHIRP_PLAN on all joints,
    then damping mode. The button stops it at any time. Saved as rl_chirp_<time>.npz: t, q, qd, tgt (sent joint
    targets after the leg-body guard), clamp (1 = an IK clamp was hit this tick), age (encoder frame age per
    joint [s]), seg (sweep index, -1 = hold), w, g, acc, the raw IMU frames, iq_t / iq_node / iq_set / iq_meas,
    nodes_policy and the plan (chirp_amp, chirp_phase, chirp_plan, chirp_taper, chirp_gap, tick)."""
    rows, seg = _chirp_schedule(tick)
    total = len(rows) * tick
    print(f'[{ver}] CHIRP mode: {len(CHIRP_PLAN)} sweeps, {total:.0f} s, amplitude roll / hip / knee '
          f'{" / ".join(f"{m.degrees(x):.1f}" for x in CHIRP_AMP)} deg - the feet must hang free')
    t0 = t.monotonic()
    while not (enc.ready(STALE_S) and imu.ok(STALE_S)):
        if t.monotonic() - t0 > 3.0:
            print('CHIRP start refused: encoder or IMU frames missing')
            return
        t.sleep(0.05)
    t0 = t.monotonic()
    while enc.drive_faults() and t.monotonic() - t0 < 1.0:
        t.sleep(0.05)
    faults = enc.drive_faults()
    if faults:
        print('CHIRP start refused: drive fault ' + ' | '.join(faults))
        return
    nodes = list(jmap.node)
    iq_ok = send_msg is not None and _iq_probe(enc, send_msg, nodes[0])
    if not iq_ok:
        print('current logging off (no Get_Iq answer): angles only')

    log = new_log(('t', 'q', 'qd', 'tgt', 'clamp', 'age', 'seg', 'w', 'g', 'acc'))
    reason = 'end'
    t_start = None
    try:
        if all(n in last_tgt for n in nodes):
            q_start, _ = jmap.motor_to_joint({n: last_tgt[n] for n in nodes})
        else:
            pos, _, _, _ = enc.snapshot()
            q_start, _ = jmap.motor_to_joint(pos)
        print('ramp to the default pose')
        t_next = t.monotonic()
        n_ramp = max(1, int(round(RAMP_T / tick)))
        for i in range(n_ramp):
            e = 0.5 - 0.5 * m.cos(m.pi * (i + 1) / n_ramp)
            _send_q(jmap, send, [(1.0 - e) * x for x in q_start])
            by = stop_req()
            if by:
                reason = by if isinstance(by, str) else 'button'
                return
            t_next += tick
            dl = t_next - t.monotonic()
            if dl > 0.0:
                t.sleep(dl)
            else:
                t_next = t.monotonic()

        print('sweeping')
        gc_quiet()
        t_start = t.monotonic()
        imu.start_record()
        if iq_ok:
            enc.start_iq_record()
        meta = {'nodes_policy': np.asarray(nodes, np.int16),
                'chirp_amp': np.asarray(CHIRP_AMP, np.float32),
                'chirp_phase': np.asarray(CHIRP_PHASE, np.float32),
                'chirp_plan': np.asarray(CHIRP_PLAN, np.float32),
                'chirp_mask': np.asarray(CHIRP_MASK, np.float32),
                'chirp_phases': np.asarray([CHIRP_PHASE if p is None else p for p in CHIRP_PHASES], np.float32),
                'chirp_taper': np.float32(CHIRP_TAPER),
                'chirp_gap': np.float32(CHIRP_GAP),
                'tick': np.float32(tick)}
        psave = PartSaver(_log_base('rl_chirp'), enc, imu, iq_ok, meta, t_start)
        t_print = t_start
        t_next = t_start
        k_iq = 0
        bad = 0
        for i, row in enumerate(rows):
            now = t.monotonic()
            by = stop_req()
            if by:
                reason = by if isinstance(by, str) else 'button'
                break
            if bat_low():
                reason = 'battery low'
                break
            faults = enc.drive_faults()
            if faults:
                reason = 'drive fault ' + ' | '.join(faults)
                break
            pos, vel, ts, _ = enc.snapshot()
            acc, gyr, ang, _ = imu.snapshot()
            stale = any(now - ts[n] > STALE_S for n in enc.nodes)
            bad = bad + 1 if stale else 0
            if bad >= STALE_TICKS:
                reason = 'sensor data missing: ' + missing_sensors(enc, imu, jmap)
                break
            tgt, _hit = leg_body_guard.clamp_roll_targets([float(x) for x in row])
            clamped = _send_q(jmap, send, tgt)
            if iq_ok:
                for _ in range(CHIRP_IQ_PER_TICK):
                    send_msg(rl_io.iq_request(nodes[k_iq]))
                    k_iq = (k_iq + 1) % len(nodes)
            q, qd = jmap.motor_to_joint(pos, vel)
            log['t'].append(now - t_start)
            log['q'].append(q)
            log['qd'].append(qd)
            log['tgt'].append(tgt)
            log['clamp'].append(1.0 if clamped else 0.0)
            log['age'].append([now - ts[n] for n in nodes])
            log['seg'].append(seg[i])
            log['w'].append(rl_io.body_gyro(gyr))
            log['g'].append(rl_io.gravity_from_euler(ang))
            log['acc'].append([x * 9.80665 for x in rl_io.map_vec(acc)])
            psave.tick(now, log)
            if now - t_print >= PRINT_S:
                s = seg[i]
                state = 'hold' if s < 0 else f'sweep {s + 1}/{len(CHIRP_PLAN)}'
                print(f'[{ver}] t {now - t_start:5.1f} / {total:.0f} s  {state}')
                t_print = now
            t_next += tick
            dl = t_next - t.monotonic()
            if dl > 0.0:
                t.sleep(dl)
            else:
                t_next = t.monotonic()
    except KeyboardInterrupt:
        reason = 'Ctrl+C'
    finally:
        damp_all()
        print(f'[{ver}] CHIRP stopped: {reason} -> damping mode')
        extra = imu.stop_record(t_start) if t_start is not None else {}
        if iq_ok and t_start is not None:
            extra.update(enc.stop_iq_record(t_start))
        if log['t']:
            extra.update(meta)
            name = psave.base + '.npz'
            if psave.write_full(name, {**{k: np.asarray(v, np.float32) for k, v in log.items()}, **extra}):
                print('log saved:', name, f'({len(log["t"])} steps)')
