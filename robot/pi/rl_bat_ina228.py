"""Battery gauge: TI INA228 (I2C) on the battery line -> voltage, current, used charge, state of charge.

Written 2026-12-17 from the datasheet (SLYS021A, rev. May 2022) BEFORE the part was bought. NOT wired into
can_do_rl_f.py and NOT tested on a real chip: run bat_ina228_test.py on the Pi first (its --selftest needs no
hardware). The drives of this robot report only the bus voltage (0x017), no bus current, so the charge taken
from the 6S 5200 mAh pack can only be counted with a sensor like this one.

Wiring (high-side, datasheet figure 8-2):
    battery +  -> shunt -> robot +        IN+ = battery side of the shunt, IN- = robot side  (discharge = positive)
    VBUS pin   -> battery + (either side of the shunt), up to 85 V
    VS         -> Pi 3.3 V (2.7-5.5 V allowed; 3.3 V keeps SDA / SCL at the Pi's level), GND -> Pi GND = battery -
    SDA / SCL  -> a Pi I2C bus with pull-ups to 3.3 V. I2C1 (GPIO2 / GPIO3) is taken when the face display is
                  wired (face.py uses SPI3 on those pins): then use another bus (dtoverlay i2c-gpio or one of the
                  Pi 4's extra I2C buses on free pins). The bus is found by scanning, see find_device().
    A0 / A1    -> GND = address 0x40 (16 addresses 0x40-0x4F, table 7-2)
Shunt: full scale is +-163.84 mV (ADCRANGE 0) or +-40.96 mV (ADCRANGE 1). For this robot (peaks of tens of A)
0.5 mOhm gives +-82 A on the 40.96 mV range and 1.8 W at 60 A. Breakouts with a 15 mOhm shunt stop at 10 A.

Register facts used (datasheet section 7.6, all values MSB first):
    0x00 CONFIG      16  bit 15 RST, 14 RSTACC, 13-6 CONVDLY (2 ms steps), 5 TEMPCOMP, 4 ADCRANGE
    0x01 ADC_CONFIG  16  15-12 MODE (0xF = continuous bus + shunt + temperature), 11-9 VBUSCT, 8-6 VSHCT,
                         5-3 VTCT (0..7 = 50, 84, 150, 280, 540, 1052, 2074, 4120 us), 2-0 AVG (1, 4, 16, 64,
                         128, 256, 512, 1024); reset 0xFB68
    0x02 SHUNT_CAL   16  15 bits, = 13107.2e6 x CURRENT_LSB x R_shunt (x 4 when ADCRANGE = 1); reset 0x1000
    0x04 VSHUNT      24  bits 23-4, two's complement, 312.5 nV (ADCRANGE 0) / 78.125 nV (ADCRANGE 1) per LSB
    0x05 VBUS        24  bits 23-4, 195.3125 uV per LSB
    0x06 DIETEMP     16  two's complement, 7.8125 m degC per LSB
    0x07 CURRENT     24  bits 23-4, two's complement, CURRENT_LSB per LSB
    0x0A CHARGE      40  two's complement, Charge [C] = CURRENT_LSB x CHARGE; rolls over on overflow
    0x0B DIAG_ALRT   16  bit 10 CHARGEOF, 9 MATHOF, 1 CNVRF, 0 MEMSTAT (1 = trim memory ok)
    0x3E MANUFACTURER_ID = 0x5449 ('TI'),  0x3F DEVICE_ID = 0x2281 (bits 15-4 = 0x228)
    The register pointer stays set after a write, so "write pointer, then read" as two transfers is valid.
    Charge and energy are accumulated per conversion cycle (not per averaged output) and only in continuous mode.
SHUNT_CAL is left at 4096: then CURRENT_LSB = (shunt voltage LSB) / R_shunt exactly (4096 = 13107.2e6 x 312.5e-9),
for both ranges, and the shunt value is applied here in software (R_SHUNT_OHM can be trimmed without re-writing
the chip).
NOT verified before a real unit is on the table: equation 7 on this configuration (the test script compares the
CHARGE slope with the mean CURRENT), the sign of the current as wired, offset at zero current.

State of charge:
    used charge = change of the CHARGE register since program start (the chip integrates by itself, the read
    rate does not matter);  soc = soc_start - used / BAT_CAP_MAH.
    soc_start: resting-voltage table (generic LiPo, to be replaced by this pack's own curve once a full
    discharge has been logged). The voltage tells a lot near full and near empty and almost nothing between
    about 60 and 20 % (0.02 V per % for the pack), so the value saved by the previous run (BAT_STATE_FILE) is
    kept when the voltage estimate lies in the flat zone and does not contradict it.
    While the robot rests, a voltage estimate in the low zone pulls the value down (never up): an aged pack
    must not show 40 % shortly before it is empty.
"""

import glob
import json
import os
import threading
import time as t

# ---- settings (set R_SHUNT_OHM and BAT_CUR_SIGN to the mounted part before use) ----
R_SHUNT_OHM = 0.0005            # shunt resistance [Ohm] of the mounted module
I_MAX_A = 80.0                  # largest current to measure [A]; picks the 40.96 mV range when it fits
BAT_CUR_SIGN = 1.0              # +1: IN+ on the battery side (discharge positive); -1 if the shunt is the other way round
BAT_I2C_BUSES = None            # None = scan every /dev/i2c-N, or a tuple of bus numbers, e.g. (1,)
BAT_ADDRS = tuple(range(0x40, 0x50))
BAT_CELLS = 6
BAT_CAP_MAH = 5200.0
BAT_R_PACK_OHM = 0.0            # pack + lead resistance [Ohm] for the resting-voltage estimate (0 = no correction;
                                # fit it from a log: dV / dI at a load step)
BAT_REST_A = 1.5                # |current| below this counts as resting [A]
BAT_REST_S = 20.0               # resting time before the voltage estimate is used again [s]
BAT_V_ZONE_HI = 85.0            # voltage estimate at or above this [%]: trusted at start
BAT_V_ZONE_LO = 20.0            # voltage estimate at or below this [%]: trusted at start and while resting
BAT_KEEP_TOL = 20.0             # flat zone: keep the saved value when it is within this of the voltage estimate [%]
BAT_STATE_FILE = '/home/pi/rl/bat_state.json'
BAT_SAVE_S = 60.0               # state file period [s]
BAT_PERIOD_S = 0.2              # read period [s] (the chip's averaged output updates every 83 ms)
BAT_STALE_S = 3.0               # no good read for this long -> get_bat() / get_vbat() return None
BAT_IAVG_TAU_S = 60.0           # time constant of the average current for the time-left estimate [s]

# ---- chip constants (datasheet) ----
REG_CONFIG, REG_ADC_CONFIG, REG_SHUNT_CAL = 0x00, 0x01, 0x02
REG_VSHUNT, REG_VBUS, REG_DIETEMP, REG_CURRENT, REG_CHARGE, REG_DIAG = 0x04, 0x05, 0x06, 0x07, 0x0A, 0x0B
REG_MANF_ID, REG_DEV_ID = 0x3E, 0x3F
MANF_ID_TI = 0x5449
DIE_ID_INA228 = 0x228
CFG_ADCRANGE = 1 << 4
VSHUNT_LSB = (312.5e-9, 78.125e-9)      # [V] by ADCRANGE
VSHUNT_FS = (0.16384, 0.04096)          # [V] by ADCRANGE
VBUS_LSB = 195.3125e-6                  # [V]
TEMP_LSB = 7.8125e-3                    # [deg C]
SHUNT_CAL_UNITY = 4096                  # CURRENT_LSB = VSHUNT_LSB / R
# continuous bus + shunt + temperature; bus 540 us, shunt 4120 us, temperature 540 us, 16 averages:
# one cycle 5.2 ms (the shunt is watched 79 % of the time), averaged output every 83.2 ms
ADC_CONFIG = (0xF << 12) | (4 << 9) | (7 << 6) | (4 << 3) | 2
DIAG_MEMSTAT, DIAG_CNVRF, DIAG_MATHOF, DIAG_CHARGEOF = 1 << 0, 1 << 1, 1 << 9, 1 << 10
Q_BITS = 40
I2C_SLAVE = 0x0703                      # Linux ioctl: set the target address of the file descriptor

# resting voltage per cell [V] -> charge [%]: generic LiPo table (not measured on this pack)
OCV_CELL = ((3.27, 0.0), (3.61, 5.0), (3.69, 10.0), (3.73, 20.0), (3.77, 30.0), (3.80, 40.0), (3.84, 50.0),
            (3.87, 60.0), (3.95, 70.0), (4.02, 80.0), (4.08, 85.0), (4.11, 90.0), (4.15, 95.0), (4.20, 100.0))


def signed(v, bits):
    """Two's complement value of the lowest `bits` bits of v."""
    v &= (1 << bits) - 1
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def soc_from_cell_v(v):
    """Charge [%] from the resting voltage of one cell [V] (linear between the table points)."""
    if v <= OCV_CELL[0][0]:
        return OCV_CELL[0][1]
    for (v0, s0), (v1, s1) in zip(OCV_CELL, OCV_CELL[1:]):
        if v <= v1:
            return s0 + (s1 - s0) * (v - v0) / (v1 - v0)
    return OCV_CELL[-1][1]


def initial_soc(soc_v, saved):
    """Start value [%] and the reason. soc_v = estimate from the resting voltage, saved = value of the previous
    run or None."""
    if saved is None:
        return soc_v, 'voltage'
    if soc_v >= BAT_V_ZONE_HI or soc_v <= BAT_V_ZONE_LO:
        return soc_v, 'voltage (end zone)'
    if abs(saved - soc_v) <= BAT_KEEP_TOL:
        return saved, 'saved'
    return soc_v, 'voltage (saved value contradicts it: battery changed or charged)'


class LinuxI2C:
    """One I2C target on /dev/i2c-N through plain file access (no smbus package needed)."""

    def __init__(self, bus, addr):
        import fcntl                                    # Linux only
        self.bus, self.addr = bus, addr
        self.fd = os.open('/dev/i2c-%d' % bus, os.O_RDWR)
        try:
            fcntl.ioctl(self.fd, I2C_SLAVE, addr)
        except OSError:
            os.close(self.fd)
            raise

    def read(self, reg, n):
        os.write(self.fd, bytes((reg,)))                # set the register pointer (it stays set)
        d = os.read(self.fd, n)
        if len(d) != n:
            raise OSError('short I2C read')
        return d

    def write(self, reg, data):
        os.write(self.fd, bytes((reg,)) + bytes(data))

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


class Ina228:
    """Register access and unit conversion. io needs read(reg, n) -> bytes and write(reg, data)."""

    def __init__(self, io, r_shunt=None, i_max=None):
        self.io = io
        self.r = R_SHUNT_OHM if r_shunt is None else float(r_shunt)
        i_max = I_MAX_A if i_max is None else float(i_max)
        self.adcrange = 1 if i_max * self.r <= VSHUNT_FS[1] else 0
        self.i_fs = VSHUNT_FS[self.adcrange] / self.r           # current at full scale [A]
        self.cur_lsb = VSHUNT_LSB[self.adcrange] / self.r       # [A] per LSB of CURRENT, [C] per LSB of CHARGE

    def _u(self, reg, n):
        return int.from_bytes(self.io.read(reg, n), 'big')

    def ident(self):
        """(manufacturer id, device id): (0x5449, 0x228x) for an INA228."""
        return self._u(REG_MANF_ID, 2), self._u(REG_DEV_ID, 2)

    def is_ina228(self):
        m, d = self.ident()
        return m == MANF_ID_TI and (d >> 4) == DIE_ID_INA228

    def configure(self):
        """Range, unity calibration, continuous conversion. The accumulators are left as they are (the meter
        works with differences), so a program restart does not lose the count of the running chip."""
        self.io.write(REG_CONFIG, (CFG_ADCRANGE if self.adcrange else 0).to_bytes(2, 'big'))
        self.io.write(REG_SHUNT_CAL, SHUNT_CAL_UNITY.to_bytes(2, 'big'))
        self.io.write(REG_ADC_CONFIG, ADC_CONFIG.to_bytes(2, 'big'))

    def config_readback(self):
        return self._u(REG_CONFIG, 2), self._u(REG_ADC_CONFIG, 2), self._u(REG_SHUNT_CAL, 2)

    def config_ok(self):
        """True while the chip still holds the range written by configure(). A supply dip resets the chip to
        ADCRANGE 0 and clears CHARGE: with the 40.96 mV range in use the current would then read 4 times too
        small without any error."""
        return (self._u(REG_CONFIG, 2) & CFG_ADCRANGE) == (CFG_ADCRANGE if self.adcrange else 0) \
            and self._u(REG_SHUNT_CAL, 2) == SHUNT_CAL_UNITY

    def vbus(self):
        return (self._u(REG_VBUS, 3) >> 4) * VBUS_LSB                           # [V]

    def vshunt(self):
        return signed(self._u(REG_VSHUNT, 3) >> 4, 20) * VSHUNT_LSB[self.adcrange]   # [V]

    def current(self):
        return signed(self._u(REG_CURRENT, 3) >> 4, 20) * self.cur_lsb          # [A], sign as wired

    def temp(self):
        return signed(self._u(REG_DIETEMP, 2), 16) * TEMP_LSB                   # [deg C]

    def charge_raw(self):
        return self._u(REG_CHARGE, 5)                                           # 40 bit register as read

    def diag(self):
        return self._u(REG_DIAG, 2)


def find_device(buses=None, addrs=None, r_shunt=None, i_max=None):
    """First INA228 found: (Ina228, bus number, address) or (None, None, None). Only the two ID registers are
    read at each address."""
    if buses is None:
        buses = BAT_I2C_BUSES
    if buses is None:
        buses = sorted(int(p.rsplit('-', 1)[1]) for p in glob.glob('/dev/i2c-*') if p.rsplit('-', 1)[1].isdigit())
    for b in buses:
        for a in (BAT_ADDRS if addrs is None else addrs):
            try:
                io = LinuxI2C(b, a)
            except (OSError, ImportError):
                continue
            try:
                dev = Ina228(io, r_shunt, i_max)
                if dev.is_ina228():
                    return dev, b, a
            except OSError:
                pass
            io.close()
    return None, None, None


class BatMeter:
    """Reads the chip in a thread and keeps voltage, current, used charge and state of charge.

    m = BatMeter(); m.start()           # m.found is False when no chip answers (everything returns None then)
    m.get_bat()    charge [%] or None   -> rl_ctrl.run_rl(get_bat=...)
    m.get_vbat()   battery voltage [V] or None
    m.get_ibat()   battery current [A] (discharge positive) or None
    m.get_used_mah(), m.get_minutes(), m.snapshot()
    Nothing here raises into the caller; read errors are counted (n_err, last_err). The chip's range is checked
    before every read and written again after a chip reset (n_cfg counts it; the charge lost in between is not
    counted)."""

    def __init__(self, dev=None, cap_mah=None, cells=None, state_file=BAT_STATE_FILE, clock=t.monotonic):
        self.dev = dev
        self.found = dev is not None
        self.where = None                   # (bus, address) when found by scanning
        self.cap = BAT_CAP_MAH if cap_mah is None else float(cap_mah)
        self.cells = BAT_CELLS if cells is None else int(cells)
        self.state_file = state_file
        self.clock = clock
        self.lock = threading.Lock()
        self.v = self.i = self.temp = None
        self.i_avg = None
        self.used_mah = 0.0
        self.soc = None
        self.soc_src = None                 # how the start value was chosen
        self.soc_v = None                   # last voltage-based estimate [%]
        self.diag = None
        self.n_ok = self.n_err = 0
        self.n_cfg = 0                      # times the chip was (re)configured: 1 after a normal start
        self.last_err = ''
        self._soc0 = None
        self._q_last = None
        self._q_acc = 0                     # CHARGE counts since start (unwrapped)
        self._v_init = []
        self._rest_t0 = None
        self._t_ok = None
        self._t_last = None
        self._t_save = None
        self._k = 0
        self._run = False
        self._th = None

    # ---- start / stop ----
    def start(self):
        if self.dev is None:
            self.dev, b, a = find_device()
            self.found = self.dev is not None
            self.where = (b, a) if self.found else None
        if not self.found:
            return False
        self._run = True                                # the chip is configured by the first step()
        self._th = threading.Thread(target=self._loop, name='bat_ina228', daemon=True)
        self._th.start()
        return True

    def stop(self):
        self._run = False
        if self._th is not None:
            self._th.join(1.0)
        self.save_state()

    def _loop(self):
        while self._run:
            try:
                self.step()
            except Exception as e:                      # never let the gauge thread die silently
                self.n_err += 1
                self.last_err = '%s: %s' % (type(e).__name__, e)
            t.sleep(BAT_PERIOD_S)

    # ---- one read ----
    def step(self, now=None):
        """Read the chip once and update the estimates. Returns True on a good read."""
        now = self.clock() if now is None else now
        d = self.dev
        try:
            if not d.config_ok():                       # first read, or the chip was reset (supply dip)
                d.configure()
                self._q_last = None                     # CHARGE restarted: count on from the new value
                self.n_cfg += 1
                if not d.config_ok():
                    raise OSError('configuration not accepted')
                return False                            # values of the new configuration come with the next read
            v = d.vbus()
            i = d.current() * BAT_CUR_SIGN
            q = d.charge_raw()
            temp = d.temp() if self._k % 10 == 0 else self.temp
            diag = d.diag() if self._k % 10 == 0 else self.diag
        except OSError as e:
            self.n_err += 1
            self.last_err = 'read: %s' % e
            return False
        self._k += 1
        if self._q_last is not None:
            self._q_acc += signed(q - self._q_last, Q_BITS)        # also right across a roll-over
        self._q_last = q
        used = self._q_acc * d.cur_lsb * BAT_CUR_SIGN / 3.6         # [mAh]
        dt = 0.0 if self._t_last is None else max(0.0, now - self._t_last)
        self._t_last = now
        if self.i_avg is None:
            i_avg = i
        else:
            a = min(1.0, dt / BAT_IAVG_TAU_S)
            i_avg = self.i_avg + a * (i - self.i_avg)
        v_rest = v + i * BAT_R_PACK_OHM
        soc_v = soc_from_cell_v(v_rest / self.cells)
        if abs(i) < BAT_REST_A:
            if self._rest_t0 is None:
                self._rest_t0 = now
        else:
            self._rest_t0 = None
        resting = self._rest_t0 is not None and now - self._rest_t0 >= BAT_REST_S

        if self._soc0 is None:
            self._v_init.append(soc_v)
            if len(self._v_init) >= 5:                              # about 1 s of readings
                s0, why = initial_soc(sum(self._v_init) / len(self._v_init), self.load_state())
                self._soc0 = s0 + used / self.cap * 100.0           # so that soc = s0 right now
                self.soc_src = why
        soc = None
        if self._soc0 is not None:
            soc = self._soc0 - used / self.cap * 100.0
            if resting and soc_v <= BAT_V_ZONE_LO and soc_v < soc:  # low zone: the voltage wins, downwards only
                self._soc0 -= soc - soc_v
                soc = soc_v
            soc = max(0.0, min(100.0, soc))
        with self.lock:
            self.v, self.i, self.temp, self.diag = v, i, temp, diag
            self.i_avg, self.used_mah, self.soc, self.soc_v = i_avg, used, soc, soc_v
            self._t_ok = now
            self.n_ok += 1
        if soc is not None and (self._t_save is None or now - self._t_save >= BAT_SAVE_S):
            self._t_save = now
            self.save_state()
        return True

    # ---- state file ----
    def load_state(self):
        try:
            with open(self.state_file) as f:
                s = float(json.load(f)['soc'])
            return s if 0.0 <= s <= 100.0 else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save_state(self):
        if self.soc is None or not self.state_file:
            return
        tmp = self.state_file + '.tmp'
        try:
            with open(tmp, 'w') as f:
                json.dump({'soc': round(self.soc, 2), 'v': round(self.v, 3), 'used_mah': round(self.used_mah, 1)}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_file)
        except OSError as e:
            self.last_err = 'state file: %s' % e

    # ---- values for the controller ----
    def fresh(self):
        return self._t_ok is not None and self.clock() - self._t_ok < BAT_STALE_S

    def get_bat(self):
        return self.soc if self.fresh() else None

    def get_vbat(self):
        return self.v if self.fresh() else None

    def get_ibat(self):
        return self.i if self.fresh() else None

    def get_used_mah(self):
        return self.used_mah

    def get_minutes(self):
        """Time left at the average current of the last minute [min], None while that current is too small."""
        if self.soc is None or self.i_avg is None or self.i_avg < 0.3:
            return None
        return self.soc / 100.0 * self.cap / (self.i_avg * 1000.0) * 60.0

    def snapshot(self):
        with self.lock:
            return {'v': self.v, 'i': self.i, 'i_avg': self.i_avg, 'used_mah': self.used_mah, 'soc': self.soc,
                    'soc_v': self.soc_v, 'soc_src': self.soc_src, 'temp': self.temp, 'diag': self.diag,
                    'n_ok': self.n_ok, 'n_err': self.n_err, 'n_cfg': self.n_cfg, 'last_err': self.last_err}
