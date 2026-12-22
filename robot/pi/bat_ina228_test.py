#!/usr/bin/env python3
"""Stand-alone check of the INA228 battery gauge (rl_bat_ina228.py). Read only: nothing is sent to the drives.

  python3 bat_ina228_test.py --selftest          no hardware: fake chip, checks decoding, config words, charge count
  python3 bat_ina228_test.py --scan              look for the chip on every I2C bus, print ids / config / diag
  python3 bat_ina228_test.py --t 30              read for 30 s (default 10) and print voltage, current, mAh, deg C
        --r 0.0005   shunt resistance [Ohm] of the mounted module     --imax 80   largest current [A]
        --bus 1 --addr 0x40   skip the scan

What to look at on the real unit (none of it is verified before the part is there):
  1. ids 0x5449 / 0x228x, MEMSTAT 1, config read back equal to what was written.
  2. Voltage against a multimeter at the battery plug (the gauge and the drives' 0x017 value can then be compared).
  3. Sign: with the robot powered the current must be POSITIVE; if not set BAT_CUR_SIGN = -1.
  4. "charge slope / mean current" must be 1.00 +- 0.02: this confirms equation 7 of the datasheet
     (Charge [C] = CURRENT_LSB x CHARGE) for the conversion settings used here.
  5. Current with everything unplugged behind the shunt = offset (should be a few mA at most).
"""

import argparse
import os
import shutil
import sys
import tempfile
import time

import rl_bat_ina228 as rb


class FakeIna228:
    """Register-level model of the chip for the self-test: read(reg, n) / write(reg, data) like LinuxI2C."""

    def __init__(self, r_true=0.0005):
        self.r = r_true
        self.reg = {rb.REG_CONFIG: 0, rb.REG_ADC_CONFIG: 0xFB68, rb.REG_SHUNT_CAL: 0x1000}
        self.volts, self.amps, self.deg = 24.0, 0.0, 30.0
        self.charge_c = 0.0
        self.q_offset = 0               # added to the CHARGE code (to start near the roll-over)
        self.fail = False

    def lsb(self):
        return rb.VSHUNT_LSB[1 if self.reg[rb.REG_CONFIG] & rb.CFG_ADCRANGE else 0] / self.r

    def advance(self, dt):
        self.charge_c += self.amps * dt

    def write(self, reg, data):
        if self.fail:
            raise OSError('fake bus error')
        self.reg[reg] = int.from_bytes(bytes(data), 'big')

    def read(self, reg, n):
        if self.fail:
            raise OSError('fake bus error')
        if reg == rb.REG_MANF_ID:
            v = 0x5449
        elif reg == rb.REG_DEV_ID:
            v = 0x2281
        elif reg == rb.REG_VBUS:
            v = (int(round(self.volts / rb.VBUS_LSB)) & 0xFFFFF) << 4
        elif reg == rb.REG_CURRENT:
            v = (int(round(self.amps / self.lsb())) & 0xFFFFF) << 4
        elif reg == rb.REG_VSHUNT:
            v = (int(round(self.amps / self.lsb())) & 0xFFFFF) << 4
        elif reg == rb.REG_DIETEMP:
            v = int(round(self.deg / rb.TEMP_LSB)) & 0xFFFF
        elif reg == rb.REG_CHARGE:
            v = (int(round(self.charge_c / self.lsb())) + self.q_offset) & ((1 << 40) - 1)
        elif reg == rb.REG_DIAG:
            v = rb.DIAG_MEMSTAT | rb.DIAG_CNVRF
        else:
            v = self.reg.get(reg, 0)
        return v.to_bytes(n, 'big')


def selftest():
    n_bad = 0

    def check(name, ok, info=''):
        nonlocal n_bad
        n_bad += 0 if ok else 1
        print('  %-4s %s %s' % ('ok' if ok else 'FAIL', name, info))

    def near(a, b, tol):
        return a is not None and abs(a - b) <= tol

    print('self-test (no hardware)')
    check('signed 20 bit', rb.signed(0xFFFFF, 20) == -1 and rb.signed(0x7FFFF, 20) == 524287
          and rb.signed(0x80000, 20) == -524288)
    check('ADC_CONFIG word', rb.ADC_CONFIG == 0xF9E2, '0x%04X' % rb.ADC_CONFIG)
    check('unity calibration', abs(13107.2e6 * rb.VSHUNT_LSB[0] - rb.SHUNT_CAL_UNITY) < 1e-6
          and abs(13107.2e6 * rb.VSHUNT_LSB[1] * 4 - rb.SHUNT_CAL_UNITY) < 1e-6)
    # datasheet example 8.2.2.3: 10 A, 16.2 mOhm -> CURRENT_LSB 19.0735 uA, SHUNT_CAL 4050
    check('datasheet example', int(13107.2e6 * (10.0 / 2 ** 19) * 0.0162) == 4050)
    tab = [rb.soc_from_cell_v(3.2 + 0.001 * k) for k in range(1100)]
    check('voltage table monotonic', all(b >= a for a, b in zip(tab, tab[1:])) and tab[0] == 0.0 and tab[-1] == 100.0)
    check('table points', near(rb.soc_from_cell_v(3.84), 50.0, 1e-9) and near(rb.soc_from_cell_v(3.71), 15.0, 1e-6))
    check('start value rule', rb.initial_soc(55.0, None)[0] == 55.0 and rb.initial_soc(55.0, 42.0)[0] == 42.0
          and rb.initial_soc(55.0, 90.0)[0] == 55.0 and rb.initial_soc(92.0, 60.0)[0] == 92.0
          and rb.initial_soc(12.0, 30.0)[0] == 12.0)

    # range choice and config words
    f = FakeIna228(0.0005)
    d = rb.Ina228(f, r_shunt=0.0005, i_max=80.0)
    d.configure()
    check('range for 0.5 mOhm / 80 A', d.adcrange == 1 and near(d.i_fs, 81.92, 1e-9) and near(d.cur_lsb, 156.25e-6, 1e-12))
    check('config written', d.config_readback() == (rb.CFG_ADCRANGE, 0xF9E2, 4096), str(d.config_readback()))
    check('ids', d.is_ina228())
    d2 = rb.Ina228(FakeIna228(0.001), r_shunt=0.001, i_max=80.0)
    check('range for 1 mOhm / 80 A', d2.adcrange == 0 and near(d2.i_fs, 163.84, 1e-9))

    # decoding
    f.volts, f.amps, f.deg = 23.456, -12.5, -5.0
    check('voltage / negative current / negative temperature',
          near(d.vbus(), 23.456, 2e-4) and near(d.current(), -12.5, 2e-4) and near(d.temp(), -5.0, 8e-3),
          '%.4f V %.4f A %.3f C' % (d.vbus(), d.current(), d.temp()))

    # coulomb count: full pack, 10 A for 0.26 h = 2600 mAh of 5200 -> 50 %
    tmp = tempfile.mkdtemp(prefix='bat_selftest_')
    state = os.path.join(tmp, 'bat_state.json')
    f = FakeIna228(0.0005)
    f.q_offset = (1 << 40) - 2000          # the CHARGE register rolls over during the run
    f.volts, f.amps = 25.2, 0.0
    m = rb.BatMeter(dev=rb.Ina228(f, 0.0005, 80.0), state_file=state)
    now = 0.0
    check('first step configures the chip', m.step(now) is False and m.n_cfg == 1
          and m.dev.config_readback() == (rb.CFG_ADCRANGE, 0xF9E2, 4096))
    for _ in range(6):
        m.step(now)
        now += 0.2
    check('start at 100 %', near(m.soc, 100.0, 1e-6) and m.soc_src == 'voltage', '%s (%s)' % (m.soc, m.soc_src))
    f.amps, f.volts = 10.0, 23.0
    for _ in range(936):                    # 936 s = 0.26 h
        f.advance(1.0)
        now += 1.0
        m.step(now)
    check('2600 mAh used -> 50 %', near(m.used_mah, 2600.0, 0.5) and near(m.soc, 50.0, 0.02),
          '%.1f mAh, %.2f %%' % (m.used_mah, m.soc))
    check('time left', near(m.get_minutes(), 15.6, 0.3), '%.1f min' % m.get_minutes())
    check('state file written (every 60 s)', near(rb.BatMeter(state_file=state).load_state(), m.soc, 3.3))
    # chip reset by a supply dip: range back to the default, CHARGE cleared -> noticed, configured again
    used_before = m.used_mah
    f.reg[rb.REG_CONFIG] = 0
    f.q_offset = -int(round(f.charge_c / f.lsb()))      # CHARGE reads 0 from here on
    r = m.step(now)
    now += 0.2
    m.step(now)
    f.amps = 10.0
    check('chip reset noticed', r is False and m.n_cfg == 2 and near(m.i, 10.0, 1e-3) and near(m.used_mah, used_before, 0.01),
          'n_cfg %d, %.3f A, %.1f mAh' % (m.n_cfg, m.i, m.used_mah))
    f.amps = -4.0                           # charging / regeneration counts back
    for _ in range(90):
        f.advance(1.0)
        now += 1.0
        m.step(now)
    check('negative current counts back', near(m.used_mah, 2500.0, 0.5), '%.1f mAh' % m.used_mah)

    # restart in the flat zone: saved value kept; after a battery swap the voltage decides
    m.save_state()
    f2 = FakeIna228(0.0005)
    f2.volts = 6 * 3.80                     # table says 40 %
    m2 = rb.BatMeter(dev=rb.Ina228(f2, 0.0005, 80.0), state_file=state)
    for k in range(7):
        m2.step(0.2 * k)
    check('restart keeps the saved value', near(m2.soc, m.soc, 0.01) and m2.soc_src == 'saved', '%.1f %% (%s)' % (m2.soc, m2.soc_src))
    f3 = FakeIna228(0.0005)
    f3.volts = 25.2
    m3 = rb.BatMeter(dev=rb.Ina228(f3, 0.0005, 80.0), state_file=state)
    for k in range(7):
        m3.step(0.2 * k)
    check('fresh pack after a swap', near(m3.soc, 100.0, 1e-6), '%.1f %% (%s)' % (m3.soc, m3.soc_src))

    # low zone while resting: the voltage pulls the value down
    f2.volts, f2.amps = 6 * 3.69, 0.5       # table says 10 %
    for k in range(120):
        m2.step(2.0 + k)
    check('low voltage at rest pulls down', near(m2.soc, 10.0, 0.01), '%.1f %%' % m2.soc)

    # bus errors: counted, values go stale, nothing raised
    clk = [1000.0]
    m4 = rb.BatMeter(dev=rb.Ina228(FakeIna228(0.0005), 0.0005, 80.0), state_file=state, clock=lambda: clk[0])
    for k in range(7):
        clk[0] += 0.2
        m4.step()
    ok_before = m4.get_vbat() is not None and m4.get_bat() is not None
    m4.dev.io.fail = True
    r = m4.step()
    clk[0] += rb.BAT_STALE_S + 1.0
    check('bus error handled', ok_before and r is False and m4.n_err == 1 and m4.get_bat() is None and m4.get_vbat() is None)

    # wiring the other way round
    old = rb.BAT_CUR_SIGN
    rb.BAT_CUR_SIGN = -1.0
    f5 = FakeIna228(0.0005)
    f5.volts, f5.amps = 24.0, -8.0
    m5 = rb.BatMeter(dev=rb.Ina228(f5, 0.0005, 80.0), state_file=os.path.join(tmp, 'none.json'))
    for k in range(11):
        f5.advance(1.0)
        m5.step(float(k))
    rb.BAT_CUR_SIGN = old
    check('reversed shunt with BAT_CUR_SIGN -1', near(m5.i, 8.0, 1e-3) and m5.used_mah > 0.0, '%.2f A, %.2f mAh' % (m5.i, m5.used_mah))

    shutil.rmtree(tmp, ignore_errors=True)
    print('self-test %s' % ('PASSED' if n_bad == 0 else 'FAILED (%d)' % n_bad))
    return n_bad == 0


def open_device(args):
    if args.bus is not None:
        dev = rb.Ina228(rb.LinuxI2C(args.bus, args.addr), args.r, args.imax)
        return dev, args.bus, args.addr
    return rb.find_device(r_shunt=args.r, i_max=args.imax)


def scan(args):
    dev, b, a = open_device(args)
    if dev is None:
        print('no INA228 found (buses: /dev/i2c-*, addresses 0x40-0x4F). Is I2C enabled and the chip powered?')
        return False
    m, d = dev.ident()
    print('found on /dev/i2c-%d address 0x%02X: manufacturer 0x%04X, device 0x%04X (INA228: %s)'
          % (b, a, m, d, 'yes' if dev.is_ina228() else 'NO'))
    print('config before: CONFIG 0x%04X  ADC_CONFIG 0x%04X  SHUNT_CAL 0x%04X' % dev.config_readback())
    g = dev.diag()
    print('DIAG_ALRT 0x%04X: MEMSTAT %d (1 = ok), MATHOF %d, CHARGEOF %d'
          % (g, g & 1, (g >> 9) & 1, (g >> 10) & 1))
    print('with R = %.5f Ohm, I max %.0f A: ADCRANGE %d, full scale +-%.1f A, %.2f uA per LSB'
          % (dev.r, args.imax, dev.adcrange, dev.i_fs, dev.cur_lsb * 1e6))
    return True


def watch(args):
    dev, b, a = open_device(args)
    if dev is None or not dev.is_ina228():
        print('no INA228 found')
        return False
    dev.configure()
    cfg = dev.config_readback()
    want = (rb.CFG_ADCRANGE if dev.adcrange else 0, rb.ADC_CONFIG, rb.SHUNT_CAL_UNITY)
    print('/dev/i2c-%d 0x%02X  config %s %s' % (b, a, ['0x%04X' % x for x in cfg], 'ok' if cfg == want else 'NOT as written'))
    time.sleep(0.3)
    t0 = time.monotonic()
    q0 = q_last = dev.charge_raw()
    acc = 0
    rows = []
    print('    t [s]    V [V]     I [A]   used [mAh]   T [C]   cell [V]  table [%]')
    while True:
        now = time.monotonic() - t0
        v, i, q, deg = dev.vbus(), dev.current() * rb.BAT_CUR_SIGN, dev.charge_raw(), dev.temp()
        acc += rb.signed(q - q_last, rb.Q_BITS)
        q_last = q
        mah = acc * dev.cur_lsb * rb.BAT_CUR_SIGN / 3.6
        rows.append((now, v, i, mah))
        print('%9.2f %8.3f %9.3f %12.3f %7.1f %10.3f %10.1f'
              % (now, v, i, mah, deg, v / rb.BAT_CELLS, rb.soc_from_cell_v(v / rb.BAT_CELLS)))
        if now >= args.t:
            break
        time.sleep(0.5)
    dur = rows[-1][0] - rows[0][0]
    i_mean = sum(r[2] for r in rows) / len(rows)
    slope = (rows[-1][3] - rows[0][3]) * 3.6 / dur if dur > 0 else float('nan')
    print('mean current %.3f A, charge slope %.3f A' % (i_mean, slope))
    if abs(i_mean) > 0.2:
        print('charge slope / mean current = %.3f (expected 1.00 +- 0.02 at a steady load)' % (slope / i_mean))
    else:
        print('current too small for the slope check: repeat with the robot powered (steady load)')
    if i_mean < -0.2:
        print('current is negative while discharging: set BAT_CUR_SIGN = -1.0 in rl_bat_ina228.py')
    g = dev.diag()
    print('DIAG_ALRT 0x%04X (MEMSTAT %d, MATHOF %d, CHARGEOF %d)' % (g, g & 1, (g >> 9) & 1, (g >> 10) & 1))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--scan', action='store_true')
    ap.add_argument('--t', type=float, default=10.0)
    ap.add_argument('--r', type=float, default=rb.R_SHUNT_OHM)
    ap.add_argument('--imax', type=float, default=rb.I_MAX_A)
    ap.add_argument('--bus', type=int, default=None)
    ap.add_argument('--addr', type=lambda s: int(s, 0), default=0x40)
    args = ap.parse_args()
    if args.selftest:
        ok = selftest()
    elif args.scan:
        ok = scan(args)
    else:
        ok = watch(args)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
