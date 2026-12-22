#!/usr/bin/env python3
"""Stand-alone check of the INA228 / INA238 battery gauge (rl_bat_ina228.py). Read only: nothing is sent to the drives.

  python3 bat_ina228_test.py --selftest          no hardware: fake chip, checks decoding, config words, charge count
  python3 bat_ina228_test.py --scan              look for the chip on every I2C bus, print ids / config / diag
  python3 bat_ina228_test.py --t 30              read for 30 s (default 10) and print voltage, current, mAh, deg C
        --r 0.0002   shunt resistance [Ohm] of the mounted module     --imax 180   largest current [A]
        --bus 1 --addr 0x45   skip the scan

What to look at on the real unit (none of it is verified before the part is there):
  1. ids 0x5449 / 0x228x (INA228) or 0x238x (INA238, the mounted board), MEMSTAT 1, config read back equal to what was written.
  2. Voltage against a multimeter at the battery plug (the gauge and the drives' 0x017 value can then be compared).
  3. Sign: with the robot powered the current must be POSITIVE; if not set BAT_CUR_SIGN = -1.
  4. INA228 only: "charge slope / mean current" must be 1.00 +- 0.02: this confirms equation 7 of the datasheet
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

GENERIC = (((3.27, 0.0), (3.61, 5.0), (3.69, 10.0), (3.73, 20.0), (3.77, 30.0), (3.80, 40.0), (3.84, 50.0),
            (3.87, 60.0), (3.95, 70.0), (4.02, 80.0), (4.08, 85.0), (4.11, 90.0), (4.15, 95.0), (4.20, 100.0)), 0.0, 5200.0)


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


class FakeIna238(FakeIna228):
    """16 bit registers, no charge register (reads all ones like the real chip)."""

    def lsb(self):
        return rb.VSHUNT_LSB_238[1 if self.reg[rb.REG_CONFIG] & rb.CFG_ADCRANGE else 0] / self.r

    def read(self, reg, n):
        if self.fail:
            raise OSError('fake bus error')
        if reg == rb.REG_DEV_ID:
            v = 0x2381
        elif reg == rb.REG_VBUS:
            v = int(round(self.volts / rb.VBUS_LSB_238)) & 0xFFFF
        elif reg == rb.REG_VSHUNT:
            v = max(-32768, min(32767, int(round(self.amps / self.lsb())))) & 0xFFFF
        elif reg == rb.REG_DIETEMP:
            v = (int(round(self.deg / rb.TEMP_LSB_238)) & 0xFFF) << 4
        elif reg in (rb.REG_CHARGE, 0x09):
            v = (1 << (8 * n)) - 1
        else:
            return super().read(reg, n)
        return v.to_bytes(n, 'big')


def selftest():
    n_bad = 0
    rb.OCV_CELL, rb.BAT_R_PACK_OHM, rb.BAT_CAP_MAH = GENERIC          # not this pack's bat_fit.json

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
    check('table points', near(rb.interp(rb.OCV_CELL, 3.84), 50.0, 1e-9) and near(rb.interp(rb.OCV_CELL, 3.71), 15.0, 1e-6))
    check('0 % at 20.5 V, 100 % at 25.2 V', rb.soc_from_cell_v(20.5 / 6) == 0.0 and rb.soc_from_cell_v(20.6 / 6) > 0.0
          and rb.soc_from_cell_v(4.2) == 100.0, 'plain table there %.2f %%' % rb.zero_level())
    check('limit near the end above the resting table', all(rb.interp(rb.CAP_V, v / 100) >= rb.soc_from_cell_v(v / 600) for v in range(2050, 2521)))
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
        now += 0.25
    check('start at 100 %', near(m.soc, 100.0, 1e-6) and m.soc_src == 'voltage', '%s (%s)' % (m.soc, m.soc_src))
    f.amps, f.volts = 10.0, 23.0
    for _ in range(936):                    # 936 s = 0.26 h
        f.advance(1.0)
        now += 1.0
        m.step(now)
    check('2600 mAh used -> 48.9 % of the charge above 20.5 V', near(m.used_mah, 2600.0, 0.5) and near(m.soc, 48.90, 0.03),
          '%.1f mAh, %.2f %%' % (m.used_mah, m.soc))
    check('time left', near(m.get_minutes(), 14.93, 0.3), '%.1f min' % m.get_minutes())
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
    base = m.used_mah
    for _ in range(90):
        f.advance(1.0)
        now += 1.0
        m.step(now)
    check('negative current counts back', near(m.used_mah, base - 100.0, 0.5), '%.1f -> %.1f mAh' % (base, m.used_mah))

    # restart in the flat zone: saved value kept; after a battery swap the voltage decides
    m.save_state()
    f2 = FakeIna228(0.0005)
    f2.volts = 6 * 3.80                     # table says 40 %
    m2 = rb.BatMeter(dev=rb.Ina228(f2, 0.0005, 80.0), state_file=state)
    for k in range(7):
        m2.step(0.25 * k)
    check('restart keeps the saved value', near(m2.soc, m.soc, 0.01) and m2.soc_src == 'saved', '%.1f %% (%s)' % (m2.soc, m2.soc_src))
    f3 = FakeIna228(0.0005)
    f3.volts = 25.2
    m3 = rb.BatMeter(dev=rb.Ina228(f3, 0.0005, 80.0), state_file=state)
    for k in range(7):
        m3.step(0.25 * k)
    check('fresh pack after a swap', near(m3.soc, 100.0, 1e-6), '%.1f %% (%s)' % (m3.soc, m3.soc_src))

    # low zone while resting: the voltage pulls the value down
    f2.volts, f2.amps = 6 * 3.69, 0.5       # table says 10 %
    for k in range(120):
        m2.step(2.0 + k)
    check('low voltage at rest pulls down', near(m2.soc, rb.soc_from_cell_v(3.69), 0.01), '%.1f %%' % m2.soc)

    # bus errors: counted, values go stale, nothing raised
    clk = [1000.0]
    m4 = rb.BatMeter(dev=rb.Ina228(FakeIna228(0.0005), 0.0005, 80.0), state_file=state, clock=lambda: clk[0])
    for k in range(7):
        clk[0] += 0.25
        m4.step()
    ok_before = m4.get_vbat() is not None and m4.get_bat() is not None
    m4.dev.io.fail = True
    r = m4.step()
    clk[0] += rb.BAT_STALE_S + 1.0
    check('bus error handled', ok_before and r is False and m4.n_err == 1 and m4.get_bat() is None and m4.get_vbat() is None)

    # INA238: the chip on the mounted board
    check('INA238 config word', rb.ADC_CONFIG_238 == 0xF782, '0x%04X' % rb.ADC_CONFIG_238)
    g = FakeIna238(0.0002)
    c = rb.open_chip(g, 0.0002, 180.0)
    check('chip told apart by its id', type(c) is rb.Ina238 and type(rb.open_chip(FakeIna228(), 0.0005, 80.0)) is rb.Ina228)
    c.configure()
    check('INA238 range', c.config_ok() and c.adcrange == 1 and near(c.i_fs, 204.8, 1e-6) and near(c.cur_lsb, 6.25e-3, 1e-9))
    g.volts, g.amps, g.deg = 25.115625, -80.0, -5.0
    check('INA238 decoding', near(c.vbus(), 25.115625, 1e-6) and near(c.current(), -80.0, 4e-3) and near(c.temp(), -5.0, 0.07),
          '%.4f V %.3f A %.3f C' % (c.vbus(), c.current(), c.temp()))
    real = {0x04: b'\x00\x2b', 0x05: b'\x1f\x65', 0x06: b'\x0a\x50', 0x00: b'\x00\x00'}      # raw values of the robot, 2026-12-23
    c0 = rb.Ina238(type('R', (), {'read': lambda s, r, n: real[r]})(), 0.0002, 200.0 * 5)
    check('raw values of the robot', near(c0.vbus(), 25.116, 1e-3) and near(c0.current(), 1.075, 1e-6) and near(c0.temp(), 20.625, 1e-6))

    # supply dip on the INA238: noticed within a few reads, the count goes on
    b = rb.BatMeter(dev=c, state_file=None)
    g.volts, g.amps, now = 24.0, 10.0, 0.0
    for _ in range(900):
        b.step(now)
        now += 0.04
    g.reg[rb.REG_CONFIG], g.reg[rb.REG_ADC_CONFIG] = 0, 0xFB68
    for _ in range(900):
        b.step(now)
        now += 0.04
    check('INA238 count and reset', b.n_cfg == 1 and near(b.used_mah, 200.0, 0.6) and near(b.i, 10.0, 4e-3), '%.2f mAh (200), n_cfg %d' % (b.used_mah, b.n_cfg))

    # whole discharge with load steps: the percentage only falls, is 0 exactly when 20.5 V is reached and stays 0
    g = FakeIna238(0.0002)
    mm = rb.BatMeter(dev=rb.Ina238(g, 0.0002, 180.0), state_file=os.path.join(tmp, 'c.json'))
    rp, true, now, k, seen, t0v = 0.035, 100.0, 0.0, 0, [], None
    ocv = lambda x: 6 * rb.interp([(b, a) for a, b in rb.OCV_CELL], x)
    while true > 0.05 and now < 9000:
        g.amps = 1.1 if (int(now) // 30) % 3 == 0 else 9.0 + 6.0 * ((int(now * 2) % 3) - 1)
        g.volts = ocv(true) - g.amps * rp
        true -= g.amps * 0.1 / 3600.0 / 4.9 * 100.0                  # pack 6 % smaller than the setting
        mm.step(now)
        now += 0.1
        if mm.soc is not None:
            seen.append((now, mm.soc, mm.v_avg, true))
            if mm.v_avg <= 20.5 and t0v is None:
                t0v = (now, mm.soc, true)
        if t0v is not None and now > t0v[0] + 120:
            break
    up = max(b[1] - a[1] for a, b in zip(seen, seen[1:]))
    jump = max(a[1] - b[1] for a, b in zip(seen, seen[1:]))
    check('0 % when 20.5 V is reached', t0v is not None and t0v[1] == 0.0, str(t0v))
    check('0 % stays', seen[-1][1] == 0.0)
    check('no jumps', jump < 1.5, 'largest fall per 0.1 s %.2f %%, largest rise %.2f %%' % (jump, up))
    print('       true charge -> shown: ' + '  '.join('%.0f->%.0f' % (x[3], x[1]) for x in seen[::max(1, len(seen) // 14)]))
    row = rb.BatMeter(state_file=None).log_row()
    check('log row without a sensor', len(row) == 4 and all(x != x for x in row))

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
        dev = rb.open_chip(rb.LinuxI2C(args.bus, args.addr), args.r, args.imax)
        return dev, args.bus, args.addr
    return rb.find_device(r_shunt=args.r, i_max=args.imax)


def scan(args):
    dev, b, a = open_device(args)
    if dev is None:
        print('no INA228 / INA238 found (buses: /dev/i2c-*, addresses 0x40-0x4F). Is I2C enabled and the chip powered?')
        return False
    m, d = dev.ident()
    print('found on /dev/i2c-%d address 0x%02X: manufacturer 0x%04X, device 0x%04X (%s)'
          % (b, a, m, d, dev.name))
    print('config before: CONFIG 0x%04X  ADC_CONFIG 0x%04X  SHUNT_CAL 0x%04X' % dev.config_readback())
    g = dev.diag()
    print('DIAG_ALRT 0x%04X: MEMSTAT %d (1 = ok), MATHOF %d, CHARGEOF %d'
          % (g, g & 1, (g >> 9) & 1, (g >> 10) & 1))
    print('with R = %.5f Ohm, I max %.0f A: ADCRANGE %d, full scale +-%.1f A, %.2f uA per LSB'
          % (dev.r, args.imax, dev.adcrange, dev.i_fs, dev.cur_lsb * 1e6))
    return True


def watch(args):
    dev, b, a = open_device(args)
    if dev is None:
        print('no INA228 / INA238 found')
        return False
    dev.configure()
    print('%s on /dev/i2c-%d 0x%02X  config %s %s' % (dev.name, b, a, ['0x%04X' % x for x in dev.config_readback()],
                                                      'ok' if dev.config_ok() else 'NOT as written'))
    if not dev.has_charge:
        return watch_238(dev, args)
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


def watch_238(dev, args):
    """INA238: read at the gauge's own pace, one printed line per second."""
    time.sleep(0.1)
    t0 = t_line = time.monotonic()
    row, all_i, ah, err = [], [], 0.0, 0
    print('    t [s]    V [V]   I mean     min     max [A]   used [mAh]  T [C]')
    while time.monotonic() - t0 < args.t:
        try:
            row.append((dev.vbus(), dev.current() * rb.BAT_CUR_SIGN))
        except OSError:
            err += 1
        now = time.monotonic()
        if now - t_line >= 1.0 and row:
            i = [x[1] for x in row]
            ah += sum(i) / len(i) * (now - t_line)
            all_i.append(sum(i) / len(i))
            print('%9.2f %8.3f %8.3f %7.3f %7.3f %14.3f %7.1f' % (now - t0, sum(x[0] for x in row) / len(row), all_i[-1], min(i),
                                                               max(i), ah / 3.6, dev.temp()))
            row, t_line = [], now
        time.sleep(rb.BAT_PERIOD_S)
    m = sum(all_i) / max(1, len(all_i))
    sd = (sum((x - m) ** 2 for x in all_i) / max(1, len(all_i))) ** 0.5
    print('mean %.3f A, scatter of the 1 s means %.1f mA, failed reads %d' % (m, sd * 1000, err))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--scan', action='store_true')
    ap.add_argument('--t', type=float, default=10.0)
    ap.add_argument('--r', type=float, default=rb.R_SHUNT_OHM)
    ap.add_argument('--imax', type=float, default=rb.I_MAX_A)
    ap.add_argument('--bus', type=int, default=None)
    ap.add_argument('--addr', type=lambda s: int(s, 0), default=0x45)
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
