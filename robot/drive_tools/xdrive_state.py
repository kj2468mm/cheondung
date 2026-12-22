"""State of the one XDrive Mini on USB (running firmware); optional settings backup and switch to boot mode.

Usage: py xdrive_state.py [--backup <dir>] [--dfu]
  --backup <dir>  write all settings to <dir>/xdrive_node0xNN_<serial>.json (read only on the drive)
  --dfu           set the axis idle and restart the drive into boot mode (the motor is released, nothing moves)
Prints one line "SERIAL <12 hex> NODE 0xNN" for the calling script.
"""
import json
import os
import sys
import time

import odrive
from odrive.legacy_config import backup_config

d = odrive.find_any(timeout=25)
ax = d.axis0
m = ax.motor
serial = '%012X' % d.serial_number
node = ax.config.can_node_id
print('SERIAL %s NODE 0x%02X' % (serial, node))
print('fw %d.%d.%d  vbus %.2f V  user_config_loaded %s' % (d.fw_version_major, d.fw_version_minor, d.fw_version_revision,
                                                           d.vbus_voltage, d.user_config_loaded))
print('axis state %d  errors: axis 0x%X motor 0x%X encoder 0x%X controller 0x%X  encoder ready %s' % (
    ax.current_state, ax.error, m.error, ax.encoder.error, ax.controller.error, ax.encoder.is_ready))
print('pole pairs %d  R %.4f  L %.3e  current_lim %.1f  direction %d  Iq set %.2f meas %.2f' % (
    m.config.pole_pairs, m.config.phase_resistance, m.config.phase_inductance, m.config.current_lim, m.config.direction,
    m.current_control.Iq_setpoint, m.current_control.Iq_measured))
c = ax.controller.config
print('pos_gain %.1f  vel_gain %.5f  vel_integrator_gain %.3f  vel_limit %.1f  encoder msg %d ms  heartbeat %d ms' % (
    c.pos_gain, c.vel_gain, c.vel_integrator_gain, c.vel_limit, ax.config.can_encoder_rate_ms, ax.config.can_heartbeat_rate_ms))
if '--backup' in sys.argv:
    out = os.path.join(sys.argv[sys.argv.index('--backup') + 1], 'xdrive_node0x%02X_%s.json' % (node, serial))
    cfg = backup_config(d)
    with open(out, 'w') as f:
        json.dump(cfg, f, indent=1, sort_keys=True)
    print('settings backup: %d values -> %s' % (len(cfg), out))
if '--dfu' in sys.argv:
    ax.requested_state = 1
    time.sleep(0.5)
    if ax.current_state != 1:
        sys.exit('axis did not go idle (state %d): not switching to boot mode' % ax.current_state)
    try:
        d.enter_dfu_mode()
    except Exception as ex:  # the device disappears while answering
        print('boot mode requested (%s)' % type(ex).__name__)
