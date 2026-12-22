"""Write a settings backup (odrivetool backup-config JSON) to the one connected XDrive Mini, compare, save.

Usage: py xdrive_restore.py <backup.json> <expected node id, e.g. 0x19> [--no-save]
Does NOT reboot the drive and does not request any axis state: nothing moves. Saved start-up options
(encoder offset calibration, closed loop) act at the next power-on.
"""
import json
import math
import sys

import odrive
from odrive.legacy_config import backup_config, restore_config

cfg = json.load(open(sys.argv[1]))
want_id = int(sys.argv[2], 0)
save = '--no-save' not in sys.argv
if cfg.get('axis0.config.can_node_id') != want_id:
    sys.exit("backup holds node id %r, expected 0x%02X" % (cfg.get('axis0.config.can_node_id'), want_id))
d = odrive.find_any(timeout=25)
print("serial %012X  fw %d.%d.%d  vbus %.2f V  axis state %d" % (
    d.serial_number, d.fw_version_major, d.fw_version_minor, d.fw_version_revision, d.vbus_voltage, d.axis0.current_state))
if d.axis0.current_state != 1:
    sys.exit("axis is not idle: nothing written")
errs = restore_config(d, cfg)
print("restore: %d values, %d errors" % (len(cfg), len(errs)))
for e in errs:
    print("  ", e)


def compare(tag):
    now = backup_config(d)
    bad = []
    for k, v in cfg.items():
        w = now.get(k, '<missing>')
        if isinstance(v, float) and isinstance(w, (int, float)):
            same = (math.isinf(v) and math.isinf(w) and (v > 0) == (w > 0)) or abs(v - w) <= 1e-6 * max(1.0, abs(v))
        else:
            same = v == w
        if not same:
            bad.append((k, v, w))
    print("%s: %d of %d values differ" % (tag, len(bad), len(cfg)))
    for k, v, w in bad:
        print("   %s: backup %r, drive %r" % (k, v, w))
    return bad


bad = compare("read back")
if save and not bad:   # read-only properties (anticogging state) show up as restore errors; the read-back decides
    r = d.save_configuration()
    print("save_configuration ->", r)
    compare("after save")
elif save:
    print("NOT saved because of the differences above")
print("axis state %d  axis error 0x%X  node id 0x%02X" % (d.axis0.current_state, d.axis0.error, d.axis0.config.can_node_id))
