"""MKS XDrive Mini in STM32 DFU (boot) mode: probe / dump / flash the custom firmware .bin.

Uses the DfuSe helper that comes with the installed odrive package (no extra tool).
  probe  <bin>            read only: memory layout, OTP, dump the whole flash, compare with the .bin
  flash  <bin> [--keep]   erase (all sectors; --keep = only the sectors the firmware uses, settings stay),
                          write, verify, start the firmware
The dump goes to --dump <file> (probe) so the old contents (firmware + settings pages) are kept.
"""
import argparse
import hashlib
import sys
import time

import usb.core
from odrive.dfuse.DfuDevice import DfuDevice

BASE = 0x08000000


def find():
    backend = None
    try:
        import libusb_package
        backend = libusb_package.get_libusb1_backend()
    except ModuleNotFoundError:
        pass
    devs = list(usb.core.find(idVendor=0x0483, idProduct=0xDF11, find_all=True, backend=backend))
    if len(devs) != 1:
        sys.exit("expected exactly one STM32 BOOTLOADER device, found %d" % len(devs))
    d = devs[0]
    print("device: serial %s  bus %s addr %s" % (d.serial_number, d.bus, d.address))
    return d


def sectors_for(dfu, data):
    out = []
    for s in dfu.memories['Internal Flash']['sectors']:
        a0, a1 = s['addr'] - BASE, s['addr'] - BASE + s['len']
        if a0 < len(data):
            chunk = data[a0:a1]
            out.append((s, chunk + b'\xff' * (s['len'] - len(chunk))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('probe', 'flash'))
    ap.add_argument('bin')
    ap.add_argument('--dump')
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--serial')
    a = ap.parse_args()
    data = open(a.bin, 'rb').read()
    print("firmware file: %d bytes, md5 %s" % (len(data), hashlib.md5(data).hexdigest()))
    sp, pc = int.from_bytes(data[0:4], 'little'), int.from_bytes(data[4:8], 'little')
    print("vector table: stack 0x%08X reset 0x%08X" % (sp, pc))
    if not (0x20000000 <= sp <= 0x20020000 and BASE <= pc < BASE + len(data)):
        sys.exit("this does not look like a firmware image for 0x08000000")
    dev = find()
    if a.serial and dev.serial_number != a.serial:
        sys.exit("serial number differs from --serial")
    dfu = DfuDevice(dev)
    dfu.init()
    for name, mem in dfu.memories.items():
        ss = mem['sectors']
        print("memory %-16s %d sectors, 0x%08X .. 0x%08X" % (name, len(ss), ss[0]['addr'], ss[-1]['addr'] + ss[-1]['len'] - 1))
    flash = dfu.memories['Internal Flash']['sectors']
    print("flash sector sizes [KiB]:", [s['len'] // 1024 for s in flash])

    if a.mode == 'probe':
        if 'OTP Memory' in dfu.memories:
            dfu.select_memory('OTP Memory')
            dfu.clear_status()
            otp = dfu.read_sector(dfu.memories['OTP Memory']['sectors'][0])
            print("OTP first 32 bytes:", ' '.join('%02X' % x for x in bytes(otp[:32])))
        dfu.select_memory('Internal Flash')
        dfu.clear_status()
        img = b''
        for i, s in enumerate(flash):
            d = bytes(dfu.read_sector(s))
            used = len(d.rstrip(b'\xff'))
            print("  sector %2d 0x%08X %4d KiB: %6d bytes used, md5 %s" % (i, s['addr'], s['len'] // 1024, used, hashlib.md5(d).hexdigest()[:8]))
            img += d
        if a.dump:
            open(a.dump, 'wb').write(img)
            print("flash dump written:", a.dump, len(img), "bytes, md5", hashlib.md5(img).hexdigest())
        same = img[:len(data)] == data
        print("firmware area equals the file:", same)
        if not same:
            n = sum(1 for x, y in zip(img[:len(data)], data) if x != y)
            first = next(i for i, (x, y) in enumerate(zip(img[:len(data)], data)) if x != y)
            print("  differing bytes: %d of %d, first at 0x%08X" % (n, len(data), BASE + first))
            print("  device vector table: stack 0x%08X reset 0x%08X" % (int.from_bytes(img[0:4], 'little'), int.from_bytes(img[4:8], 'little')))
        return

    touched = sectors_for(dfu, data)
    erase = [s for s, _ in touched] if a.keep else flash
    dfu.select_memory('Internal Flash')
    dfu.clear_status()
    t0 = time.time()
    for i, s in enumerate(erase):
        print("erasing sector %d/%d (0x%08X)" % (i + 1, len(erase), s['addr']), flush=True)
        dfu.erase_sector(s)
    for i, (s, d) in enumerate(touched):
        print("writing sector %d/%d (0x%08X)" % (i + 1, len(touched), s['addr']), flush=True)
        dfu.write_sector(s, d)
    ok = True
    for i, (s, d) in enumerate(touched):
        got = bytes(dfu.read_sector(s))
        same = got == d
        ok = ok and same
        print("verify sector %d/%d (0x%08X): %s" % (i + 1, len(touched), s['addr'], "ok" if same else "MISMATCH"), flush=True)
    print("done in %.1f s, verify %s" % (time.time() - t0, "OK" if ok else "FAILED"))
    if not ok:
        sys.exit("verification failed: the firmware is NOT started, the board stays in boot mode")
    dfu.jump_to_application(BASE)
    print("firmware started (jump to 0x%08X)" % BASE)


if __name__ == '__main__':
    main()
