"""Boot-mode test of the flash write protection of an XDrive Mini (STM32F405).

Writes 4 zero bytes WITHOUT erasing to an unused (0xFF) spot at the end of firmware sector 5 (protected when
nWRP bits 0-5 are 0) and to the start of the unused sector 6 (never protected), reads both back, then erases
sector 6 again. A protected sector must refuse the write or keep 0xFF.
Usage: py xdrive_wrp_test.py <libusb-1.0.dll> <serial>
"""
import sys

import usb.backend.libusb1
import usb.core
from odrive.dfuse.DfuDevice import DfuDevice, DfuError

dll, serial = sys.argv[1], sys.argv[2]
backend = usb.backend.libusb1.get_backend(find_library=lambda x: dll)
devs = [d for d in usb.core.find(idVendor=0x0483, idProduct=0xDF11, find_all=True, backend=backend) if d.serial_number == serial]
if len(devs) != 1:
    sys.exit("device %s not found in boot mode" % serial)
dfu = DfuDevice(devs[0])
dfu.init()
dfu.select_memory('Internal Flash')
dfu.clear_status()


def read(addr, n=16):
    dfu._expect_state([], [__import__('odrive.dfuse.DfuDevice', fromlist=['DfuState']).DfuState.DFU_IDLE,
                           __import__('odrive.dfuse.DfuDevice', fromlist=['DfuState']).DfuState.DFU_DOWNLOAD_IDLE], "not idle")
    dfu._set_address(addr)
    dfu._abort()
    d = bytes(dfu._read(0, n))
    dfu._abort()
    return d


def try_write(name, addr):
    before = read(addr)
    if before != b'\xff' * 16:
        print("%s 0x%08X: not empty (%s), skipped" % (name, addr, before.hex(' ')))
        return
    try:
        dfu._set_address(addr)
        dfu._write(0, [0, 0, 0, 0])
        dfu._expect_state([__import__('odrive.dfuse.DfuDevice', fromlist=['DfuState']).DfuState.DFU_DOWNLOAD_BUSY],
                          [__import__('odrive.dfuse.DfuDevice', fromlist=['DfuState']).DfuState.DFU_DOWNLOAD_IDLE], "write refused")
        res = "write accepted"
    except DfuError as ex:
        res = "write REFUSED (%s)" % (ex,)
        dfu.clear_status()
    except usb.core.USBError as ex:
        res = "write REFUSED (USB error %s)" % ex
        dfu.clear_status()
    dfu.clear_status()
    after = read(addr)
    print("%s 0x%08X: %s; bytes after: %s -> %s" % (name, addr, res, after[:8].hex(' '),
                                                  "CHANGED (not protected)" if after != before else "unchanged (protected)"))


try_write("firmware sector 5 (tail)", 0x0803FFF0)
try_write("unused sector 6 (start) ", 0x08040000)
dfu.clear_status()
dfu._erase(0x08040000)
print("sector 6 erased again:", read(0x08040000)[:8].hex(' '))
