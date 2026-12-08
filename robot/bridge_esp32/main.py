# XIAO ESP32C3 - BLE to UART bridge for the quadruped
#
#   phone  --BLE(NUS)-->  ESP32C3  --UART 115200-->  Raspberry Pi
#   phone  <--BLE notify--  ESP32C3  <--UART--       Raspberry Pi   (v2, 2026-12-01)
#
#   phone sends : "m,vx,vz,vr,tr,tp,ty,a,h\n"   (plain integers)
#   ESP32 sends : "<m,vx,vz,vr,tr,tp,ty,a,h*CS\n" at TX_HZ, always
#   Pi sends    : "<...*CS\n" lines (RL30: <T,err,bat,vx_mm,vz_mm*CS> status, <E,code,text*CS> errors)
#   ESP32 sends them on to the phone as notifications on the TX characteristic (6E400003),
#   NOTIFY_CHUNK bytes each; the page joins the pieces at '\n'. The lines are not parsed here.
#
#   D6 = GPIO21 = TX  ->  Pi pin 29 (GPIO5, RXD3)
#   D7 = GPIO20 = RX  <-  Pi pin 7  (GPIO4, TXD3)
#
# Save as main.py on the board.

import bluetooth
import struct
import time
from machine import UART, Pin
from micropython import const

# ---- config ------------------------------------------------------
NAME    = 'QUAD'
BAUD    = const(115200)
PIN_TX  = const(21)          # D6
PIN_RX  = const(20)          # D7
TX_HZ   = const(30)
LINK_TIMEOUT_MS = const(600)   # zero everything if the phone goes quiet
NOTIFY_CHUNK = const(20)       # bytes per notification (ATT MTU 23 - 3, works with every phone)
PI_LINE_MAX  = const(128)      # longer lines from the Pi are dropped

# no value clamps here -- limits live on the Pi (parse_line LIM)

# ---- BLE irq codes ----------------------------------------------
_IRQ_CENTRAL_CONNECT    = const(1)
_IRQ_CENTRAL_DISCONNECT = const(2)
_IRQ_GATTS_WRITE        = const(3)

_FLAG_WRITE    = const(0x0008)
_FLAG_WRITE_NR = const(0x0004)
_FLAG_NOTIFY   = const(0x0010)

_UART_UUID = bluetooth.UUID('6E400001-B5A3-F393-E0A9-E50E24DCCA9E')
_TX_CHAR = (bluetooth.UUID('6E400003-B5A3-F393-E0A9-E50E24DCCA9E'),
            _FLAG_NOTIFY,)
_RX_CHAR = (bluetooth.UUID('6E400002-B5A3-F393-E0A9-E50E24DCCA9E'),
            _FLAG_WRITE | _FLAG_WRITE_NR,)
_UART_SERVICE = (_UART_UUID, (_TX_CHAR, _RX_CHAR,),)

_ADV_FLAGS         = const(0x01)
_ADV_NAME_COMPLETE = const(0x09)
_ADV_UUID128       = const(0x07)


def adv_payload(name, uuid):
    p = bytearray()

    def add(t, v):
        p.extend(struct.pack('BB', len(v) + 1, t))
        p.extend(v)

    add(_ADV_FLAGS, struct.pack('B', 0x06))
    add(_ADV_NAME_COMPLETE, name.encode())
    add(_ADV_UUID128, bytes(uuid))
    return p


class Bridge:

    def __init__(self):
        self.uart = UART(1, baudrate=BAUD,
                         tx=Pin(PIN_TX), rx=Pin(PIN_RX),
                         timeout=5)

        self.v = [0] * 9           # m vx vz vr tr tp ty a h
        self.buf = b''
        self.last_rx = 0
        self.linked = False

        self.pbuf = b''            # bytes from the Pi not yet ending in '\n'
        self.n_up = 0              # lines from the Pi sent on to the phone (for the 1 s print)
        self.n_drop = 0            # lines from the Pi dropped (no phone, too long, notify error)

        self.ble = bluetooth.BLE()
        self.ble.active(True)
        self.ble.irq(self._irq)
        ((self.h_tx, self.h_rx),) = self.ble.gatts_register_services(
            (_UART_SERVICE,))
        self.ble.gatts_set_buffer(self.h_rx, 128, True)
        self.conn = set()
        self._adv = adv_payload(NAME, _UART_UUID)
        self._advertise()

    # -------- BLE --------
    def _advertise(self):
        self.ble.gap_advertise(100_000, adv_data=self._adv)

    def _irq(self, event, data):
        if event == _IRQ_CENTRAL_CONNECT:
            ch, _, _ = data
            self.conn.add(ch)
            self.linked = True
            self.last_rx = time.ticks_ms()

        elif event == _IRQ_CENTRAL_DISCONNECT:
            ch, _, _ = data
            self.conn.discard(ch)
            self.linked = False
            self.v = [0] * 9
            self._advertise()

        elif event == _IRQ_GATTS_WRITE:
            ch, attr = data
            if attr == self.h_rx:
                self.buf += self.ble.gatts_read(self.h_rx)
                if len(self.buf) > 256:
                    self.buf = b''
                while b'\n' in self.buf:
                    line, self.buf = self.buf.split(b'\n', 1)
                    self._take(line)

    # -------- parse from phone --------
    def _take(self, line):
        try:
            p = line.strip().decode().split(',')
        except Exception:
            return
        if len(p) != 9:
            return
        try:
            v = [int(x) for x in p]
        except Exception:
            return


        self.v = v
        self.last_rx = time.ticks_ms()

    # -------- build frame for the Pi --------
    @staticmethod
    def _frame(v):
        body = '%d,%d,%d,%d,%d,%d,%d,%d,%d' % tuple(v)
        c = 0
        for ch in body:
            c ^= ord(ch)
        return '<%s*%02X\n' % (body, c)

    # -------- lines from the Pi -> phone (notify) --------
    def _notify(self, line):
        if not self.conn:
            self.n_drop += 1
            return
        try:
            for ch in self.conn:
                for i in range(0, len(line), NOTIFY_CHUNK):
                    self.ble.gatts_notify(ch, self.h_tx, line[i:i + NOTIFY_CHUNK])
            self.n_up += 1
        except Exception:
            self.n_drop += 1            # the phone did not enable notifications, or the link just dropped

    def _from_pi(self):
        n = self.uart.any()
        if not n:
            return
        d = self.uart.read(n)
        if not d:
            return
        self.pbuf += d
        while b'\n' in self.pbuf:
            line, self.pbuf = self.pbuf.split(b'\n', 1)
            i = line.find(b'<')                 # skip anything before the frame start
            if i < 0:
                continue
            line = line[i:]
            if len(line) + 1 > PI_LINE_MAX:
                self.n_drop += 1
                continue
            self._notify(line + b'\n')
        if len(self.pbuf) > PI_LINE_MAX:        # no '\n' for too long: start over
            self.pbuf = b''
            self.n_drop += 1

    # -------- main loop --------
    def run(self):
        period = 1000 // TX_HZ
        nxt = time.ticks_ms()
        blink = 0

        while True:
            now = time.ticks_ms()

            if time.ticks_diff(now, self.last_rx) > LINK_TIMEOUT_MS:
                if self.v != [0] * 9:
                    self.v = [0] * 9

            try:
                self.uart.write(self._frame(self.v))
            except Exception:
                pass

            try:
                self._from_pi()
            except Exception:
                self.pbuf = b''

            blink += 1
            if blink >= TX_HZ:
                blink = 0
                print(self._frame(self.v).strip(),
                      'link' if self.linked else 'idle',
                      'up', self.n_up, 'drop', self.n_drop)

            nxt = time.ticks_add(nxt, period)
            d = time.ticks_diff(nxt, time.ticks_ms())
            if d > 0:
                time.sleep_ms(d)
            else:
                nxt = time.ticks_ms()


if __name__ == '__main__':
    Bridge().run()
