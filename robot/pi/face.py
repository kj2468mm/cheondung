#!/usr/bin/env python3
"""Cheondung face: eyes-only expressions on the 3.5" ILI9488 SPI display (480 x 320, KMRTM35018-SPI) with the
XPT2046 resistive touch.

Minimal wiring (F2, KJ 2026-11-28: eyes + touch only): 9 wires to the Pi, 8 of them in the top header block.
/boot/firmware/config.txt:  dtoverlay=spi3-2cs,cs0_pin=22,cs1_pin=17   and I2C1 off (comment out
dtparam=i2c_arm=on: SPI3 uses GPIO2 / GPIO3). Reboot -> /dev/spidev3.0 (display), /dev/spidev3.1 (touch).
  Pi pin 3  GPIO2 SPI3 MOSI  -> SDI(MOSI) + T_DIN      (jumper the two on the display side)
  Pi pin 4  5 V              -> VCC
  Pi pin 5  GPIO3 SPI3 SCLK  -> SCK + T_CLK            (jumper the two on the display side)
  Pi pin 9  GND              -> GND
  Pi pin 11 GPIO17 SPI3 CE1  -> T_CS
  Pi pin 13 GPIO27           -> D/C
  Pi pin 15 GPIO22 SPI3 CE0  -> CS
  Pi pin 17 3.3 V            -> RESET + LED            (reset by software command, backlight always on)
  Pi pin 28 GPIO1 SPI3 MISO  -> T_DO                   (the only SPI3 MISO pin)
  not connected: SDO(MISO) (the ILI9488 does not release it and would corrupt the touch data), T_IRQ (touch is
  detected by polling the XPT2046 pressure)
Pins used by can_do_rl_f.py and left alone: GPIO4/5 (UART3, ESP32), GPIO12 (buzzer), GPIO23/24 (button).

Run:   python3 face.py              demo: idle blinks and glances, expressions in turn, touch -> happy
       python3 face.py happy        hold one expression (neutral happy sad angry surprised sleepy focused)
       python3 face.py --preview    render every expression to face_<name>.png (no hardware needed)
Module: f = Face(); f.start(); f.set('sad'); f.set('happy', hold=2.0); ...; f.stop()
"""

import math
import random
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

FACE_VER = 'F2'
W, H = 480, 320
SPI_BUS = 3
SPI_HZ = 24_000_000         # lower (16e6, 8e6) if the picture shows noise: GPIO2/3 carry the I2C pull-ups
TOUCH_HZ = 1_000_000
PIN_DC = 27
PIN_RST = None              # GPIO for RESET, None = RESET tied to 3.3 V (software reset)
TOUCH_Z_MIN = 80            # XPT2046 pressure (Z1) above this = pressed
LED_PIN = None              # GPIO for the backlight (on / off), None = LED wired to 3.3 V
MADCTL = 0x28               # landscape, BGR order; 0xE8 = rotated 180 deg; xor 0x08 if red and blue are swapped
FPS = 30
TAU = 0.08                  # expression change time constant [s]
EYE_COLOR = (0, 220, 255)
BG = (0, 0, 0)
EYE_DX = 105                # eye centre offset from the screen centre [px]
EYE_Y = 160
BLINK_EVERY = (2.5, 6.0)    # [s]
BLINK_DUR = 0.16            # [s]
GLANCE_EVERY = (1.5, 4.0)   # [s]
GLANCE_RANGE = (28, 12)     # max gaze offset x, y [px]

# eye shape: w, h [px], r corner radius [px], lid_in / lid_out = top lid down to this fraction of h at the inner /
# outer edge (angry / sad / sleepy), smile = bottom crescent rising this fraction of h (happy ^ ^)
EXPR = {
    'neutral':   dict(w=110, h=150, r=34, lid_in=0.0, lid_out=0.0, smile=0.0),
    'happy':     dict(w=120, h=125, r=55, lid_in=0.0, lid_out=0.0, smile=0.55),
    'sad':       dict(w=110, h=135, r=30, lid_in=0.05, lid_out=0.45, smile=0.0),
    'angry':     dict(w=115, h=135, r=26, lid_in=0.50, lid_out=0.05, smile=0.0),
    'surprised': dict(w=135, h=175, r=67, lid_in=0.0, lid_out=0.0, smile=0.0),
    'sleepy':    dict(w=115, h=150, r=34, lid_in=0.62, lid_out=0.62, smile=0.0),
    'focused':   dict(w=125, h=80, r=22, lid_in=0.0, lid_out=0.0, smile=0.0),
}
KEYS = ('w', 'h', 'r', 'lid_in', 'lid_out', 'smile')


def draw_eye(d, cx, cy, p, blink, side):
    """One eye; side -1 = left eye (inner edge on its right), +1 = right eye."""
    w, h = p['w'], max(6.0, p['h'] * blink)
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    d.rounded_rectangle([x0, y0, x1, y1], radius=max(1.0, min(p['r'], h / 2 - 0.5, w / 2 - 0.5)), fill=EYE_COLOR)
    li, lo = p['lid_in'] * h, p['lid_out'] * h
    if li > 0.5 or lo > 0.5:  # slanted top lid
        yl, yr = (y0 + lo, y0 + li) if side < 0 else (y0 + li, y0 + lo)
        d.polygon([(x0 - 4, yl), (x1 + 4, yr), (x1 + 4, y0 - 80), (x0 - 4, y0 - 80)], fill=BG)
    if p['smile'] > 0.01:  # bottom crescent
        top = y1 - p['smile'] * h
        d.ellipse([x0 - 0.3 * w, top, x1 + 0.3 * w, top + 1.4 * h], fill=BG)


def render(p, blink=1.0, gx=0.0, gy=0.0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    for side in (-1, 1):
        draw_eye(d, W / 2 + side * EYE_DX + gx, EYE_Y + gy, p, blink, side)
    return np.asarray(img, dtype=np.uint8)


class ILI9488:
    """ILI9488 over 4-wire SPI: 18-bit colour (3 bytes per pixel, upper 6 bits used)."""

    INIT = [
        (0xE0, [0x00, 0x03, 0x09, 0x08, 0x16, 0x0A, 0x3F, 0x78, 0x4C, 0x09, 0x0A, 0x08, 0x16, 0x1A, 0x0F]),
        (0xE1, [0x00, 0x16, 0x19, 0x03, 0x0F, 0x05, 0x32, 0x45, 0x46, 0x04, 0x0E, 0x0D, 0x35, 0x37, 0x0F]),
        (0xC0, [0x17, 0x15]),               # power control 1
        (0xC1, [0x41]),                     # power control 2
        (0xC5, [0x00, 0x12, 0x80]),         # VCOM
        (0x36, [MADCTL]),                   # memory access control
        (0x3A, [0x66]),                     # 18 bit / pixel
        (0xB0, [0x00]),                     # interface mode
        (0xB1, [0xA0]),                     # frame rate 60 Hz
        (0xB4, [0x02]),                     # 2-dot inversion
        (0xB6, [0x02, 0x02, 0x3B]),         # display function
        (0xB7, [0xC6]),                     # entry mode
        (0xF7, [0xA9, 0x51, 0x2C, 0x82]),   # adjust control 3
    ]

    def __init__(self):
        import spidev
        import RPi.GPIO as GPIO
        self.GPIO = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(PIN_DC, GPIO.OUT)
        if PIN_RST is not None:
            GPIO.setup(PIN_RST, GPIO.OUT, initial=GPIO.HIGH)
        if LED_PIN is not None:
            GPIO.setup(LED_PIN, GPIO.OUT, initial=GPIO.HIGH)
        self.spi = spidev.SpiDev()
        self.spi.open(SPI_BUS, 0)
        self.spi.max_speed_hz = SPI_HZ
        self.spi.mode = 0
        if PIN_RST is not None:
            GPIO.output(PIN_RST, 0)
            time.sleep(0.02)
            GPIO.output(PIN_RST, 1)
            time.sleep(0.15)
        self.cmd(0x01)                      # software reset
        time.sleep(0.15)
        for c, data in self.INIT:
            self.cmd(c, data)
        self.cmd(0x11)                      # sleep out
        time.sleep(0.12)
        self.cmd(0x29)                      # display on
        time.sleep(0.02)

    def cmd(self, c, data=None):
        self.GPIO.output(PIN_DC, 0)
        self.spi.writebytes([c])
        if data:
            self.GPIO.output(PIN_DC, 1)
            self.spi.writebytes2(bytes(data))

    def blit(self, arr, x0, y0):
        """Write an (h, w, 3) uint8 RGB block at (x0, y0)."""
        h, w = arr.shape[:2]
        x1, y1 = x0 + w - 1, y0 + h - 1
        self.cmd(0x2A, [x0 >> 8, x0 & 0xFF, x1 >> 8, x1 & 0xFF])
        self.cmd(0x2B, [y0 >> 8, y0 & 0xFF, y1 >> 8, y1 & 0xFF])
        self.cmd(0x2C)
        self.GPIO.output(PIN_DC, 1)
        self.spi.writebytes2(np.ascontiguousarray(arr).tobytes())

    def close(self):
        self.blit(np.zeros((H, W, 3), np.uint8), 0, 0)
        if LED_PIN is not None:
            self.GPIO.output(LED_PIN, 0)
        self.spi.close()
        pins = [PIN_DC] + [p for p in (PIN_RST, LED_PIN) if p is not None]
        self.GPIO.cleanup(pins)


class Touch:
    """XPT2046 on SPI3 CE1, T_IRQ not wired: pressed = pressure Z1 above TOUCH_Z_MIN.
    read() -> raw (x, y) 0..4095 or None."""

    def __init__(self):
        import spidev
        self.spi = spidev.SpiDev()
        self.spi.open(SPI_BUS, 1)
        self.spi.max_speed_hz = TOUCH_HZ
        self.spi.mode = 0

    def pressed(self):
        return self._ch(0xB0) > TOUCH_Z_MIN

    def _ch(self, c):
        r = self.spi.xfer2([c, 0, 0])
        return ((r[1] << 8) | r[2]) >> 3

    def read(self):
        if not self.pressed():
            return None
        xs = sorted(self._ch(0xD0) for _ in range(5))
        ys = sorted(self._ch(0x90) for _ in range(5))
        return xs[2], ys[2]

    def close(self):
        self.spi.close()


class Face:
    def __init__(self, touch=True):
        self.lcd = ILI9488()
        self.touch = Touch() if touch else None
        self.cur = dict(EXPR['neutral'])
        self.name = 'neutral'
        self.base = 'neutral'
        self.hold_until = 0.0
        self.gx = self.gy = 0.0
        self.gx_t = self.gy_t = 0.0
        now = time.monotonic()
        self.next_blink = now + random.uniform(*BLINK_EVERY)
        self.blink_t0 = -1.0
        self.next_glance = now + random.uniform(*GLANCE_EVERY)
        self.prev = np.zeros((H, W, 3), np.uint8)
        self.lcd.blit(self.prev, 0, 0)
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def set(self, name, hold=None):
        """Change the expression; with hold [s] it returns to the previous one afterwards."""
        if name not in EXPR:
            raise ValueError(f'unknown expression {name}')
        with self.lock:
            if hold is None:
                self.base = name
                self.hold_until = 0.0
            else:
                self.hold_until = time.monotonic() + hold
            self.name = name

    def _blink(self, now):
        if self.blink_t0 < 0 and now >= self.next_blink:
            self.blink_t0 = now
        if self.blink_t0 < 0:
            return 1.0
        a = (now - self.blink_t0) / BLINK_DUR
        if a >= 1.0:
            self.blink_t0 = -1.0
            self.next_blink = now + random.uniform(*BLINK_EVERY)
            return 1.0
        return 1.0 - math.sin(math.pi * a)

    def _push(self, img):
        diff = np.any(img != self.prev, axis=2)
        for xa, xb in ((0, W // 2), (W // 2, W)):  # one block per eye half
            sub = diff[:, xa:xb]
            rows, cols = np.nonzero(sub.any(axis=1))[0], np.nonzero(sub.any(axis=0))[0]
            if rows.size == 0:
                continue
            y0, y1, x0, x1 = rows[0], rows[-1] + 1, xa + cols[0], xa + cols[-1] + 1
            self.lcd.blit(img[y0:y1, x0:x1], int(x0), int(y0))
        self.prev = img

    def step(self, dt):
        now = time.monotonic()
        with self.lock:
            if self.hold_until and now >= self.hold_until:
                self.hold_until = 0.0
                self.name = self.base
            target = EXPR[self.name]
        a = 1.0 - math.exp(-dt / TAU)
        for k in KEYS:
            self.cur[k] += (target[k] - self.cur[k]) * a
        if now >= self.next_glance:
            self.gx_t = random.uniform(-GLANCE_RANGE[0], GLANCE_RANGE[0]) if random.random() < 0.7 else 0.0
            self.gy_t = random.uniform(-GLANCE_RANGE[1], GLANCE_RANGE[1]) if random.random() < 0.5 else 0.0
            self.next_glance = now + random.uniform(*GLANCE_EVERY)
        g = 1.0 - math.exp(-dt / 0.05)
        self.gx += (self.gx_t - self.gx) * g
        self.gy += (self.gy_t - self.gy) * g
        if self.touch is not None and self.touch.pressed() and self.name != 'happy':
            self.set('happy', hold=1.5)
        self._push(render(self.cur, self._blink(now), self.gx, self.gy))

    def _run(self):
        dt = 1.0 / FPS
        t_last = time.monotonic()
        while self.running:
            now = time.monotonic()
            self.step(max(now - t_last, 1e-3))
            t_last = now
            time.sleep(max(0.0, dt - (time.monotonic() - now)))

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(1.0)
        if self.touch is not None:
            self.touch.close()
        self.lcd.close()


def preview():
    for name, p in EXPR.items():
        Image.fromarray(render(p)).save(f'face_{name}.png')
        print('saved', f'face_{name}.png')


if __name__ == '__main__':
    if '--preview' in sys.argv:
        preview()
        sys.exit(0)
    face = Face()
    face.start()
    print(f'face {FACE_VER}: SPI{SPI_BUS} {SPI_HZ / 1e6:.0f} MHz, Ctrl+C to stop')
    try:
        if len(sys.argv) > 1:
            face.set(sys.argv[1])
            while True:
                time.sleep(1.0)
        else:
            order = ['neutral', 'happy', 'neutral', 'surprised', 'sad', 'neutral', 'angry', 'focused', 'sleepy']
            i = 0
            while True:
                face.set(order[i % len(order)])
                print('expression', order[i % len(order)])
                i += 1
                time.sleep(4.0)
    except KeyboardInterrupt:
        pass
    finally:
        face.stop()
