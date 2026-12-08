# Controller <-> robot link (read 2026-12-09 from the local copies)

Sources: cheondung_versions\v53_ctrl_v51_tilt_speed\quad-ctrl_v51_index.html (controller page v51, newest local copy),
cheondung_pi_rl\esp32_bridge\main.py (XIAO ESP32C3, MicroPython, bridge v2), Documents\Arduino\quad_bridge_nu40\
quad_bridge_nu40.ino (NU40DK nRF52840 drop-in replacement, 2026-12-03). Documents\Arduino\quad_bridge\quad_bridge.ino
is a 4-line "NOT USED" stub. Which bridge board is on the robot now (ESP32C3 or NU40DK) is not known here - ask KJ.

- phone page (Web Bluetooth, Nordic UART service 6E400001, device name "QUAD") --BLE--> bridge --UART 115200--> Pi
  (bridge TX -> Pi pin 29 GPIO5 RXD3, bridge RX <- Pi pin 7 GPIO4 TXD3).
- phone -> bridge: "m,vx,vz,vr,tr,tp,ty,a,h\n" (9 integers) at 30 Hz, write without response, 20-byte chunks.
- bridge -> Pi: "<m,vx,vz,vr,tr,tp,ty,a,h*CS\n" at 30 Hz always (CS = XOR of body, 2 hex); all zero 600 ms after the
  last phone line or on disconnect. No clamps in the bridge (limits on the Pi).
- Pi -> bridge -> phone (BLE notify 6E400003, lines not parsed in the bridge, max 128 B):
  <T,err,bat,vx_mm,vz_mm,vbat,heat*CS> 5 Hz status, <E,code,text*CS> stop / error (codes 0-9), <O,vx_mm,vy_mm*CS> old odometry.
- The page also has a phone camera preview + recorder (getUserMedia) and a service worker (sw.js); no geolocation,
  no device orientation, no RSSI use.
- Distance / direction to the phone (KJ asked 12-09): the link is BLE only, no Wi-Fi between phone and robot.
  RSSI of the connection can be read on the NU40DK (Bluefruit connection RSSI) but not in MicroPython on the ESP32C3
  and not in the web page; BLE gives no direction. See the chat answer of 12-09; nothing implemented.
