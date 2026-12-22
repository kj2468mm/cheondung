# Cheondung — Pi → ESP32 → controller telemetry (RL33 / quad-ctrl v50 / ESP32 main.py v2)

> **Changes since then (RL64, controller v70; written 2026-12-23).** The text below describes RL33. New since then:
>
> - **Error numbers (RL54):** E0 stopped / ok, E1 battery low, E2 drive fault, E3 sensor data missing, E4 fall, E5 start refused because the body is tilted, E6 start refused because sensor data is missing, E7 start-up check, E8 scan after homing. E2, E3, E6, E7 and E8 send one line per failing part (`k/N ...`).
> - **Warnings (RL53):** `<W,code,text*CS>`; they never stop the robot. W1 heat warning, W2 heat high, W3 load while standing still, W4 joint away from its target for 20 s, W5 homing refused because the robot is not stopped, W6 homing result differs from the previous one (RL63).
> - **Phase line (RL46):** `<P,phase,2*CS>` twice a second: 0 start-up, 1 running, 2 stopped, 3 ready (start refused for the tilt). The `2` marks the error numbers above. Since RL64 two more fields: `<P,phase,2,charge,minutes*CS>`, charge in % (0 % = 20.5 V) and minutes left at the average load, `-1` = unknown.
> - **Stop reason (RL62):** the E0 text is `stopped: body button` or `stopped: controller`.
> - **Status line:** the charge field is filled since RL64 (`-1` without the current sensor); an 8th field, the load while standing still in %. The heat watch covers all 12 drives (RL49): warning / high at 6 / 8 A for hip-roll, 10 / 13 A for hip-pitch and knee.
> - **Controller commands** in field `a`: 7 start (only in phase 3), 8 stop, 9 homing (only in phase 2).
> - The controller page shows a green bar when W3 or W4 is over. It decides that itself: no such line for 12 s while status lines arrive.

## Paths

- **Controller → Pi (unchanged):**
  - The page writes plain lines `m,vx,vz,vr,tr,tp,ty,a,h\n` to RX 6e400002.
  - The ESP32 (MicroPython main.py, XIAO ESP32-C3, name QUAD) frames them as `<…*CS>` and sends them to the Pi UART (/dev/ttyAMA3, 115200) at 30 Hz.
- **Pi → controller (main.py v2):**
  - The ESP32 reads Pi UART lines from `<` to `\n`.
  - It forwards them unparsed as 20-byte notifications on TX 6e400003.
  - The page (onTel) joins the pieces at `\n`.

All Pi lines use `<body*CS>\n`, where CS = XOR of the body characters as 2 hex digits.

## Line types

| line | sent by | when | fields |
|---|---|---|---|
| `<T,err,bat,vx_mm,vz_mm,vbat_cV,heat*CS>` | rl_ctrl.status_line | 5 Hz while the policy runs (TEL_EVERY 10)<br>once after each stop<br>after every send_err in can_do_rl_f | err code (0 ok)<br>bat % (-1 = not measured)<br>leg odometry vx forward / vz left [mm/s]<br>vbat = battery (ODrive bus) voltage in 0.01 V, -1 unknown (RL31)<br>heat = hottest knee drive in % of HEAT_I_HIGH², -1 unknown (RL33)<br>Older lines have 5 (RL30) or 6 (RL31) fields |
| `<E,code,text*CS>` | rl_ctrl.report, can_do_rl_f.send_err, HeatWatch | each stop or refusal (3×)<br>start-up check failing (every 2 s)<br>failed scan (every 2 s)<br>heat warning (on a level rise, then every 10 s) | code<br>reason text (ASCII, no `, * < >`, ≤ 80 chars since RL32) |
| `<O,vx_mm,vy_mm*CS>` | RL21–RL29 only | replaced by T in RL30 | the controller still parses it |

Codes:

| code | meaning |
|---|---|
| 0 | normal stop / check ok |
| 1 | battery low |
| 2 | drive fault |
| 3 | sensor data missing (RL32 names the stale IMU streams and encoder nodes, e.g. `IMU gyro/euler 0x014 FL_hip`) |
| 4 | fall |
| 5 | start refused |
| 6 | start-up actuator check failing |
| 7 | error scan after homing failed |
| 8 | knee heat warning (warning only) |
| 9 | knee heat high (warning only) |

## Knee heat warning (RL33)

- Added after a knee drive died following a sprint (2026-12-01).
- **Iq source:** IQ_LOG 'knee' requests Get_Iq (0x014) from the 4 knee drives every 2 ticks (25 Hz each).
- **Estimate:** HeatWatch keeps a first-order I² estimate per drive.
  - h += (Iq² − h)·dt/HEAT_TAU, with HEAT_TAU = 60 s.
  - I_rms = √h.
- **Levels:**
  - Warning (code 8) from HEAT_I_WARN = 10 A rms.
  - High (code 9) from HEAT_I_HIGH = 13 A rms.
  - Each level clears below 85 % of its threshold.
  - A level is resent every 10 s while it holds.
  - Warnings only: the robot keeps walking.
- **Thresholds are first guesses.** Firmware 0.5.1 cannot report temperature over CAN, and the XDrive Mini may have no FET thermistor. Tune them with temperature measurements after long walks. The `heat` log key and the iq_* log arrays (knee currents) hold the data for that.

## Controller v50 display

- **Status line end:** `err 0` or `err E<n>` (red when set), then `bat 76% 21.7V`, `bat 21.7V` or `bat --`, then `heat N%`.
  - The battery text turns orange below 20.5 V; the Pi stops at VBAT_CUT 20.0 V.
  - The heat text turns orange from 59 % (the warning level) and red at 100 %.
- **Walk pad speed:** comes from T lines (or old O lines).
- **E-line banner:**
  - Red for codes 1–7 and 9 (vibrates, tap to close).
  - Orange for 6 s for code 8.
  - Grey for 4 s for code 0.
  - Codes 8 and 9 do not change err.

## Battery

- **Voltage (RL31):**
  - `bat_low()` in can_do_rl_f reads the ODrive bus voltage (cmd 0x017) every 10 s and keeps the last value in `_vb_v`.
  - `get_vbat()` returns it and is passed to `run_rl(..., get_vbat=get_vbat)`.
  - It fills the 6th field and the T line after each send_err.
- **Charge % placeholder:**
  - `run_rl(..., get_bat=None)` fills the bat field. It stays -1 until there is real battery tracking (a 6S voltage-to-% curve, or a coulomb counter).

## Files

- **ESP32:** `robot/bridge_esp32/main.py` (v2)
  - The original is `main_v1_before_notify.py`.
  - The 1 s print shows `up` (lines forwarded) and `drop` counts.
- **`Documents\Arduino\quad_bridge\quad_bridge.ino`:** unused. It was written before the real bridge was found, and it does not frame commands for the Pi.
