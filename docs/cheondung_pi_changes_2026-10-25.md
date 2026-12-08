# Cheondung Raspberry Pi code changes (2026-10-19 to 10-25)

Base file: `/home/pi/Downloads/can_do_lg_sync.py` (commit `308c3a8` → `290379b` → later manual edits). This is the earlier inverse-kinematics gait code.
Controller: `kj2468mm/quad-ctrl` v29 (VX ±350, BOOST 500, VZ 150, VR 45, TR 20, TP 14, TY 21, TILT_FULL 0.125 s, YAW_FULL 0.3 s, jump button a=1)

## A. Confirmed applied (Pi file of 10-19 09:04)
- 1083 `axl_x = 301.5/2` — half of the full 301.5 mm between front and rear hips (the old 301.5 was a factor-2 error)
- 1085 `axl_z = 99/2` — half of the full 99 mm between left and right hips
- 1259 `warm_cache` `range(1, 251)` — L_MAX 200 plus margin
- 88 `LIM` `tr 20, tp 14, ty 21` (typo ty 121 fixed), `vr 30`
- 1425 `TR_MAX, TP_MAX, TY_MAX = 20, 14, 21`

## B. The three places still to be matched
- Controller VR_MAX went up to 45 → check that the Pi `LIM 'vr'` is 45 or more (30 on 10-19)
- Controller VX 350 / BOOST 500, VZ 150 → fine with the Pi `LIM vx 600, vz 300`
- The ESP32 bridge has no value limits

## C. Proposed, not confirmed as applied
- `POSE_V_MAX` 400 → about 1100 (needed for TILT_FULL 0.125 s to take effect)
- Clean-up file `can_do_lg_sync_clean.py`: removes 10 unused functions (do_tilt, gait_c, gait_l, wait_legs, wait_arrive, leg_targets, read_pos, rot_delta, test_seq, cmd_touch) and variables. It also removes axl_y, addc and `addc = c['a']` in `update_cmd`, which D and F below need again

## D. Slope CoM correction (`corr_update`, CARA 2.0 method)
- `axl_y = 60` (CoM height above the hip plane)
- h = pre_y + ad_y + axl_y, tx = h·tan θ/cos φ, tz = −h·tan φ, add_x = _cx, add_z = _cz·_sg
- IMU_SR = −1, IMU_SP = −1 (IMU: pitch negative when the front goes down, roll negative when turning to the right)
- The shift is applied only with four feet on the ground (`if not any(in_swing)`); COM_RATE_WALK while walking
- Filter: COM_FC / COM_FC_WALK. In simulation the angle-only method wants 0.1–0.15 Hz (0.2 and above falls over when pushed, 1 Hz and above diverges)
- The angular-rate term (rotation of the leg length) went wild on the robot → removed; to be reconsidered after checking the signs
- Stop during a jump: `if not any(in_swing) and st != ST_JUMP:`

## E. CAN robustness
- Lines 9–14: `ip link set` through subprocess with a 3 s timeout, `restart-ms 100` added (the program must not hang when the driver hangs)
- `can_sender`: `can1.send(msg, timeout=0.01)` + CanError handling (the send thread must not die)
- 10-22: can1 RX/TX 0 and `ip link` hanging → solved by a reboot, cause unknown (`journalctl -k -b -1`)

## F. Jump (`ST_JUMP`)
- State `ST_JUMP = 3`, constants JUMP_ACT 1, JUMP_DOWN −50, JUMP_UP 50 (cut at about +45 by the knee limit, 40 recommended), JUMP_RES 4, JUMP_HOLD 0.15, JUMP_TOL 0.10 turn, JUMP_T_MAX 0.6
- `pos_msg` records `last_tgt[node]`
- Dedicated socket `_knee_bus` for knee 0x009, `knee_poll()`, `knees_arrived()`
- `jump_tick`: height n → −50 (pose_follow) → hold → +50 (JUMP_RES) → knees arrived or timeout → n (JUMP_RES; 0.3 s recommended after a timeout)
- `timeline_tick`: starts on a rising edge of `a` with ST_IDLE, mode 0 and no motion command; other inputs are ignored during ST_JUMP
- `update_cmd` needs `addc = c['a']`

## G. Diagnosis and plotting (optional)
- `plot_send()` over UDP + `plot_view.py` (pyqtgraph, one row per value)
- `iq_watch(PLOT_LEG)`: knee Iq at 50 Hz on its own socket, lift / iq / swing printed together
- `diag_can.py`: passive CAN monitor (heartbeat, axis errors, bus load)
