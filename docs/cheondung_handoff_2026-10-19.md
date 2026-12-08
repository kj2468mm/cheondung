# Cheondung work handoff (2026-10-19)

A new session reads this document first and continues from it. It summarizes the conversation and work of the previous cloud session. It describes the earlier inverse-kinematics (IK) gait code, before the reinforcement-learning policy.

## Working rules (asked by the user)
- Answers in Korean. **Code comments and output strings in English only.**
- Formulas in normal notation, and below that in the syntax of the Hangul (HWP) equation editor.
- Every change of the controller (index.html) raises the version shown in its UI. **Now v14**, next change v15.
- Commit to git before changing Raspberry Pi code; ask the user before running it or restarting the service.
- When a unit or limit changes, check **all three places together: controller → ESP32 → Raspberry Pi** (a missing ESP32 limit once cost a long search).

## System
- Raspberry Pi 4B, user `pi`, main code `/home/pi/Downloads/can_do_lg_sync.py` (git, first commit `308c3a8`, 1658 lines). Autostart by `quad.service`.
- can1 250k: 12 motors (MKS XDrive Mini, custom ODrive 0.5.x firmware). `idl = 0x010~0x017` (hip/knee), `sidl = 0x018, 0x019, 0x020, 0x021` (roll).
- can0 500k: MW-AHRS IMU (now **mounted upright**). sync 0x33 acc/1000 g, 0x34 gyr/10 °/s, 0x35 ang/100 °.
- Controller: phone web app on GitHub Pages `https://kj2468mm.github.io/quad-ctrl/` (repository `kj2468mm/quad-ctrl`, direct push worked). → BLE → ESP32C3 (MicroPython `esp32_bridge.py`, now **no value limits**, only the 600 ms link timeout is kept) → UART `/dev/ttyAMA3` 115200 → Pi `parse_line` (`LIM vx 600, vz 300, vr 20, tr 15, tp 7, ty 12`).
- Controller values now: VX ±300, BOOST 500/300, VZ_MAX 250, VR 20, WALK_UP 0.17 s / WALK_DN 0.42 s, TILT_FULL 0.3 s.

## Firmware / protocol notes
- CANSimple dispatches 0x002~0x018 only. 0x00F sets vel_limit only; there is no command that changes gains.
- **0x00C (Set_Input_Pos) has no DLC check → always send 8 bytes `<fhh` (pos, vel_ff=0, torque_ff=0).** With 4 bytes the trailing garbage enters as feed-forward and can cause shaking → helper `pos_msg(node, pos)` introduced.
- Reboot 0x016, Clear_Errors 0x018 (no data). Example: `cansend can1 216#`.
- After homing the axes are in TRAP_TRAJ (3,5); after the default pose in PASSTHROUGH (3,1).

## Main code structure (latest __9_ plus later edits)
- Two coordinate layers: base `state_x/y/z[4]` + correction `add_x/y/z[4]` (absolute offset, 0 = none). `leg_to_3d` records the base only (sent at once before `TL_RUN`); `out_legs()` at the end of the tick does base+add → `_ik_send` (IK, clamps when out of range and prints `reach`) → CAN.
- Master timeline, TICK 0.02 s: `update_cmd()` → `timeline_tick(tl_t)` → `corr_update()` (empty hook) → `out_legs()`. The dt of `gait_tick` is fixed to TICK.
- States: ST_WALK (owned by gait_tick until it settles); a walk input first returns to the neutral pose (seg_*) and then starts the gait; ST_TILT / ST_IDLE follow smoothly with `pose_follow` (first-order follow τ 0.05 s, speed cap 400 mm/s).
- Gait: `GAIT_T 0.7, DUTY 0.65, L_MAX 200, V_SLEW 400, W_SLEW 90, PH_OFF (0,.5,.5,0)`. Speed cap = L_MAX/(DUTY·GAIT_T). 35 ticks is odd, so pair B is off by half a tick → 0.72/0.68 recommended, or snap at touchdown.
- `warm_cache()` covers 1~160 only → with L_MAX 200, `range(1,221)` recommended.
- `gait_l` uses try/finally (leg_state=1 even after an exception).

## In progress / next
1. Connect the PC as a local Claude desktop job → create an ed25519 key on the PC → register the public key on the Pi (the user types the password himself).
2. Replace the motor check loop before the first homing (now: does RTR 0x014 answer) by an **error check**: heartbeat 0x001 (`<IBBBB` axis_err, state, motor/encoder/controller flag) + RTR 0x003 (motor err) + RTR 0x004 (encoder err). An answer with an error counts like no answer (retry, one beep). A draft `node_check(node)` exists.
3. Find the cause of the shaking: whether the 8-byte 0x00C is applied; if needed send only when the value changes.
4. On hold: the IMU-based CoM shift (com_x/com_z) was **removed completely at the user's request**. To come back later through the add_* layer in `corr_update()`. CoM height estimate: about 10 mm above the joint plane (CAD); 60 mm was to be used as the test value.
5. To check: the CAD distance between front and rear hips is 301.5 mm, but `leg_mount` in the code uses ±axl_x (= ±301.5), i.e. 603 mm → may affect turning and pitch tilt.

## Separate tools (outputs)
- `motor_reboot.py`: reboot / clear errors / check answers of the can1 motors (`--check`, `--clear`, `--legs`, `--wait`).
- Visualization artifacts: gait_tick simulator, IMU correction concept, CoM shift correction, Trot Overlap Timeline.
