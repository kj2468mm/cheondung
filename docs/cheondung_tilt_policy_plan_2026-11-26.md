# Cheondung tilt (posture) policy — design and preparation (2026-11-26)

KJ's requirement: train it new, separate from the walking policy. It holds against external forces while following the tilt commands of the former IK code, keeps the height, and switches between walking and tilt from the remote as freely and quickly as the IK code did.

## Commands (same as tilt mode m = 1 of controller v37)
- roll ±20°, pitch ±14°, yaw ±21°, height ±30 mm (slider h, in units of 1/10 mm)
- roll / pitch 0 → maximum in 0.125 s, yaw in 0.3 s; released, they return to 0 at the same rate. The training range is ×1.1.
- Yaw is relative to the body heading when the tilt starts, height relative to the standing height (0.245 m). With the feet fixed the posture follows from the joint angles, so no extra sensor is needed.
- Height + = body up (confirmed by KJ). The angle signs are trained assuming the right-hand rule and matched in the controller after seeing the result (KJ's decision).

## Environment (tilt_env_cfg.py, tilt_mdp.py — on the PC)
- The S2R8 student environment as it is (actuator load friction, backlash, delay, IMU offset, motor-side encoders, gain / inertia randomization) + flat ground.
- Observations: the same terms as walking, with 4 tilt commands in place of the 3 velocity commands → 46 per step. Policy 5 steps = 230, student 50 steps = 2300, privileged 13 (velocity, foot contacts, posture error, push active).
- Rewards: tilt tracking (gravity direction, σ 0.08 rad, 2.0), yaw (σ 0.1, 1.0), height (σ 2 cm, 1.0), position hold (σ 5 cm, 0.5), horizontal velocity −1, foot lift −1 per foot, foot slip −0.5, thigh and other contacts −1, action rate / acceleration / torque / joint limits / leg–body clearance (same values as walking), fall −10.
- Disturbances: velocity kicks every 6–10 s, force pulses up to 40 N (z 10 N) for 0.1–2 s (long pushes included) at 3–8 s intervals, raised by a curriculum when falls are rare.
- Ready for switching: random start pose (joints ±0.15 rad, joint speeds ±1 rad/s, body tilt ±0.1 rad) → takes over right after walking stops. For tilt → walking the Pi returns the tilt command to 0 and then hands over.

## Training — start from the walking checkpoint (KJ's proposal, 11:28)
- Instead of from scratch (teacher → distillation → student RL, three stages), the walking student policy is the starting point and only one student RL stage is trained (Isaac-Velocity-Tilt-StudentRL-Cheondung).
- `scripts/cheondung_make_tilt_init.py`: walking actor input 2250 → 2300. Weights of the proprioceptive terms are kept; the velocity command block (50×3) is replaced by a zero-filled tilt command block (50×4) → at the start it behaves exactly like "the walking policy with a stop command". Action noise std 0.2.
- The critic has a different input and starts new (the initial critic of the smoke-test checkpoint). Early on the critic is barely trained, so adaptive KL (0.01) limits the change of the actor.
- Advantages: it already knows balance, push response and the real actuator behaviour, and the common origin makes the switch natural. Caution: the walking policy tends to take a step when pushed hard → tuned with the foot-lift cost (one step is allowed for very hard pushes).
- Start checkpoint: compare 25398 / 26400 / 28100 in a standing push test (flat, zero velocity, push 1.0) and pick one. If they are close, 25398, which is proven on the robot.

## Pi side (next stage)
- Load two policy npz files and switch by the controller's m value. Both policies share the observation history.
- Walking → tilt: switch at once when the velocity command is 0. Tilt → walking: ramp the tilt command to 0, switch when |tilt| < 3° and the height is close.

## Status
- 11:20 environment files in place, 11:35 init script in place (added to the autoq whitelist). Around 16:35 three standing push tests and a smoke test (StudentRL task, 256 envs, 3 iterations) ran automatically. Full training after KJ's approval.
