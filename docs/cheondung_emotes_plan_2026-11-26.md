# Cheondung — three gestures (emotes): motions and how to apply them (2026-11-26)

Motions that look friendly to people. The example poses were computed with the URDF meshes (inverse kinematics, joint limits, leg–body collisions, centre of mass against the support polygon) and drawn as pictures (cheondung_emote1_wave.png, cheondung_emote1_wave_higher.png, cheondung_emote2_bow.png, cheondung_sit_folded.png, cheondung_sit_rec1.png). Joint angles follow the URDF (0 = CAD standing pose, hip − = thigh forward, knee + = knee bent, roll + = foot to the left).

Order of work (KJ 14:04): refine walking → train and implement tilt → gestures.

## 1. Greeting (glad to see you) — one-shot motion (changed by KJ 13:33, option B fixed 14:01)
- Sequence: move the front left foot (FL) under the body centre line while raising the chest by 10° → lift the front right foot (FR) high → wave left and right 2–3 times with the FR roll joint → put it down → back to the four-foot stance.
- Fixed pose (option B): body height 0.25 m, body 5 cm back and 2 cm to the left, chest up 10° (pitch −10°). FL roll −27° / hip +12° / knee −14°, 1.5 cm from the centre line (exactly 0 would hit the roll limit of −35°). FR hip −109° (thigh just short of touching the body) / knee −43° (near the extension limit of −44°). Foot tip 42 cm above the floor.
- Wave: FR roll ±23° (from −31° the thigh touches the body), foot tip height 38–44 cm, about 6 cm left and right.
- Three-foot support (FL in the middle + RL + RR): centre-of-mass margin 7.4 cm.
- Moving FL to the middle is one step (lift and place): first shift the body 3 cm back and 1 cm right so FR, RL and RR carry it (margin 3.2 cm with FL lifted) → lift FL 4 cm → midpoint (5 cm high) → land in the middle → shift the body and raise the chest.
- Alternatives: A level body, foot tip at 35 cm; C chest 21° (maximum, joint limits from 24°), 49 cm — B was chosen because of the higher rear-leg load and concern about a shaking foot tip. The first idea (level chest, body 0.235 m) reached 26–33 cm.

## 2. Play bow + hip wiggle (let's play / excited) — one-shot motion
- Bend the front legs to lower the chest with the hips high → wiggle the hips quickly left and right 3 times → stand up.
- Values fixed for training (all four feet in place, no steps): body pitched forward 24°, height 0.21 m. FL/FR hip −21° knee +62°, RL/RR hip −18° knee −20°. Wiggle = body rotation of ±6° about the front hips (hips move about 3 cm sideways), half period 0.25 s.
- (The variant in the picture with the front feet 7 cm further forward works up to 22° but needs front steps, so it is left out of training.)
- Because of the roll friction and backlash (about 7.7°), amplitude and speed are to be tuned on the robot.

## 3. Sit (waiting / attention) — held motion (KJ: hold until released) — dog-style sit "recommendation 1" fixed 15:36
- Start sitting → hold the sitting pose (no time limit) → on release the same motion backwards (stand up and spread the feet).
- Fixed pose: body pitched back 39° (nose up), height 0.190 m. Rear foot links flat on the floor (−0.8°), rear legs folded hip −35° knee +30°, front legs nearly vertical hip +41° knee −30°. Floor contacts: front feet + rear foot links (about 11.6 cm) + rear shanks + rump. Hip modules and thighs stay clear.
  - The foot link follows the thigh direction (parallel linkage), so with the foot flat the hip angle follows from the body angle and the folding is done by the knee. The knee stops at +30–34° because the shank reaches the floor first (it cannot go to the joint limit of +68°).
  - Centre-of-mass margin 12.0 cm (with the rump) / 2.2 cm (without). When pushed backwards the rump carries it.
  - Static torque (load sharing with minimum τ²: rump 37 %, front feet 42 %, rear feet 21 %): at most 1.4 N·m (front knee). Worst case with no load on the rump: rear roll 2.6 N·m (≈3.1 A), rear hip 2.3 N·m, rear knee 2.0 N·m — about 15 % of the 20 A limit.
- Motion into the sit (2.6 s, all checked with the URDF: feet fixed between steps, joint limits, leg–body and front–rear leg collisions, floor penetration ≤ 3 mm):
  1. Gather the feet with two diagonal steps: FL back + RR forward by 12.2 cm (0.1–0.5 s, feet lifted 4 cm) → FR back + RL forward by 12.2 cm (0.7–1.1 s). Fore–aft foot spacing 30.2 cm → 5.7 cm. Gathered pose: body 0.215 m, chest up 12°, margin 2.8 cm.
  2. Sit back with the rear foot tips in place: body 21° → 30° (1.6 s, 2.0 s); at 30° the rear foot links are flat and the rear shanks land (margin 2.9 cm). In between (12° → 30°) the centre of mass passes behind the rear foot tips for a short "dropping" phase (statically unstable, passed dynamically as a dog does).
  3. Lean back to 39° while the rump lands (2.6 s).
- Reference keyframes (joint roll / hip / knee in °, body x / z in m, pitch in °; x relative to the start pose): S_SWA 0.3 s, S_PAIRA 0.55 s, S_SWB 0.9 s, S_GATHER 1.15 s, S_BACKMID 1.6 s, S_BACK 2.0 s, S_SIT 2.6 s (values in emote_mdp.py). Final body position x −0.106 m.
- The earlier idea (half sit at 28°, rump 6.6 cm above the floor, feet in place) was replaced.
- Possible extensions: shaking hands while sitting, lifting a front foot while sitting.

## Training preparation (on the PC 2026-11-26 14:10, sit update 15:55; training comes after tilt)
- Files: emote_mdp.py (reference motions, commands, rewards), emote_env_cfg.py, task Isaac-Velocity-Emote-StudentRL-Cheondung, runner cheondung_emote_student_rl. The smoke test (256 envs, 3 iterations) is queued after the tilt smoke test (20261126_1700_00z_smoke_emote) and runs with the updated sit.
- Environment: the S2R8 student environment (actuator model, delay, randomization) + flat ground. Observations = the same terms as walking, with 7 gesture commands in place of the velocity commands [one-hot 3, phase, sin(π·phase), cos(π·phase), hold] → 49 per step, student 50 steps = 2450. The zero vector means standing still.
- Reference motions (keyframes + cosine interpolation): greeting 6.6 s (with the step), bow 3.3 s, sit 2.6 s timeline (phase = how far seated, 1 while held, backwards on release) + hold (in training a random hold of 3.5–10 s, then release). 0.5–2.5 s of standing between gestures; probabilities greeting 0.4 / bow 0.3 / sit 0.3.
- Rewards: joint angle tracking (σ 0.15 rad, 2.0), body tilt (σ 0.1, 1.0), height (σ 2 cm, 1.0), yaw (σ 0.08, 0.5), position (σ 3 cm, 0.5), lifting feet as in the reference (FL step and FR lift in the greeting, two diagonal steps in the sit, +0.5), lifting a foot that should stay down (while the body is at rest) −1, foot slip −0.5, horizontal velocity −0.5, contacts / smoothness / joint limits / leg–body clearance / fall (same values as walking).
- Seated phase (sit timeline ≥ 1.5 s): no penalty for rear shank contact (undesired_contacts_emote) and no episode end on rump (body) contact (base_contact_unless_seated; the name base_contact is kept because the disturbance curriculum counts falls by that name). Thigh, hip and front shank contacts are always penalized.
- Disturbances: force pulses up to 25 N for 0.1–1 s every 4–9 s + velocity kicks every 8–12 s, with a curriculum.
- Starting point: walking 25398 → `scripts/cheondung_make_tilt_init.py --cmd_dim 7` (command inputs filled with 0, so at the start it equals the standing walking policy). Critic from the smoke-test checkpoint.

## How to apply (proposal)
- One gesture policy (commands as above). A one-shot motion runs phase 0 → 1 and ends standing; the sit holds the seated pose while the hold flag is on and stands up when it goes off. The Pi builds the same command vector from its clock and the buttons.
- Pi: state machine WALK / TILT / EMOTE. A gesture starts only at rest (velocity command 0); other inputs are locked during a one-shot motion; afterwards the walking policy returns automatically. Abort on fall detection (rump contact and a large pitch while seated must not count as a fall). Several policies are loaded and share the observation history.
- Controller: three buttons (greeting, play, sit toggle). Proposal without a protocol change, reusing the `a` field — a=1 jump (existing), 2 greeting (pulse), 3 play bow (pulse), 4 sit (4 as long as the toggle is on, 0 on release). Long press of 0.5 s and lock as for the jump.

## On hold
- Standing on two feet for 30 s: torque, joint range and speed allow it, but the feet are points, so fore–aft balance needs constant small steps, and the knee backlash of about 5° is an obstacle. Decide after a simulation test. The safe alternative is lifting a front foot while sitting.
