# Reading list for Cheondung training (2026-12-09)

KJ asked what could help the quadruped training. RoDIC lab (Keimyung Univ., rodic.kmu.ac.kr, Prof. S.Y. Yoo) was
checked through a fetch agent: publications are mostly underwater walking robots (Crabster CR200), humanoid safety
projects, a quadruped autonomous-driving track award; no RL-locomotion / sim-to-real / perceptive papers, no code.
Not directly useful for training; they have quadrupeds, a treadmill and a 4x RTX PRO 6000 server, and work with
Sehoon Ha's group (Georgia Tech).

Papers from Claude's memory (titles to be verified before citing; not looked up on 12-09):
- Rudin et al. 2022, "Learning to Walk in Minutes Using Massively Parallel Deep RL" - base of the Isaac Lab setup, terrain curriculum.
- Hwangbo et al. 2019, "Learning agile and dynamic motor skills for legged robots" - actuator network for sim-to-real.
- Lee et al. 2020, "Learning quadrupedal locomotion over challenging terrain" - teacher-student, blind.
- Kumar et al. 2021, "RMA: Rapid Motor Adaptation" - adaptation module from history.
- Ji et al. 2022, "Concurrent Training of a Control Policy and a State Estimator" - also the speed curriculum baseline in LP-ACRL.
- Margolis & Agrawal 2022, "Walk These Ways" - gait / foot clearance / swing commands as policy inputs.
- Nahrendra et al. 2023, "DreamWaQ" (KAIST) - blind terrain awareness from proprioception.
- Miki et al. 2022, "Learning robust perceptive locomotion for quadrupedal robots in the wild" - noisy height map + belief encoder.
- Agarwal et al. 2022, "Legged Locomotion in Challenging Terrains using Egocentric Vision" - depth image + GRU, closest to our depth plan.
- Cheng et al. 2023, "Extreme Parkour with Legged Robots"; Zhuang et al. 2023, "Robot Parkour Learning" - depth student distillation.
- Ha et al. 2024, "Learning-based legged locomotion: state of the art and future perspectives" (survey).
- Li, Li, Hutter 2026, LP-ACRL (arXiv 2601.17428) - see lp_acrl_notes.md.

## To do when idle (KJ 2026-12-09 05:35)
After the pending reports are done and there is spare time: look for usable material from
- ETH ANYmal work (KJ wrote "eta 애니멀"; RSL / Hutter group and related),
- KAIST DRCD lab (Hae-Won Park) and KAIST RAI lab (Jemin Hwangbo, RaiSim).
Report what applies to Cheondung (actuator model / sim-to-real, touchdown, stairs, depth student, curriculum),
add to this list. Not urgent; do not delay training reports for it.

## Survey result 2026-12-09 06:15 (web search only, abstracts / listings; papers not read in full)
KAIST DRCD (Hae-Won Park, dynamicrobot.kaist.ac.kr):
- "Actuator-constrained RL for high-speed quadrupedal locomotion" (arXiv 2312.17507, KAIST Hound 45 kg): puts the
  motor torque-speed operating region into training. Applies to us: our 6010 / 5010 drives saturate at speed; check
  whether actuators.py limits torque as a function of joint speed, compare with this paper before the next actuator fit.
- Front-flip / impact-heavy work (listing only, venue unverified): motor operating region + transmission-load
  regularisation. Relevant to the touchdown-impact goal (cost on gear load instead of only foot speed).
- "APT-RL" agile perceptive multi-skill locomotion (arXiv 2607.13579, not verified): read at camera-work start.
KAIST RAI (Jemin Hwangbo, railab.kaist.ac.kr/sections/publication):
- Choi et al. 2023, Science Robotics 8, eade2256, "Learning quadrupedal locomotion on deformable terrain": contact
  model for soft ground + adaptation. Use only if Cheondung has to walk on soft ground (blanket / grass); not now.
- Raibo navigation over stairs / gaps / debris (press release, year not checked): later, camera stage.
- No actuator-network paper from this lab found beyond Hwangbo 2019 (ETH).
ETH RSL (ANYmal):
- "RSL-RL: A Learning Library for Robotics Research" (arXiv 2509.10771): describes the built-in distillation
  (teacher -> student) runner. Use it for the depth student instead of writing our own distillation loop; check
  which rsl_rl version Isaac Lab 3.0 pins.
- legged_gym is superseded by Isaac Lab (already what we use). Hwangbo 2019 actuator net: already in the list.
- Not found in this pass: a 2024-25 RSL perceptive paper with code. Next pass: leggedrobotics GitHub org.
Sources: arxiv.org/abs/2312.17507, arxiv.org/abs/2509.10771, railab.kaist.ac.kr/sections/publication,
dynamicrobot.kaist.ac.kr/news, github.com/leggedrobotics/rsl_rl
