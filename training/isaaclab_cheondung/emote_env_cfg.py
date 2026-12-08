"""Cheondung emote task: wave, play bow + hip wiggle, sit (held until released) — one policy (emote_mdp.py).

Same base as the tilt task: the S2R8 student environment (robot, actuator model, latency, IMU offset, motor-side
encoder observation, randomization) on flat ground, with
  * command "emote" = [one-hot (3), phase, sin(pi phase), cos(pi phase), hold] in place of the velocity command in
    every observation group (46 + 3 = 49 values per step; student 50-step history = 2450 inputs)
  * motion-imitation rewards: joint angles, body orientation, height, yaw and xy offset against the reference key-pose
    timeline; feet up / down as the reference says (wave: FL steps to the centre line, FR paw in the air; sit: two
    diagonal steps gathering the feet); the walking task's smoothness and limit costs
  * seated (sit timeline >= 1.5 s): rear shank and rump contact allowed (no penalty, no fall termination)
  * moderate pushes (force pulses up to 25 N, velocity kicks), raised by the push curriculum
  * between emotes the robot stands (all-zero command), episodes start from randomized stances
Training: Isaac-Velocity-Emote-StudentRL-Cheondung started from the walking policy S2R8 25398
(scripts/cheondung_make_tilt_init.py --cmd_dim 7), like the tilt policy.

E2 (2026-11-27, KJ): run 1 (2026-11-26 23:35) stalled at ~20 deg joint RMS error after 2400 iterations while
orientation / height improved -> added a wide joint-tracking term (std 0.4 rad, weight 1.0) and per-emote joint
error metrics (err_q_wave / err_q_bow / err_q_sit); continued from run 1.
Single-emote tasks (2026-11-27, KJ): Isaac-Velocity-Emote{Wave,Bow,Sit}-StudentRL-Cheondung train one policy per
emote (same observation with the one-hot fixed); runners cheondung_emote_{wave,bow,sit}.
E3 (2026-11-27, KJ): feet_air_as_ref 0.5 -> 2.0, new linear feet_height_as_ref (w 1.5; wave paw 0.38 m, steps 0.04 m);
the sit-only task sits in place first (28 deg half sit, no gathering steps, sit_inplace).
E5 wave (2026-11-28): the raised FR hip reference (-109 deg) was unreachable: clip_actions 5 x action scale 0.25
limits every joint target to +-71.6 deg, which matches the stalled FR hip error (~24 deg RMS over the emote). Same
rewards as E4, the wave5 runner clips the actions at 9 (+-129 deg); deployment must use the same clip.
E6 wave (2026-11-28, KJ): E5 10125 waves well but stands badly afterwards (joint RMS 8.8 deg while standing after the
emote, E3 2.9 deg) and lifts feet 1.34 /s outside the reference windows. Added a tight standing-pose joint term
while idle (std 0.1 rad, weight 2.0; pays for a corrective step back to the stance) and longer idle periods between
emotes (0.5-2.5 s -> 1.0-3.0 s, the eval stands 2 s after the emote). Clip 9 as E5; warm start from E5 model_10125.
E7 wave (2026-12-02, KJ): FL steps less far in (7 cm left of the centre line instead of 3.4 cm) to unload the FL
roll (WAVE7_TL); warm start from E6 model_11324.
"""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from ... import mdp
from .disturbances import push_curriculum
from .emote_mdp import (
    EmoteCommandCfg,
    base_contact_unless_seated,
    emote_ref_error,
    feet_air_as_ref,
    feet_height_as_ref,
    idle_stand_joints_exp,
    stance_feet_off_ground_calm,
    track_ref_height_exp,
    track_ref_joints_exp,
    track_ref_ori_exp,
    track_ref_xy_exp,
    track_ref_yaw_exp,
    undesired_contacts_emote,
    wave_paw_height,
    wave_paw_joints_exp,
    wave_fl_stance_exp,
    wave_support_roll_torque,
    wave_roll_vel_exp,
)
from .flat_env_cfg import ACT, PUSH_POS_RANGE
from .rewards import leg_body_keepout
from .teacher_student_env_cfg import FEET_ORDERED, KEEPOUT_WEIGHT, CheondungRoughStudentS2R8EnvCfg
from .tilt_mdp import base_lin_vel_xy_l2, feet_contact, push_force_b

EMOTE_CMD = "emote"
FEET = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)
EMOTE_PUSH_FORCE_XY, EMOTE_PUSH_FORCE_Z = 25.0, 8.0
EMOTE_PUSH_DURATION = (0.1, 1.0)
EMOTE_PUSH_INTERVAL = (4.0, 9.0)


@configclass
class CheondungEmoteRewardsCfg:
    # imitation of the reference timeline
    track_joints = RewTerm(func=track_ref_joints_exp, weight=2.0,
                           params={"command_name": EMOTE_CMD, "std": 0.15, "asset_cfg": ACT})
    # E2: wide joint term (std 0.4 rad = 23 deg RMS) so the reward still has a gradient far from the reference;
    # run 1 stalled at ~20 deg RMS where the 0.15 rad term is ~0 (exp(-(0.35/0.15)^2) = 0.004)
    track_joints_wide = RewTerm(func=track_ref_joints_exp, weight=1.0,
                                params={"command_name": EMOTE_CMD, "std": 0.40, "asset_cfg": ACT})
    track_ori = RewTerm(func=track_ref_ori_exp, weight=1.0, params={"command_name": EMOTE_CMD, "std": 0.10})
    track_height = RewTerm(func=track_ref_height_exp, weight=1.0, params={"command_name": EMOTE_CMD, "std": 0.02})
    track_yaw = RewTerm(func=track_ref_yaw_exp, weight=0.5, params={"command_name": EMOTE_CMD, "std": 0.08})
    track_xy = RewTerm(func=track_ref_xy_exp, weight=0.5, params={"command_name": EMOTE_CMD, "std": 0.03})
    # feet as the reference says
    # E3: lifting / stepping as the reference says weighs more (0.5 -> 2.0), plus a linear foot-height term
    feet_air_as_ref = RewTerm(func=feet_air_as_ref, weight=2.0, params={"command_name": EMOTE_CMD, "sensor_cfg": FEET})
    feet_height_as_ref = RewTerm(
        func=feet_height_as_ref, weight=1.5,
        params={"command_name": EMOTE_CMD,
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)},
    )
    feet_off_ground = RewTerm(func=stance_feet_off_ground_calm, weight=-1.0,
                              params={"command_name": EMOTE_CMD, "sensor_cfg": FEET, "vel_std": 0.1})
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.5,
        params={"sensor_cfg": FEET, "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)},
    )
    base_lin_vel_xy = RewTerm(func=base_lin_vel_xy_l2, weight=-0.5)
    undesired_contacts = RewTerm(
        func=undesired_contacts_emote,
        weight=-1.0,
        params={"command_name": EMOTE_CMD, "threshold": 1.0,
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_(hip|thigh)", "F._shank"]),
                "rest_cfg": SceneEntityCfg("contact_forces", body_names="R._shank")},
    )
    # smoothness and limits (walking-task values)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": ACT})
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-4, params={"asset_cfg": ACT})
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": ACT})
    leg_body_keepout = RewTerm(func=leg_body_keepout, weight=KEEPOUT_WEIGHT, params={"asset_cfg": ACT})
    termination = RewTerm(func=mdp.is_terminated, weight=-10.0)


@configclass
class CheondungEmoteCurriculumCfg:
    push_force = CurrTerm(func=push_curriculum, params={"max_scale": 1.0, "init_scale": 0.0})


@configclass
class EmotePrivCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-10.0, 10.0))
    feet_contact = ObsTerm(func=feet_contact, params={"sensor_cfg": FEET})
    ref_error = ObsTerm(func=emote_ref_error, params={"command_name": EMOTE_CMD, "asset_cfg": ACT})
    push = ObsTerm(func=push_force_b)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def _emote_obs(cfg):
    term = ObsTerm(func=mdp.generated_commands, params={"command_name": EMOTE_CMD})
    for name in ("policy", "critic", "student"):
        group = getattr(cfg.observations, name, None)
        if group is not None and getattr(group, "velocity_commands", None) is not None:
            group.velocity_commands = term
    cfg.observations.scan = None
    cfg.observations.critic.height_scan = None
    cfg.observations.priv = EmotePrivCfg()
    for k in ("feet_contact", "ref_error", "push"):
        setattr(cfg.observations.critic, f"priv_{k}", getattr(cfg.observations.priv, k))


@configclass
class CheondungEmoteEnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Emote task on flat ground."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.commands.base_velocity = None
        self.commands.emote = EmoteCommandCfg(asset_name="robot")
        _emote_obs(self)
        self.rewards = CheondungEmoteRewardsCfg()
        self.curriculum = CheondungEmoteCurriculumCfg()
        self.events.track_progress = None
        self.events.reset_progress = None
        self.events.reset_robot_joints.params["position_range"] = (-0.1, 0.1)
        self.events.reset_robot_joints.params["velocity_range"] = (-0.5, 0.5)
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.02),
            "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05), "yaw": (-math.pi, math.pi),
        }
        self.events.push_robot.interval_range_s = (8.0, 12.0)
        p = self.events.impulse_push.params
        p["force_xy"], p["force_z"] = EMOTE_PUSH_FORCE_XY, EMOTE_PUSH_FORCE_Z
        p["duration_range"] = EMOTE_PUSH_DURATION
        p["interval_range"] = EMOTE_PUSH_INTERVAL
        p["pos_range"] = PUSH_POS_RANGE
        self.events.impulse_push_reset.params["interval_range"] = EMOTE_PUSH_INTERVAL
        # seated: the rump rests on the floor -> base contact ends the episode only outside the seated window
        # (term name kept: the push curriculum counts falls by it)
        self.terminations.base_contact = DoneTerm(
            func=base_contact_unless_seated,
            params={"command_name": EMOTE_CMD, "threshold": 1.0,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base")},
        )
        self.episode_length_s = 20.0


# single-emote tasks (KJ 2026-11-27): one policy per emote, every emote slot plays the same emote
@configclass
class CheondungEmoteWaveEnvCfg(CheondungEmoteEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.emote_probs = (1.0, 0.0, 0.0)


@configclass
class CheondungEmoteBowEnvCfg(CheondungEmoteEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.emote_probs = (0.0, 1.0, 0.0)


@configclass
class CheondungEmoteSitEnvCfg(CheondungEmoteEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.emote_probs = (0.0, 0.0, 1.0)
        self.commands.emote.sit_inplace = True  # E3 stage 1: sit in place first, gathered dog sit later


@configclass
class CheondungEmoteSit2EnvCfg(CheondungEmoteEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.emote_probs = (0.0, 0.0, 1.0)
        self.commands.emote.sit_inplace = False  # E3 stage 2: gathered dog sit (warm start from the stage 1 policy)


@configclass
class CheondungEmoteWave4EnvCfg(CheondungEmoteWaveEnvCfg):
    """E4 wave (KJ 2026-11-27): the paw goes higher and really waves. Extra terms only while the FR paw is up:
    FR joints vs reference (std 0.2 rad), FR roll velocity vs reference while waving (std 2 rad/s; reference peak
    ~4 rad/s), FR paw height alone (linear to 0.38 m). Warm start from the E3 wave policy."""

    def __post_init__(self):
        super().__post_init__()
        fr_feet = SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)
        self.rewards.wave_paw_joints = RewTerm(func=wave_paw_joints_exp, weight=2.0,
                                               params={"command_name": EMOTE_CMD, "std": 0.2, "asset_cfg": ACT})
        self.rewards.wave_roll_vel = RewTerm(func=wave_roll_vel_exp, weight=1.5,
                                             params={"command_name": EMOTE_CMD, "std": 2.0, "asset_cfg": ACT})
        self.rewards.wave_paw_height = RewTerm(func=wave_paw_height, weight=2.0,
                                               params={"command_name": EMOTE_CMD, "asset_cfg": fr_feet})


@configclass
class CheondungEmoteSit3EnvCfg(CheondungEmoteEnvCfg):
    """Sit stage split, part 1 (KJ 2026-11-28): only the gathering steps of the dog sit (timeline cut at S_GATHER,
    1.15 s: two diagonal steps, feet gathered, chest up 12 deg), held while the sit button is held. Warm start from
    the stage 2 policy (cheondung_emote_sit2 model_7025). Part 2 extends the timeline to the seated pose."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.emote_probs = (0.0, 0.0, 1.0)
        self.commands.emote.sit_inplace = False
        self.commands.emote.sit_until = 1.15


@configclass
class CheondungEmoteWave5EnvCfg(CheondungEmoteWave4EnvCfg):
    """E5 wave (KJ 2026-11-28): E4 rewards unchanged; the runner raises clip_actions 5 -> 9 so the FR hip target can
    reach the -109 deg paw-up reference (5 x 0.25 rad = 71.6 deg was the ceiling). Warm start from E4 model_8200."""


@configclass
class CheondungEmoteLieEnvCfg(CheondungEmoteEnvCfg):
    """Lie down (KJ 2026-12-01): the sit slot plays LIE_TL (sit_profile "lie"), toggle like the sit: stand -> lie
    while held -> stand on release. Feet stay planted (no air windows); from timeline 2.0 s the hip modules and all
    shanks may touch the ground (thighs never); the E6 standing-pose term while idle. The lying knees / hips need
    targets beyond the 5 x 0.25 rad action clip (hip -74 deg), so the runner clips at 9 like the E5 / E6 wave.
    Warm start from the in-place sit E3 policy (cheondung_emote_sit model_5625), 1 h."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.emote_probs = (0.0, 0.0, 1.0)
        self.commands.emote.sit_profile = "lie"
        self.commands.emote.idle_range = (1.0, 3.0)
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_thigh")
        self.rewards.undesired_contacts.params["rest_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=[".*_hip", ".*_shank"])
        self.rewards.idle_stand_joints = RewTerm(func=idle_stand_joints_exp, weight=2.0,
                                                 params={"command_name": EMOTE_CMD, "std": 0.10, "asset_cfg": ACT})


@configclass
class CheondungEmoteWave6EnvCfg(CheondungEmoteWave5EnvCfg):
    """E6 wave (KJ 2026-11-28): E5 plus a tight standing-pose joint term while idle (std 0.1 rad = 5.7 deg RMS,
    weight 2.0) and idle periods of 1.0-3.0 s, so the robot settles back into the stance after waving.
    Warm start from E5 model_10125, runner clip 9."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.idle_range = (1.0, 3.0)
        self.rewards.idle_stand_joints = RewTerm(func=idle_stand_joints_exp, weight=2.0,
                                                 params={"command_name": EMOTE_CMD, "std": 0.10, "asset_cfg": ACT})


@configclass
class CheondungEmoteWave7EnvCfg(CheondungEmoteWave6EnvCfg):
    """E7 wave (KJ 2026-12-02): E6 rewards unchanged, reference WAVE7_TL: FL steps to 7 cm left of the centre line
    (was 3.4 cm), FL roll -20 deg instead of -27 deg while the FR paw is up, body 6 cm back / 2.5 cm left. The
    free-standing E6 wave fell toward the lifted FR corner with the FL roll target running away on the robot.
    Warm start from E6 model_11324, runner clip 9."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.wave_profile = "wave7"


@configclass
class CheondungEmoteWave7bEnvCfg(CheondungEmoteWave7EnvCfg):
    """E7b wave (KJ 2026-12-03): E7 11800 still held FL roll near -34 deg in the sim (reference -20 deg). Added a
    tight FL joint term while FL stands at its wave spot (1.25-5.35 s): std 0.1 rad, weight 2.0 (same size as the
    E4 FR paw term). Warm start from E7 model_11800, runner clip 9."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.wave_fl_stance = RewTerm(func=wave_fl_stance_exp, weight=2.0,
                                              params={"command_name": EMOTE_CMD, "std": 0.1, "asset_cfg": ACT})


@configclass
class CheondungEmoteWave7cEnvCfg(CheondungEmoteWave7bEnvCfg):
    """E7c wave (KJ 2026-12-03): E7b 12499 still drifts the FL roll 8.6 deg inward while waving, i.e. it still
    balances the 3-leg stance with the support rolls; on the robot that FL roll torque saturated and the robot fell.
    Added a penalty on support roll torque above 6 N m while the FR paw is up (linear hinge, weight -0.3; at the
    16.6 N m limit it costs more than the whole FL stance term pays). Warm start from E7b model_12499, clip 9."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.wave_support_roll_torque = RewTerm(func=wave_support_roll_torque, weight=-0.3,
                                                        params={"command_name": EMOTE_CMD, "asset_cfg": ACT,
                                                                "limit": 6.0})


@configclass
class CheondungEmoteLie2EnvCfg(CheondungEmoteLieEnvCfg):
    """Lie 2 (KJ 2026-12-03): run 1 (cheondung_emote_lie 2026-12-01, 950 it) never left the stance: err_q_sit stayed
    at 0.79 rad and err_h at 0.12 m, where the 0.15 / 0.40 rad joint terms and the 2 cm height term are ~0
    (exp(-(0.79 / 0.4)^2) = 0.02, exp(-(0.12 / 0.02)^2) = 0), so there was no gradient toward lying down.
    Adds a very wide joint term (std 0.8 rad, weight 2.0) and a wide height term (std 0.10 m, weight 1.0) on top of
    the run 1 terms. Warm start again from the in-place sit E3 policy (model_5625), runner clip 9."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_joints_xwide = RewTerm(func=track_ref_joints_exp, weight=2.0,
                                                  params={"command_name": EMOTE_CMD, "std": 0.80, "asset_cfg": ACT})
        self.rewards.track_height_wide = RewTerm(func=track_ref_height_exp, weight=1.0,
                                                 params={"command_name": EMOTE_CMD, "std": 0.10})


@configclass
class CheondungEmoteLie3aEnvCfg(CheondungEmoteLie2EnvCfg):
    """Lie 3 (KJ 2026-12-03): Lie 2 7124 never started the descent in the sim eval (held 178 mm above the lying
    height, hips 60-80 deg and knees ~50 deg short), so run it as a depth curriculum: stage a 40 %, b 70 %, c 100 %
    of the lie key poses (each warm-started from the previous stage). Plus (1) the lying pose raised to 0.055 m
    (LIE_HI_TL) and (2) in the lying rest (timeline >= 2.0 s) thighs, hip modules and shanks may touch the ground;
    only base contact is penalized always (the base contact termination was already off in the rest)."""

    lie_depth = 0.4

    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.lie_pose = "high"
        self.commands.emote.lie_depth = self.lie_depth
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names="base")
        self.rewards.undesired_contacts.params["rest_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=[".*_hip", ".*_thigh", ".*_shank"])


@configclass
class CheondungEmoteLie3bEnvCfg(CheondungEmoteLie3aEnvCfg):
    """Lie 3 stage b: 70 % depth."""

    lie_depth = 0.7


@configclass
class CheondungEmoteLie3cEnvCfg(CheondungEmoteLie3aEnvCfg):
    """Lie 3 stage c: full depth (LIE_HI_TL)."""

    lie_depth = 1.0


@configclass
class CheondungEmoteLie4EnvCfg(CheondungEmoteLie3aEnvCfg):
    """Lie 4 (KJ 2026-12-03): Lie 3 stage b stalled because the blended references were not reachable poses (feet
    below the ground). The depth curriculum now runs on the real key path (LIE_HI_CUT, IK-solved) and advances
    inside one training run: 55 % of the height drop (body 0.140 m) for 350 iterations, 75 % (0.103 m) up to
    iteration 800, then the full lie (LIE_HI_TL). Warm start from Lie 3a 7523; evaluate with the Lie3c task
    (full depth, same rewards and observations)."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.emote.lie_curriculum = ((0, 0.55), (350, 0.75), (800, 1.0))
