"""Cheondung body-pose (tilt) task: a separate policy for the phone controller's tilt mode (m = 1).

Goal (KJ, 2026-11-26): stand on four feet and follow the old IK tilt command (roll +-20 deg, pitch +-14 deg,
yaw +-21 deg, height +-30 mm) while resisting pushes and keeping the commanded height; a different policy from
the walking one, switched from the remote as freely and quickly as the old IK walk / tilt modes.

Environment = the S2R8 student environment (same robot, actuator model with load friction, backlash, latency,
IMU offset, motor-side encoder observation, gain / armature randomization) on flat ground, with:
  * command "tilt" = [roll, pitch, yaw, height] (tilt_mdp.TiltCommand, controller slew rates) in place of the
    velocity command in every observation group, so the per-step layout is the walking one with 4 command values
    (46 per step: policy 5-step history = 230, student 50-step history = 2300)
  * rewards: track the body tilt (gravity direction), yaw relative to the feet heading (TY1), base height; a strong push may
    be absorbed with a step while the pose is held, then the feet return quickly to the standing footprint and stay
    down once the base is calm (KJ 2026-11-26); smoothness and joint-limit costs from the walking task
  * disturbances: velocity kicks and force pulses on the base (pulses up to 40 N for 0.1..2 s, so sustained
    leaning on the robot is practised), raised by the push curriculum while falls stay rare
  * switching: episodes start from randomized stances (joint offsets +-0.15 rad, joint speeds +-1 rad/s, base
    tilt +-0.1 rad, small drop) so the policy can take over from the walking policy right after it stops; the
    Pi ramps the tilt command to 0 before handing back to the walking policy

Training: Isaac-Velocity-Tilt-StudentRL-Cheondung, PPO on the 50-step student, started from the walking policy
S2R8 25398 (scripts/cheondung_make_tilt_init.py: velocity command inputs replaced by zero tilt command inputs, so
it starts as the walking policy standing still; KJ 2026-11-26). The Teacher / Student (distillation) tasks are
registered too for a from-scratch run.

TY1 (2026-11-26, KJ): yaw fix, continued from tilt StudentRL model_3675 (run 2026-11-26_16-28-34): yaw measured
against the feet, stance reward in the feet frame, yaw reward std 0.10 -> wide 0.25 (w 1.5) + fine 0.08 (w 0.5).

TY2 (2026-12-01, KJ): on the robot TY1 turned too much or too little for a command. CheondungTiltTY2EnvCfg follows
the old IK tilt mode: TiltIKCommand gives the IK joint angles for the command (same targets, IK and pose_follow
filter as can_do_lg_sync_clean.py) and the joints track them (std 0.08 rad w 2.5, fine 0.03 rad w 1.0, joint
speed std 1.5 rad/s w 0.5); the pose terms stay with half weight. Warm start from TY1 model_7300.
"""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ... import mdp
from .disturbances import push_curriculum
from .flat_env_cfg import ACT, PUSH_POS_RANGE
from .rewards import leg_body_keepout
from .teacher_student_env_cfg import FEET_ORDERED, KEEPOUT_WEIGHT, CheondungRoughStudentS2R8EnvCfg
from .cheondung_cfg import ACTUATED_JOINTS
from .tilt_mdp import (
    TiltCommandCfg,
    TiltIKCommandCfg,
    track_ik_joint_vel_exp,
    track_ik_joints_exp,
    base_lin_vel_xy_l2,
    feet_contact,
    feet_off_ground_calm,
    push_force_b,
    stance_return_exp,
    tilt_pose_error,
    track_tilt_exp,
    track_tilt_height_exp,
    track_tilt_yaw_exp,
)

TILT_CMD = "tilt"
FEET = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)
TILT_PUSH_FORCE_XY, TILT_PUSH_FORCE_Z = 40.0, 10.0  # [N] at curriculum scale 1
TILT_PUSH_DURATION = (0.1, 2.0)  # [s]
TILT_PUSH_INTERVAL = (3.0, 8.0)  # [s]


@configclass
class CheondungTiltRewardsCfg:
    # pose tracking
    track_tilt = RewTerm(func=track_tilt_exp, weight=2.0, params={"command_name": TILT_CMD, "std": 0.08})
    # yaw against the feet (TY1): a wide term (std 0.25 rad = 14 deg, gradient up to the full 23 deg range) and a
    # fine term for the last few degrees
    track_yaw = RewTerm(func=track_tilt_yaw_exp, weight=1.5, params={"command_name": TILT_CMD, "std": 0.25})
    track_yaw_fine = RewTerm(func=track_tilt_yaw_exp, weight=0.5, params={"command_name": TILT_CMD, "std": 0.08})
    track_height = RewTerm(func=track_tilt_height_exp, weight=1.0, params={"command_name": TILT_CMD, "std": 0.02})
    # stance: a strong push may be absorbed with a step (pose tracking stays on), then the feet return quickly
    # to the standing footprint and stay down while the base is calm
    stance_return = RewTerm(
        func=stance_return_exp,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True), "std": 0.04},
    )
    base_lin_vel_xy = RewTerm(func=base_lin_vel_xy_l2, weight=-1.0)
    feet_off_ground = RewTerm(func=feet_off_ground_calm, weight=-1.0, params={"sensor_cfg": FEET, "vel_std": 0.1})
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.5,
        params={"sensor_cfg": FEET, "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(hip|thigh|shank)"), "threshold": 1.0},
    )
    # smoothness and limits (walking-task values)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": ACT})
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-4, params={"asset_cfg": ACT})
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": ACT})
    leg_body_keepout = RewTerm(func=leg_body_keepout, weight=KEEPOUT_WEIGHT, params={"asset_cfg": ACT})
    termination = RewTerm(func=mdp.is_terminated, weight=-10.0)


@configclass
class CheondungTiltCurriculumCfg:
    push_force = CurrTerm(func=push_curriculum, params={"max_scale": 1.0, "init_scale": 0.0})


@configclass
class TiltPrivCfg(ObsGroup):
    """Privileged state for the teacher actor (not available on the robot)."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-10.0, 10.0))
    feet_contact = ObsTerm(func=feet_contact, params={"sensor_cfg": FEET})
    pose_error = ObsTerm(func=tilt_pose_error, params={"command_name": TILT_CMD})
    push = ObsTerm(func=push_force_b)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def _tilt_obs(cfg):
    """Velocity command -> tilt command in every group (same position), no height scan, privileged group."""
    tilt_term = ObsTerm(func=mdp.generated_commands, params={"command_name": TILT_CMD})
    for name in ("policy", "critic", "student"):
        group = getattr(cfg.observations, name, None)
        if group is not None and getattr(group, "velocity_commands", None) is not None:
            group.velocity_commands = tilt_term
    cfg.observations.scan = None
    cfg.observations.critic.height_scan = None
    cfg.observations.priv = TiltPrivCfg()
    # the critic also gets the privileged state
    for k in ("feet_contact", "pose_error", "push"):
        setattr(cfg.observations.critic, f"priv_{k}", getattr(cfg.observations.priv, k))


@configclass
class CheondungTiltEnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Body-pose task on flat ground (all three training stages use this environment)."""

    def __post_init__(self):
        super().__post_init__()
        # flat ground, no height scanner, no terrain curriculum
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        # command
        self.commands.base_velocity = None
        self.commands.tilt = TiltCommandCfg(asset_name="robot", feet_body_names=list(FEET_ORDERED))
        # observations, rewards, curriculum
        _tilt_obs(self)
        self.rewards = CheondungTiltRewardsCfg()
        self.curriculum = CheondungTiltCurriculumCfg()
        # events: no walking-progress tracking
        self.events.track_progress = None
        self.events.reset_progress = None
        # start from randomized stances (take-over from the walking policy)
        self.events.reset_robot_joints.params["position_range"] = (-0.15, 0.15)
        self.events.reset_robot_joints.params["velocity_range"] = (-1.0, 1.0)
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (0.0, 0.02),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-math.pi, math.pi),
        }
        # disturbances: short kicks and longer force pulses (leaning on the robot)
        self.events.push_robot.interval_range_s = (6.0, 10.0)
        p = self.events.impulse_push.params
        p["force_xy"], p["force_z"] = TILT_PUSH_FORCE_XY, TILT_PUSH_FORCE_Z
        p["duration_range"] = TILT_PUSH_DURATION
        p["interval_range"] = TILT_PUSH_INTERVAL
        p["pos_range"] = PUSH_POS_RANGE
        self.events.impulse_push_reset.params["interval_range"] = TILT_PUSH_INTERVAL
        self.episode_length_s = 20.0


@configclass
class CheondungTiltTY2EnvCfg(CheondungTiltEnvCfg):
    """TY2 (KJ 2026-12-01): follow the old IK tilt mode joint by joint (see the module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.tilt = TiltIKCommandCfg(
            asset_name="robot", feet_body_names=list(FEET_ORDERED), joint_names=list(ACTUATED_JOINTS)
        )
        r = self.rewards
        r.track_ik = RewTerm(func=track_ik_joints_exp, weight=2.5, params={"command_name": TILT_CMD, "std": 0.08})
        r.track_ik_fine = RewTerm(func=track_ik_joints_exp, weight=1.0, params={"command_name": TILT_CMD, "std": 0.03})
        r.track_ik_vel = RewTerm(func=track_ik_joint_vel_exp, weight=0.5, params={"command_name": TILT_CMD, "std": 1.5})
        r.track_tilt.weight = 1.0
        r.track_yaw.weight = 0.75
        r.track_yaw_fine.weight = 0.25
        r.track_height.weight = 0.5
