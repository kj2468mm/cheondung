"""Teacher-student setup for Cheondung terrain locomotion.

Teacher (PPO, ``Isaac-Velocity-Rough-Teacher-Cheondung``):
    actor input = the v10 policy observations (5-step proprioceptive history, 225) + height scan (77),
    so it sees the terrain around the base. Its limit is the robot's limit (torque, leg geometry); it can
    also be deployed later with a height map from the depth camera.
    Starts from the v10 policy: the 225 proprioceptive input weights are copied and the 77 scan input weights
    start at zero (scripts/cheondung_make_teacher_init.py), so it walks exactly like v10 at iteration 0.

Student (distillation, ``Isaac-Velocity-Rough-Student-Cheondung``):
    actor input = proprioception only with a 1 s history (50 steps x 45 = 2250). It is trained to output
    the teacher's actions in the states it visits itself (DAgger), so it learns to infer the terrain from
    how the legs and body move. Initialised from v10 as well (the 5-step weights go to the 5 newest steps,
    scripts/cheondung_make_student_init.py).

Observation groups (all present in every task here, the runner config picks what each network sees):
    policy  : proprioception, 5-step history (teacher input part 1, v10 input)
    scan    : height scan 1.0 x 0.6 m, 0.1 m grid, +-3 cm noise (teacher input part 2)
    student : proprioception, 50-step history (student input) - only in the student tasks
    critic  : privileged state + height scan (PPO critic)

Robustness (round 3, all tasks here, for the move to the real robot):
    * disturbance curriculum up to scale 1.0 also on the BASIC terrain (pulses up to 60 N, kicks 1.0 m/s and
      0.5 rad/s); it still rises only while falls stay below 5 %
    * PD gain error: Kp and Kd x U(0.85, 1.15) per env and joint (driver Kt / gear efficiency vs nominal)
    * gearbox friction: Coulomb torque U(0, 0.3) N*m per env and joint
    * leg-body keep-out: penalty on roll angles that tilt a leg into the body for the current hip / knee angle
      (same table as the real robot's guard, leg_body_guard.py; the simulation has self-collisions off)

Sideways and speed (round 4, all tasks here):
    * vy command range +-0.4 -> +-0.6 m/s (Go2 accepts +-1.0 m/s; scaled to the leg length ~0.9 m/s)
    * vx command range -0.5..0.8 -> -0.5..1.0 m/s (Froude number 0.42 at 1.0 m/s, below the walk-run change ~0.5)
      and -0.5..1.5 m/s on flat and rough tiles (trial; Froude 0.94, near the motor speed limits)
    * 15 % of the resamples are sideways commands: |vy| U(0.15, 0.6), vx U(-0.1, 0.1), no yaw
    * extra tracking term for vy only with std 0.2 m/s (the shared xy term uses 0.5)
    * reflected rotor inertia (armature) x U(0.75, 1.25) per env and joint (rotor inertia is an estimate)

Student RL (``Isaac-Velocity-Rough-StudentRL-Cheondung``, long fine-tuning of the deployable policy):
    PPO directly on the student actor (50-step proprioceptive history), critic = privileged state + height scan.
    Start from scripts/cheondung_make_student_rl_init.py (actor = distilled student, critic = teacher critic,
    so the value estimate is already trained). Same environment as the student task plus gait-quality terms
    that start at 1 % of their weight and ramp in after the policy has settled (see QUALITY_* below): foot slip, foot impact
    force, mechanical power, diagonal-pair contact mismatch, and stronger action-rate / joint-acceleration costs.
    Two fixes from the round-5 teacher evaluation, on from the start:
      * extra tracking term for vx only, std 0.2 (slow backward commands were tracked at ~50 %)
      * side / back command shares x0.3 on stairs_up tiles (forward climbing practice had dropped, 14.8 -> 8.7 cm)

Student sim-to-real (``Isaac-Velocity-Rough-StudentS2R-Cheondung``): student RL resumed with the actuator /
    sensor model corrected from the first real-robot tests (ODrive servo velocity clamp at the new drive
    vel_limit 200 turn/s, target clamp to the
    Pi IK limits, coupled gain scale 0.6..1.6, roll friction up to 1.5 N*m, IMU tilt offset +-3 deg, 8 cm swing
    clearance) and step-first shaping (penalty for keeping all four feet down > 0.25 s while a command or a
    push needs a step, stand-still pose cost only while the body is calm, body tilt / tilt-rate costs x1.7 / x1.5)
    and longer strides (feet air-time threshold 0.2 -> 0.25 s, weight 0.25 -> 0.5, counted up to 0.4 s);
    see _sim2real at the end of this file.

Student sim-to-real round 2 (``Isaac-Velocity-Rough-StudentS2R2-Cheondung``): S2R plus body tilt cost back to
    -1.5 on stair tiles (-2.5 elsewhere) and feet air time weight 1.0; resume from S2R with the std reset to 0.4.

Student sim-to-real round 3 (``Isaac-Velocity-Rough-StudentS2R3-Cheondung``): S2R2 plus feet air time weight 1.5
    and runner entropy 0.008 (longer exploration for a slower gait), and on slope_up tiles the body tilt cost
    -1.5 (as on the stairs) and no mechanical power cost (as on stairs_up); resume from S2R2 with the std reset
    to 0.4.
Student sim-to-real round 4 (``Isaac-Velocity-Rough-StudentS2R4-Cheondung``): S2R3 with the roll actuator matched to
    the real robot (dead band <= 1.5 deg, friction <= 0.5 N*m) and a command-gated roll motion cost
    (rewards.roll_mode_motion); resume from S2R3 17899 with the std reset to 0.4, runner entropy 0.005.
Student sim-to-real round 5 (``Isaac-Velocity-Rough-StudentS2R5-Cheondung``): S2R4 with the roll cost gated by both
    commands for every mode and off on stairs / slope_up tiles; resume from S2R3 17899 (std 0.4, entropy 0.005).

Backward (round 5, all tasks here):
    * 10 % of the resamples are backward commands: vx -U(0.15, 0.5), vy U(-0.1, 0.1), no yaw
    * backward up to 1.0 m/s on flat and rough tiles (base range and backward commands), 0.5 m/s elsewhere
      (round 4 shrank the share of backward commands and backward tracking dropped from ~0.6 to ~0.45)
"""

import copy
import math

import isaaclab.envs.mdp as base_mdp
import isaaclab.terrains as terrain_gen
from isaaclab.sensors import RayCasterCameraCfg, RayCasterCfg, patterns
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ... import mdp
from .flat_env_cfg import ACT, CheondungObservationsCfg
from .rough_env_cfg import (
    CheondungRoughAdvancedEnvCfg,
    CheondungRoughEnvCfg,
    CheondungRoughObservationsCfg,
    _clip_rates,
)
from .curriculum import gait_metrics, landing_weight_boost, reward_weight_ramp
from .events import randomize_rotor_inertia
from .terrains import HolesTerrainCfg, PillarsTerrainCfg
from .observations import joint_pos_rel_motor_side, joint_vel_rel_motor_side, projected_gravity_biased
from .rewards import (
    vx_shortfall,
    speed_command_levels,
    climb_gain,
    base_contact_climb,
    base_touch_cost,
    foot_climb_gain,
    foot_reach_gain,
    lead_raise_gain,
    pitch_over,
    tip_over_event,
    roll_over,
    nose_dive,
    body_fall_event,
    climb_progress,
    diagonal_contact_mismatch,
    foot_clearance_scan_tiles,
    leg_body_keepout,
    mechanical_power,
    hole_foot_contact,
    pillar_gap_contact,
    roll_mode_motion,
    roll_mode_offset,
    roll_swing_motion,
    stance_stall,
    stand_quiet,
    pair_air_gap,
    stand_roll_hold,
    stall_tracking_cut,
    stand_still_calm,
    swing_apex_floor,
    swing_descent_near_ground,
    swing_target_rate_near_ground,
    touchdown_impact,
    touchdown_velocity,
    terrain_orientation_l2,
    track_lin_vel_x_exp,
    track_lin_vel_y_exp,
)

STUDENT_HISTORY = 50  # student proprioceptive history [policy steps] = 1.0 s
SCAN_NOISE = 0.03  # height scan noise for the teacher [m]
PUSH_SCALE_MAX = 1.0  # disturbance curriculum cap (BASIC and ADVANCED)
GAIN_SCALE = (0.85, 1.15)  # factor range on Kp and on Kd
JOINT_FRICTION = (0.0, 0.3)  # Coulomb friction at each motor output [N*m, joint side]
KEEPOUT_WEIGHT = -10.0  # per rad of roll beyond the leg-body limit (summed over legs)
VX_MAX = 1.0  # forward command limit [m/s]
VX_MAX_FAST = 1.5  # forward command limit on flat and rough tiles [m/s] (trial)
SIDE_VY_MAX = 0.6  # sideways command range [m/s]
SIDE_SHARE = 0.15  # share of pure sideways commands
SIDE_SPEED = (0.15, 0.6)  # |vy| of sideways commands [m/s]
SIDE_VX = (-0.1, 0.1)  # vx of sideways commands [m/s]
VY_TRACK_STD = 0.2  # [m/s]
VY_TRACK_WEIGHT = 0.5
ARMATURE_SCALE = (0.75, 1.25)
BACK_SHARE = 0.10  # share of pure backward commands
BACK_SPEED = (0.15, 0.5)  # |vx| of backward commands [m/s]
BACK_VY = (-0.1, 0.1)  # vy of backward commands [m/s]
BACK_MAX_FAST = 1.0  # backward limit on flat and rough tiles [m/s]
# student RL gait-quality terms: final weights (new terms start at QUALITY_START_FRACTION of them, so they are
# evaluated from the first step and any error shows up at once; existing terms start at their current weight)
QUALITY_TARGETS = {
    "feet_slide": -0.25,  # sum of |foot speed| of the feet in contact [m/s]
    "feet_impact": -0.005,  # foot contact force above FEET_IMPACT_N [N]
    "mechanical_power": -0.002,  # sum |torque x joint speed| [W]
    "diagonal_mismatch": -0.2,  # diagonal pairs out of phase while moving [count 0..2]
    "action_rate_l2": -0.02,  # was -0.01
    "dof_acc_l2": -5.0e-7,  # was -2.5e-7
}
QUALITY_START_FRACTION = 0.01
QUALITY_START_ITER = 500  # learning iterations before the ramp starts
QUALITY_RAMP_ITERS = 3000  # learning iterations to reach the targets
FEET_IMPACT_N = 110.0  # about the full body weight (11.1 kg) on one foot
FEET_ORDERED = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
VX_TRACK_STD = 0.2  # [m/s]
VX_TRACK_WEIGHT = 0.5
SPECIAL_SCALE = {"stairs_up": 0.3}  # factor on the side / back command shares per tile type
# fixes after the evaluation at iteration 4700 (stairs up 12.4 -> 8.3 cm, sideways 0.93 -> 0.82 at 0.5 m/s):
QUALITY_EXCLUDE = ("stairs_up",)  # no power / diagonal cost on these tiles
DIAG_MAX_SIDE_RATIO = 0.5  # diagonal cost only for mostly forward / backward commands
# resume of the first run (2026-11-22_13-39-50) from model_4700: the quality ramp stays at full weight and the
# push / terrain curricula restart near where they were (set QUALITY_ITER_OFFSET = 0 for a run from scratch)
QUALITY_ITER_OFFSET = 4700
RESUME_PUSH_SCALE = 0.8
RESUME_TERRAIN_LEVEL_MAX = 9


def _robustness(cfg):
    """Round-3 robustness settings (see the module docstring)."""
    if cfg.curriculum.push_force is not None:
        cfg.curriculum.push_force.params["max_scale"] = PUSH_SCALE_MAX
    actuators = {
        name: replace(act, gain_scale_range=GAIN_SCALE, friction_range=JOINT_FRICTION)
        for name, act in cfg.scene.robot.actuators.items()
    }
    cfg.scene.robot = replace(cfg.scene.robot, actuators=actuators)
    cfg.rewards.leg_body_keepout = RewTerm(func=leg_body_keepout, weight=KEEPOUT_WEIGHT, params={"asset_cfg": ACT})
    _sideways(cfg)


def _sideways(cfg):
    """Round-4 sideways / speed settings and armature randomization (see the module docstring)."""
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (cmd.ranges.lin_vel_x[0], VX_MAX)
    cmd.fast_vx_max = VX_MAX_FAST
    cmd.fast_terrain_types = ("flat", "rough")
    cmd.ranges.lin_vel_y = (-SIDE_VY_MAX, SIDE_VY_MAX)
    cmd.rel_side_envs = SIDE_SHARE
    cmd.side_speed_range = SIDE_SPEED
    cmd.side_vx_range = SIDE_VX
    cmd.rel_back_envs = BACK_SHARE
    cmd.back_speed_range = BACK_SPEED
    cmd.back_vy_range = BACK_VY
    cmd.fast_back_max = BACK_MAX_FAST
    cfg.rewards.track_lin_vel_y_exp = RewTerm(
        func=track_lin_vel_y_exp,
        weight=VY_TRACK_WEIGHT,
        params={"command_name": "base_velocity", "std": VY_TRACK_STD, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.events.randomize_armature = EventTerm(
        func=base_mdp.randomize_joint_parameters,
        mode="startup",
        params={"asset_cfg": ACT, "armature_distribution_params": ARMATURE_SCALE, "operation": "scale"},
    )


@configclass
class CheondungTeacherObservationsCfg(CheondungRoughObservationsCfg):
    @configclass
    class ScanCfg(ObsGroup):
        """Height scan around the base (sensor height - ground height - 0.5 m), no history."""

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-SCAN_NOISE, n_max=SCAN_NOISE),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    scan: ScanCfg = ScanCfg()


@configclass
class CheondungStudentObservationsCfg(CheondungTeacherObservationsCfg):
    @configclass
    class StudentCfg(CheondungObservationsCfg.PolicyCfg):
        """Same terms as the policy group (same noise and latency), 1 s history."""

        def __post_init__(self):
            super().__post_init__()
            self.history_length = STUDENT_HISTORY
            self.flatten_history_dim = True
            _clip_rates(self)

    student: StudentCfg = StudentCfg()


@configclass
class CheondungRoughTeacherEnvCfg(CheondungRoughEnvCfg):
    observations: CheondungTeacherObservationsCfg = CheondungTeacherObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _robustness(self)


@configclass
class CheondungRoughTeacherAdvancedEnvCfg(CheondungRoughAdvancedEnvCfg):
    observations: CheondungTeacherObservationsCfg = CheondungTeacherObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _robustness(self)


@configclass
class CheondungRoughStudentEnvCfg(CheondungRoughEnvCfg):
    observations: CheondungStudentObservationsCfg = CheondungStudentObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _robustness(self)


@configclass
class CheondungRoughStudentAdvancedEnvCfg(CheondungRoughAdvancedEnvCfg):
    observations: CheondungStudentObservationsCfg = CheondungStudentObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _robustness(self)


def _quality(cfg):
    """Gait-quality terms for the student RL task (weights ramped by the reward_weight_ramp curriculum)."""
    feet = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)
    cfg.rewards.feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=QUALITY_START_FRACTION * QUALITY_TARGETS["feet_slide"],
        params={"sensor_cfg": feet, "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)},
    )
    cfg.rewards.feet_impact = RewTerm(
        func=base_mdp.contact_forces,
        weight=QUALITY_START_FRACTION * QUALITY_TARGETS["feet_impact"],
        params={"threshold": FEET_IMPACT_N, "sensor_cfg": feet},
    )
    cfg.rewards.mechanical_power = RewTerm(
        func=mechanical_power,
        weight=QUALITY_START_FRACTION * QUALITY_TARGETS["mechanical_power"],
        params={"asset_cfg": ACT, "exclude_types": QUALITY_EXCLUDE},
    )
    cfg.rewards.diagonal_mismatch = RewTerm(
        func=diagonal_contact_mismatch,
        weight=QUALITY_START_FRACTION * QUALITY_TARGETS["diagonal_mismatch"],
        params={
            "sensor_cfg": feet,
            "command_name": "base_velocity",
            "min_command": 0.15,
            "max_side_ratio": DIAG_MAX_SIDE_RATIO,
            "exclude_types": QUALITY_EXCLUDE,
        },
    )
    cfg.curriculum.quality_ramp = CurrTerm(
        func=reward_weight_ramp,
        params={
            "targets": dict(QUALITY_TARGETS),
            "start_iter": QUALITY_START_ITER,
            "ramp_iters": QUALITY_RAMP_ITERS,
            "steps_per_iter": 24,
            "iter_offset": float(QUALITY_ITER_OFFSET),
        },
    )


@configclass
class CheondungRoughStudentRLEnvCfg(CheondungRoughStudentEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _quality(self)
        self.rewards.track_lin_vel_x_exp = RewTerm(
            func=track_lin_vel_x_exp,
            weight=VX_TRACK_WEIGHT,
            params={"command_name": "base_velocity", "std": VX_TRACK_STD, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.commands.base_velocity.special_terrain_scale = dict(SPECIAL_SCALE)
        if QUALITY_ITER_OFFSET > 0:
            if self.curriculum.push_force is not None:
                self.curriculum.push_force.params["init_scale"] = RESUME_PUSH_SCALE
            self.scene.terrain.max_init_terrain_level = RESUME_TERRAIN_LEVEL_MAX


# ---- sim-to-real round 1 (first real-robot tests 2026-11-22, student5 on the robot) -------------------------
# * the drives ran ODrive position control with vel_limit = 70 motor turn/s: the velocity setpoint
#   pos_gain * error was clamped, so the torque was limited to vel_gain * (70 - speed) (10.4 A of 20 A at rest);
#   KJ raises vel_limit to 200 turn/s on all drives (odrivetool, saved) -> full 20 A up to 65 turn/s; the servo
#   velocity clamp stays in the model at 200 turn/s
# * the Pi clamps the joint targets to the IK limits (knee targets were clamped 15..33 % of the time walking)
# * the drive torque constant (0.04 for both motor types) makes the true gains uncertain: hip ~20..31,
#   knee ~13..20 N*m/rad (one factor for Kp and Kd), roll ~23
# * roll joints followed worst (amplitude 0.23..0.46 of the target) -> wider roll friction
# * IMU tilt offset 2..6 deg standing; swing feet were low on the robot -> higher clearance target
S2R_GAIN_SCALE = (0.6, 1.6)  # one factor on Kp and Kd per env and joint
_TURN = 2.0 * math.pi
S2R_MOTOR_VEL_LIMIT = 200.0  # drive vel_limit [motor turn/s] (was 70 on the first robot tests)
S2R_SERVO_VEL_LIMIT = {  # joint side [rad/s] = vel_limit * 2 pi / gear ratio (knee entry = knee motor)
    ".*_hip_joint": S2R_MOTOR_VEL_LIMIT * _TURN / 20.0,
    ".*_knee_joint": S2R_MOTOR_VEL_LIMIT * _TURN / 16.0,
    ".*_roll_joint": S2R_MOTOR_VEL_LIMIT * _TURN / 36.0,
}
S2R_VEL_LIMIT_SCALE = (0.9, 1.1)
S2R_TARGET_LIMITS = {  # = Pi IK clamps (wpos0 -45..179, wpos1 22..134, wpos2 +-35 deg)
    ".*_roll_joint": (-math.radians(35.0), math.radians(35.0)),
    ".*_hip_joint": (math.radians(-116.0), math.radians(108.0)),
    ".*_knee_joint": (math.radians(-44.0), math.radians(68.0)),
}
S2R_FRICTION = {"hip_knee": (0.0, 0.3), "roll": (0.0, 1.5)}  # [N*m, joint side]
S2R_GRAVITY_BIAS = math.radians(3.0)  # IMU roll / pitch offset range [rad]
S2R_CLEARANCE = 0.08  # swing-foot clearance target on flat ground [m] (was 0.06)
# step first instead of leaning / twisting with all feet planted (commands and pushes)
S2R_STALL_WEIGHT = -1.0  # per s of four-foot stance beyond 0.25 s while a step is needed (capped at 1 s)
S2R_ORIENTATION_WEIGHT = -2.5  # terrain_orientation (body tilt vs half the slope), was -1.5
S2R_ANG_VEL_XY_WEIGHT = -0.15  # was -0.1
# longer strides: the student RL policy swung for less than the 0.2 s air-time threshold on average
# (feet_air_time stayed negative, -0.024) and the robot walked at a 3.5 Hz trot
S2R_AIR_TIME_THRESHOLD = 0.25  # [s], was 0.2
S2R_AIR_TIME_WEIGHT = 0.5  # was 0.25 (x 1..2 on stairs from the scan step height, unchanged)
S2R_AIR_TIME_MAX_EXCESS = 0.15  # air time counts up to threshold + 0.15 = 0.4 s (no reward for hopping)


def _sim2real(cfg):
    """Sim-to-real round 1 (see the notes above S2R_GAIN_SCALE)."""
    actuators = {
        name: replace(
            act,
            gain_scale_range=S2R_GAIN_SCALE,
            gain_scale_coupled=True,
            target_limits=dict(S2R_TARGET_LIMITS),
            servo_vel_limit=dict(S2R_SERVO_VEL_LIMIT),
            servo_vel_limit_scale_range=S2R_VEL_LIMIT_SCALE,
            friction_range=S2R_FRICTION[name],
        )
        for name, act in cfg.scene.robot.actuators.items()
    }
    cfg.scene.robot = replace(cfg.scene.robot, actuators=actuators)
    for group in (cfg.observations.policy, cfg.observations.student):
        group.projected_gravity.func = projected_gravity_biased
        group.projected_gravity.params = {"asset_cfg": SceneEntityCfg("robot"), "max_angle": S2R_GRAVITY_BIAS}
    cfg.rewards.foot_clearance.params["target_height"] = S2R_CLEARANCE
    # stepping instead of leaning: four-foot stall penalty, stand-still pose cost only while calm, more tilt cost
    cfg.rewards.stance_stall = RewTerm(
        func=stance_stall,
        weight=S2R_STALL_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
            "command_name": "base_velocity",
        },
    )
    cfg.rewards.stand_still.func = stand_still_calm
    cfg.rewards.terrain_orientation.weight = S2R_ORIENTATION_WEIGHT
    cfg.rewards.ang_vel_xy_l2.weight = S2R_ANG_VEL_XY_WEIGHT
    # longer strides
    cfg.rewards.feet_air_time.params["threshold"] = S2R_AIR_TIME_THRESHOLD
    cfg.rewards.feet_air_time.weight = S2R_AIR_TIME_WEIGHT
    cfg.rewards.feet_air_time.params["max_excess"] = S2R_AIR_TIME_MAX_EXCESS


@configclass
class CheondungRoughStudentS2REnvCfg(CheondungRoughStudentRLEnvCfg):
    """Student RL fine-tuning with the sim-to-real round-1 actuator / sensor model (resume from student RL)."""

    def __post_init__(self):
        super().__post_init__()
        _sim2real(self)


# ---- sim-to-real round 2: stairs and stride (S2R 12998 analysis 2026-11-23, no new robot data) --------------
# * stairs up fell in the S2R env from 6.5 cm (student RL 9999) to 5.2 cm (S2R 12998) on 6-8 cm steps and the
#   stairs levels went 4.35 -> 3.70 during S2R: the body tilt cost (-2.5) keeps the body from pitching into the
#   stairs -> back to -1.5 on stair tiles, -2.5 elsewhere (base -1.5 + extra -1.0 off the stairs)
# * strides did not lengthen (feet_air_time stayed at -0.06): lr sat at the 1e-5 floor because the policy std
#   had shrunk to 0.27 (KL ~ (d_mu / std)^2) -> resume from an init with std 0.4 (scripts/cheondung_set_std.py)
#   and feet_air_time weight 0.5 -> 1.0 (threshold 0.25 s, counted up to 0.4 s, unchanged)
S2R2_STAIRS = ("stairs_up", "stairs_down")
S2R2_ORIENTATION_BASE = -1.5  # all tiles
S2R2_ORIENTATION_EXTRA = -1.0  # all tiles except the stairs -> -2.5 there
S2R2_AIR_TIME_WEIGHT = 1.0


def _sim2real_round2(cfg):
    """Round 2 on top of _sim2real: stair-friendly tilt cost and a stronger air-time reward."""
    cfg.rewards.terrain_orientation.weight = S2R2_ORIENTATION_BASE
    cfg.rewards.terrain_orientation_extra = RewTerm(
        func=terrain_orientation_l2,
        weight=S2R2_ORIENTATION_EXTRA,
        params={"scanner_cfg": SceneEntityCfg("height_scanner"), "alpha": 0.5, "exclude_types": S2R2_STAIRS},
    )
    cfg.rewards.feet_air_time.weight = S2R2_AIR_TIME_WEIGHT


@configclass
class CheondungRoughStudentS2R2EnvCfg(CheondungRoughStudentS2REnvCfg):
    """S2R round 2 (stairs tilt, stride); resume from an S2R checkpoint with the policy std reset to 0.4."""

    def __post_init__(self):
        super().__post_init__()
        _sim2real_round2(self)


# ---- sim-to-real round 3: stride (S2R2 14900 evaluation 2026-11-23, no new robot data) -----------------------
# * S2R2 kept push / tracking and gained on stairs (fwd 5.2 -> 5.9 cm) but the gait did not change: flat 0.4 m/s
#   air time ~0.15 s, cadence ~2.6-2.8 Hz, stride ~0.13 m; feet_air_time stayed at -0.12 with weight 1.0 while the
#   std fell from the reset 0.40 back to 0.27 within ~1000 iterations -> keep exploring longer (entropy 0.003 ->
#   0.008 in the runner, std reset to 0.4 again) and feet_air_time weight 1.0 -> 1.5
# * steep uphill slopes: S2R2 14900 rises only 8.6 / 4.6 cm on 16-17.5 / 17.5-19 deg slope_up tiles (0.4 m/s,
#   S2R env) and then steps in place (also seen in the keyboard test); student RL 9999 in the pre-S2R env 10.1 /
#   8.2 cm. The slope_up training level fell from 7.2 (student RL) to 5.5 (S2R) and 5.6 (S2R2) while slope_down
#   and rough kept theirs. Knee limit -90 deg or nominal gains alone did not bring it back (3.4 / 5.4 cm on 17.5-19
#   deg), so the climb itself is made cheaper, as was done for the stairs: body tilt cost -1.5 on slope_up tiles
#   (S2R2 kept -2.5 there; the stairs went 5.2 -> 5.9 cm after the same change) and no mechanical power cost on
#   slope_up tiles (lifting the body needs the power; stairs_up is already excluded)
S2R3_AIR_TIME_WEIGHT = 1.5
S2R3_TILT_EXCLUDE = ("stairs_up", "stairs_down", "slope_up")  # terrain_orientation_extra off -> -1.5 there
S2R3_POWER_EXCLUDE = ("stairs_up", "slope_up")  # no mechanical_power cost on these tiles


@configclass
class CheondungRoughStudentS2R3EnvCfg(CheondungRoughStudentS2R2EnvCfg):
    """S2R round 3 (stride, steep uphill); resume from S2R2 with the std reset to 0.4, runner entropy 0.008."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time.weight = S2R3_AIR_TIME_WEIGHT
        self.rewards.terrain_orientation_extra.params["exclude_types"] = S2R3_TILT_EXCLUDE
        self.rewards.mechanical_power.params["exclude_types"] = S2R3_POWER_EXCLUDE



# ---- sim-to-real round 4: roll actuator matched to the real robot, command-gated roll motion cost -------------
# Real logs (RL9/RL10, S2R3 17899, 13 min) against sim_log (same command profile, 32 robots): walking forward at
# 0.35 m/s the body roll / yaw rate is 0.63 / 0.39 rad/s rms on the robot vs 0.31 / 0.15 in sim (pitch equal), and
# the roll joints move ~2x more (yaw mode, front vs rear roll: joint speed^2 4.6 vs 0.6 (rad/s)^2). The roll dead
# band (BACKLASH_MAX_ROLL 5 deg, a placeholder) and gearbox friction up to 1.5 N*m made the sim roll ignore small
# target changes, so the policy learned to swing the roll targets (yaw mode ~45 deg p2p) that the real roll follows:
# lateral rocking while walking straight (roll wear, KJ 2026-11-24).
S2R4_ROLL_BACKLASH_MAX = math.radians(1.5)  # like hip / knee (BACKLASH_MAX)
S2R4_ROLL_FRICTION = (0.0, 0.5)  # [N*m, joint side]
# Roll motion cost per mode (rewards.roll_mode_motion): side steps use lateral + diagonal, turning uses yaw +
# splay (both logs), straight walking and standing need none. The gates open with |vy| (std 0.15 m/s) and |wz|
# (std 0.3 rad/s), so a diagonal walk or a turn while walking keeps the roll free. Size: sim forward 0.35 m/s
# ~6 -> -0.12 per step (real robot now ~16)
S2R4_ROLL_MODE_WEIGHT = -0.02


@configclass
class CheondungRoughStudentS2R4EnvCfg(CheondungRoughStudentS2R3EnvCfg):
    """S2R round 4 (roll); resume from S2R3 17899 with the std reset to 0.4, runner entropy 0.005."""

    def __post_init__(self):
        super().__post_init__()
        acts = dict(self.scene.robot.actuators)
        acts["roll"] = replace(
            acts["roll"], backlash_range=(0.0, S2R4_ROLL_BACKLASH_MAX), friction_range=S2R4_ROLL_FRICTION
        )
        self.scene.robot = replace(self.scene.robot, actuators=acts)
        self.rewards.roll_mode_motion = RewTerm(
            func=roll_mode_motion,
            weight=S2R4_ROLL_MODE_WEIGHT,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["FL_roll_joint", "FR_roll_joint", "RL_roll_joint", "RR_roll_joint"],
                    preserve_order=True,
                ),
            },
        )


# ---- sim-to-real round 5: roll cost only for straight walking / standing on flat and rough ground --------------
# S2R4 20898 vs S2R3 17899 (S2R env, 0.4 m/s): roll motion walking forward halved (amplitude 9.9 / 8.1 / 7.2 / 10.9 ->
# 4.7 / 4.0 / 4.0 / 4.9 deg, FL FR RL RR; sim_log), flat sway 0.45 -> 0.37 rad/s, push falls 1.7 -> 1.3 %, but
# stairs up fwd 9.3 -> 5.0 cm, slope_up 17.5-19 deg 8.8 -> 4.1 cm and side tracking 0.73 -> 0.63 (flat), 0.70 -> 0.62
# (push). Side steps also use the yaw / splay roll modes (joint speed^2 1.4 -> 0.4 under S2R4) and the climbs need
# the roll. S2R5 keeps the S2R4 roll actuator, gates every roll mode with both commands (any side or turn command
# frees all roll motion) and drops the cost on stairs and slope_up tiles; resume from S2R3 17899 (stairs / slopes
# intact; S2R4 learned the calm roll within ~300 iterations).
S2R5_ROLL_EXCLUDE = ("stairs_up", "stairs_down", "slope_up")


@configclass
class CheondungRoughStudentS2R5EnvCfg(CheondungRoughStudentS2R4EnvCfg):
    """S2R round 5 (roll cost gate); resume from S2R3 17899 with the std reset to 0.4, runner entropy 0.005."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.roll_mode_motion.params["gate_all"] = True
        self.rewards.roll_mode_motion.params["exclude_types"] = S2R5_ROLL_EXCLUDE

# ---- S2R round 6: quiet standing ----------------------------------------------------------------------------
# S2R5 20899 accepted (S2R5 env vs S2R3 17899: stairs up fwd 10.8 -> 9.2 cm, slope_up 17.5-19 deg 10.1 -> 9.1 cm,
# flat tracking equal, forward roll amplitude -43 %). Standing (sim_log, zero command): feet off the ground
# 75 / 42 / 13 / 9 % of the time at 0-0.5 / 0.5-1 / 1-1.5 / 1.5-2 s after stopping (S2R3: 79 / 52 / 32 / 30 %);
# the real robot sways while standing. S2R6 adds stand_quiet (feet off the ground + 0.2 x sum qd^2 with a zero
# command and a calm body) and doubles the standing commands (rel_standing_envs 0.1 -> 0.2); resume from S2R5 20899.
S2R6_QUIET_WEIGHT = -0.5
S2R6_STANDING_ENVS = 0.2


@configclass
class CheondungRoughStudentS2R6EnvCfg(CheondungRoughStudentS2R5EnvCfg):
    """S2R round 6 (quiet standing); resume from S2R5 20899."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = S2R6_STANDING_ENVS
        self.rewards.stand_quiet = RewTerm(
            func=stand_quiet,
            weight=S2R6_QUIET_WEIGHT,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            },
        )


# ---- S2R round 7a: roll splay at speed (resume from S2R5 20899) ----------------------------------------------
# S2R6 (stand_quiet) not accepted (policy std 0.33 -> 0.62, everything degraded). S2R5 20899 on the robot
# (2026-11-24): forward 0.46 rear roll p95 outward 19-24 -> 7-10 deg vs S2R3, but forward boost 1.0 still
# 9-12 deg mean / 14-21 deg p95 outward (FL, RR most); backward almost none (slightly inward). Robot vs sim:
# the roll targets at boost were ~0 and the joints sat 8-10 deg outward of them (sim at 0.8: 4-6 deg), i.e. the
# legs are pushed outward under load; walking backward the policy aims 5-7 deg inward. All knees point forward
# (URDF, knee 4.8 cm ahead of the hip-foot line), so the legs differ between walking forward and backward.
# S2R7a: roll_mode_offset (squared roll angle in the yaw / splay / diagonal modes, command gate only) and a
# lower roll gain range (0.6-1.6 -> 0.4-1.6, the robot deflects ~2x more than the sim) so the policy learns to
# aim the roll inward under load as it already does backward.
S2R7_OFFSET_WEIGHT = -20.0  # was -1.0 for 20900-21400: cost was -0.0023 per s (1/20 of roll_mode_motion)
S2R7_ROLL_GAIN_SCALE = (0.4, 1.6)
S2R7_OFFSET_SAT = math.radians(15.0)  # roll_mode_offset saturates above ~15 deg (push recovery stays cheap)


@configclass
class CheondungRoughStudentS2R7EnvCfg(CheondungRoughStudentS2R5EnvCfg):
    """S2R round 7a (roll splay at speed); resume from S2R5 20899."""

    def __post_init__(self):
        super().__post_init__()
        acts = dict(self.scene.robot.actuators)
        acts["roll"] = replace(acts["roll"], gain_scale_range=S2R7_ROLL_GAIN_SCALE)
        self.scene.robot = replace(self.scene.robot, actuators=acts)
        self.rewards.roll_mode_offset = RewTerm(
            func=roll_mode_offset,
            weight=S2R7_OFFSET_WEIGHT,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["FL_roll_joint", "FR_roll_joint", "RL_roll_joint", "RR_roll_joint"],
                    preserve_order=True,
                ),
                "exclude_types": S2R5_ROLL_EXCLUDE,
                "sat": S2R7_OFFSET_SAT,
            },
        )


# ---- S2R round 8: identified actuator model + measured backlash (resume from S2R7a 23399) --------------------
# Chirp identification 2026-11-25 (scripts/cheondung_chirp_replay.py, 3 robot logs upright / on its back, manual
# rounds + two CMA-ES fits that agree within 0.05; project doc cheondung_actuator_fit_log): joint angle RMSE vs the
# robot 2.54 -> 0.95 deg against the nominal model. Findings that change the training model:
# * the low-frequency amplitude loss is a constant ~1 deg (stick band, independent of the chirp amplitude): the
#   tanh Coulomb term (friction_vel_eps 0.1 rad/s) acts like viscous friction at these speeds and never holds ->
#   stick-slip friction (stiction_range, elasto-plastic) instead of friction_range
# * identified centres (joint side, knee = knee motor): viscous roll / hip / knee 0.14 / 0.44 / 0.18 N*m*s/rad,
#   stiction 0.49 / 0.41 / 0.17 N*m, delay 1 step (5 ms), gain 1.0; the rear-left roll looked ~0.8 N*m
# * backlash measured at the foot (hold A): roll ~7.7, knee ~5, hip ~0.7 deg full width (sim had 0-1.5 deg)
# * the encoders sit on the motor side: the robot observes the motor, the sim observed the link ->
#   joint_pos_rel_motor_side in the actor groups (critic keeps the true link angle), homing offset +-2 deg
# * roll gain 0.4-1.6 (S2R7) emulated the soft roll under load; backlash + stiction now model it
# Static load test 2026-11-25 (hold B, 2 kg hanging from the foot, drive currents, nominal Kt = 8.27 / KV):
# * hip: motor torque ~0.85 of the load, deflection matches Kp 20 -> Kt and Kp nominal (gain centre 1.0)
# * roll: the motor saw only 1.4 of 4.9 N*m (4.1 deg) while the leg weight alone matched the nominal Kt ->
#   load-proportional gear friction (printed cycloid 18:1 + belt), stiction_load c ~0.65 with F_s 0.3 (chirp
#   unchanged with F_s 0.3), walking roll drive torque then matches the currents (fwd 5 N*m)
# * the knee whip / tracking in walking needs a lighter rotor, not a stiffer servo: armature x0.5 reproduces it
#   with Kp 1.0 (chirp equal), the stiff variants (Kp x2) did too but with 1.7x the measured knee drive torque
# * viscous saturation / less viscous friction: rejected (no knee whip, chirp worse)
# Ranges are per unit gain: friction_follows_gain multiplies viscous and stiction by the sampled Kp factor.
S2R8_VISCOUS = {
    "hip_knee": {".*_hip_joint": (0.3, 0.6), ".*_knee_joint": (0.1, 0.28)},
    "roll": (0.07, 0.25),
}
S2R8_STICTION = {
    "hip_knee": {".*_hip_joint": (0.25, 0.6), ".*_knee_joint": (0.08, 0.3)},
    "roll": (0.15, 0.5),
}
S2R8_STICTION_LOAD = {
    "hip_knee": {".*_hip_joint": (0.0, 0.25), ".*_knee_joint": (0.05, 0.4)},
    "roll": (0.45, 0.75),
}
# Id2 walking (policy 20899): armature x0.35 / knee c 0.3 closest (distance 0.230 vs 0.249 at x0.5, 0.287 nominal)
S2R8_ARMATURE_SCALE = (0.3, 0.75)
S2R8_BACKLASH = {  # full width [rad]
    "hip_knee": {".*_hip_joint": (math.radians(0.3), math.radians(1.2)), ".*_knee_joint": (math.radians(3.0), math.radians(6.0))},
    "roll": (math.radians(5.0), math.radians(9.0)),
}
S2R8_GAIN_SCALE = {"hip_knee": (0.8, 1.3), "roll": (0.8, 1.25)}
S2R8_JOINT_OFFSET = math.radians(2.0)
# identified centres for the evaluation env (S2R8Id): viscous / stiction / backlash per joint type, delay 1
S2R8_ID = {
    "viscous": {"roll": 0.14, "hip": 0.44, "knee": 0.18},
    "stiction": {"roll": 0.49, "hip": 0.41, "knee": 0.17},
    "backlash": {"roll": math.radians(7.7), "hip": math.radians(0.7), "knee": math.radians(5.0)},
}
_NO_LOAD = {"hip_knee": (0.0, 0.0), "roll": (0.0, 0.0)}


def _s2r8_actuators(cfg, viscous, stiction, backlash, gain, offset, delay=None, stiction_load=None,
                    follow_gain=False, armature_scale=ARMATURE_SCALE):
    acts = {}
    stiction_load = stiction_load or _NO_LOAD
    for name, act in cfg.scene.robot.actuators.items():
        ch = dict(
            friction_range=(0.0, 0.0),
            viscous_range=viscous[name],
            stiction_range=stiction[name],
            stiction_load_range=stiction_load[name],
            friction_follows_gain=follow_gain,
            backlash_range=backlash[name],
            gain_scale_range=gain[name],
            joint_offset_range=offset,
        )
        if delay is not None:
            ch.update(min_delay=delay, max_delay=delay)
        acts[name] = replace(act, **ch)
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)
    for group in (cfg.observations.policy, cfg.observations.student):
        group.joint_pos.func = joint_pos_rel_motor_side
    cfg.events.randomize_armature.params["armature_distribution_params"] = armature_scale


@configclass
class CheondungRoughStudentS2R8EnvCfg(CheondungRoughStudentS2R7EnvCfg):
    """S2R round 8 (identified actuators, measured backlash, motor-side joint observation); resume from 23399."""

    def __post_init__(self):
        super().__post_init__()
        _s2r8_actuators(self, S2R8_VISCOUS, S2R8_STICTION, S2R8_BACKLASH, S2R8_GAIN_SCALE, S2R8_JOINT_OFFSET,
                        stiction_load=S2R8_STICTION_LOAD, follow_gain=True, armature_scale=S2R8_ARMATURE_SCALE)


def _s2r8_id(cfg, stiff=1.0, arm=1.0, visc=1.0, vsat=None, lc=None, stiction=None, kd=1.0, delay=1):
    """Actuators fixed at the identified centres. stiff scales Kp, Kd, viscous and stiction together (the chirp in
    the air only fixes their ratios), arm scales the reflected rotor inertia (not identified by the chirp). Both take
    one factor or a dict {"roll": f, "hip": f, "knee": f} (knee = knee motor; its rotor inertia also loads the hip
    joint, so the hip armature is hip_own * f_hip + knee_rotor * f_knee). visc scales the viscous friction only,
    vsat bounds the viscous torque [N*m] (one value for all joints), lc sets the load-proportional stiction
    coefficient {"roll": c, "hip": c, "knee": c} (gear mesh friction, see CheondungMotorCfg.stiction_load_range),
    stiction overrides stiction centres {"roll": F_s, ...}, kd scales Kd only (drive velocity gain, one factor or a
    dict), delay is the command delay [physics steps of 5 ms]. Armature randomization stays x U(0.75, 1.25)."""
    per = lambda x: x if isinstance(x, dict) else {"roll": x, "hip": x, "knee": x}  # noqa: E731
    sf, af, kf = per(stiff), per(arm), per(kd)
    c = dict(S2R8_ID, stiction=dict(S2R8_ID["stiction"], **(stiction or {})))
    one = lambda k, f: {  # noqa: E731
        "hip_knee": {".*_hip_joint": (f["hip"] * c[k]["hip"],) * 2, ".*_knee_joint": (f["knee"] * c[k]["knee"],) * 2},
        "roll": (f["roll"] * c[k]["roll"],) * 2,
    }
    unit = {"roll": 1.0, "hip": 1.0, "knee": 1.0}
    vf = {k: sf[k] * visc for k in sf}
    _s2r8_actuators(cfg, one("viscous", vf), one("stiction", sf), one("backlash", unit),
                    {"hip_knee": (1.0, 1.0), "roll": (1.0, 1.0)}, 0.0, delay=delay)
    acts = {}
    for name, act in cfg.scene.robot.actuators.items():
        kp0, kd0 = float(act.stiffness), float(act.damping)
        if name == "roll":
            ch = dict(stiffness=kp0 * sf["roll"], damping=kd0 * sf["roll"] * kf["roll"], armature=float(act.armature) * af["roll"])
        else:
            a_knee = float(act.armature[".*_knee_joint"])
            a_hip_own = float(act.armature[".*_hip_joint"]) - a_knee
            ch = dict(
                stiffness={".*_hip_joint": kp0 * sf["hip"], ".*_knee_joint": kp0 * sf["knee"]},
                damping={".*_hip_joint": kd0 * sf["hip"] * kf["hip"], ".*_knee_joint": kd0 * sf["knee"] * kf["knee"]},
                armature={".*_hip_joint": a_hip_own * af["hip"] + a_knee * af["knee"], ".*_knee_joint": a_knee * af["knee"]},
            )
        if vsat is not None:
            ch["viscous_sat"] = vsat
        if lc is not None:
            ch["stiction_load_range"] = (
                (lc["roll"],) * 2 if name == "roll"
                else {".*_hip_joint": (lc["hip"],) * 2, ".*_knee_joint": (lc["knee"],) * 2})
        acts[name] = replace(act, **ch)
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)


@configclass
class CheondungS2R8IdEnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: the S2R8 env with the actuators fixed at the identified centres (no actuator
    randomization except voltage / servo limit), delay 1 step, no homing offset. For sim_log vs robot logs."""

    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self)


# walking-level check of what the chirp cannot see (evaluation only): stiffness scale and rotor inertia
@configclass
class CheondungS2R8IdS15EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff=1.5)


@configclass
class CheondungS2R8IdS2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff=2.0)


@configclass
class CheondungS2R8IdA05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, arm=0.5)


@configclass
class CheondungS2R8IdS15A05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff=1.5, arm=0.5)


# knee motor only (the all-joint variants: the knee wants a faster motor, the roll gets worse when stiffer)
@configclass
class CheondungS2R8IdK2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 1.0, "knee": 2.0})


@configclass
class CheondungS2R8IdKA05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, arm={"roll": 1.0, "hip": 1.0, "knee": 0.5})


@configclass
class CheondungS2R8IdK15KA07EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 1.0, "knee": 1.5}, arm={"roll": 1.0, "hip": 1.0, "knee": 0.7})


# hip + knee motors together (roll unchanged): chirp knee-only stiffening did not help (relative knee = knee motor -
# hip), hip x1.25 + knee x2 was the best chirp fit so far
@configclass
class CheondungS2R8IdH125K2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 1.25, "knee": 2.0})


@configclass
class CheondungS2R8IdHK15EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 1.5, "knee": 1.5})


@configclass
class CheondungS2R8IdHK2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 2.0, "knee": 2.0})


@configclass
class CheondungS2R8IdH15K2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 1.5, "knee": 2.0})


# hold B confirmed Kp ~20 (hip 20.5, roll 19.8 N*m/rad from the drive currents): test whether the linear viscous term
# (0.44 N*m*s/rad on the hip, identified at chirp speeds <= ~2.5 rad/s) over-damps the fast swing (~8 rad/s)
@configclass
class CheondungS2R8IdV05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, visc=0.5)


@configclass
class CheondungS2R8IdV0EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, visc=0.0)


@configclass
class CheondungS2R8IdVS1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, vsat=1.0)


@configclass
class CheondungS2R8IdVS05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, vsat=0.5)


# load-proportional gear friction (hold test 2026-11-25, RL foot, free-hanging 2 kg: roll motor saw 1.4 of 4.9 N*m,
# hip ~0.85 of the load) -> roll c ~0.6, hip ~0.1; knee (printed cycloid like the roll) unknown
_LC = {"roll": 0.6, "hip": 0.1, "knee": 0.0}


@configclass
class CheondungS2R8IdLC6EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, lc=_LC)


@configclass
class CheondungS2R8IdLC6K4EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, lc=dict(_LC, knee=0.4))


@configclass
class CheondungS2R8IdLC6HK2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 2.0, "knee": 2.0}, lc=_LC)


@configclass
class CheondungS2R8IdLC6HK15A05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, stiff={"roll": 1.0, "hip": 1.5, "knee": 1.5}, arm={"roll": 1.0, "hip": 0.5, "knee": 0.5}, lc=_LC)


# second identified model (static load test): Kp 1.0, armature x0.5, roll F_s 0.3 + load friction 0.65, hip 0.15
_ID2 = dict(arm={"roll": 0.5, "hip": 0.5, "knee": 0.5}, lc={"roll": 0.65, "hip": 0.15, "knee": 0.0},
            stiction={"roll": 0.3})


@configclass
class CheondungS2R8Id2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **_ID2)


@configclass
class CheondungS2R8Id2A035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID2, arm={"roll": 0.35, "hip": 0.35, "knee": 0.35}))


@configclass
class CheondungS2R8Id2K3EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID2, lc={"roll": 0.65, "hip": 0.15, "knee": 0.3}))


@configclass
class CheondungS2R8Id2H075EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID2, arm={"roll": 0.5, "hip": 0.75, "knee": 0.5}))


# touchdown match (2026-12-07, evaluation only): Id2 + knee load friction 0.3 (stance sag 27.6 vs robot 25.1 mm)
# plus drive damping / rotor inertia / delay variants from the walking replay (robot targets, fixed base)
_ID3 = dict(_ID2, lc={"roll": 0.65, "hip": 0.15, "knee": 0.3})


@configclass
class CheondungS2R8Id3K3Kd05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}))


@configclass
class CheondungS2R8Id3K3A1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, arm={"roll": 0.5, "hip": 1.0, "knee": 1.0}))


@configclass
class CheondungS2R8Id3K3Kd05A1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, arm={"roll": 0.5, "hip": 1.0, "knee": 1.0}))


@configclass
class CheondungS2R8Id3K3Kd075A1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.75, "knee": 0.75}, arm={"roll": 0.5, "hip": 1.0, "knee": 1.0}))


@configclass
class CheondungS2R8Id3K3D3EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, delay=3))


@configclass
class CheondungS2R8Id3K3D6EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, delay=6))


@configclass
class CheondungS2R8Id3K3Kd05D3EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, delay=3))


@configclass
class CheondungS2R8Id3K3Kd05D6EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, delay=6))


@configclass
class CheondungS2R8Id3K3HK15A1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, stiff={"roll": 1.0, "hip": 1.5, "knee": 1.5}, arm={"roll": 0.5, "hip": 1.0, "knee": 1.0}))


@configclass
class CheondungS2R8Id3K45EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}))

@configclass
class CheondungS2R8Id3K3Kd035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}))


@configclass
class CheondungS2R8Id3K3Kd025EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}))


@configclass
class CheondungS2R8Id3K3Kd05A035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, arm={"roll": 0.5, "hip": 0.35, "knee": 0.35}))


@configclass
class CheondungS2R8Id3K3Kd035A035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, arm={"roll": 0.5, "hip": 0.35, "knee": 0.35}))


@configclass
class CheondungS2R8Id3K3Kd05HEnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 1.0}))


@configclass
class CheondungS2R8Id3K3Kd05KEnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 1.0, "knee": 0.5}))


@configclass
class CheondungS2R8Id3K3Kd05REnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 0.5, "hip": 0.5, "knee": 0.5}))


@configclass
class CheondungS2R8Id3K45Kd05EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}))

@configclass
class CheondungS2R8Id3K3Kd05D8EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, delay=8))


@configclass
class CheondungS2R8Id3K3Kd035D6EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=6))


@configclass
class CheondungS2R8Id3K3Kd035D8EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=8))


@configclass
class CheondungS2R8Id3K3Kd05D10EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, delay=10))


@configclass
class CheondungS2R8Id3K45Kd05D6EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, delay=6))


@configclass
class CheondungS2R8Id3K3Kd05D6OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.5, "knee": 0.5}, delay=6))
        for group in (self.observations.policy, self.observations.student):
            for term in (group.joint_pos, group.joint_vel):
                term.delay_min_lag, term.delay_max_lag = 1, 1

@configclass
class CheondungS2R8Id3K3Kd035D8A035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, arm={"roll": 0.5, "hip": 0.35, "knee": 0.35}, delay=8))


@configclass
class CheondungS2R8Id3K3Kd025D8EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}, delay=8))


@configclass
class CheondungS2R8Id3K3Kd03D8EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.3, "knee": 0.3}, delay=8))


@configclass
class CheondungS2R8Id3K3Kd035D10EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=10))


@configclass
class CheondungS2R8Id3K45Kd035D8EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=8))


@configclass
class CheondungS2R8Id3K3Kd025D8A035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}, arm={"roll": 0.5, "hip": 0.35, "knee": 0.35}, delay=8))

def _joint_obs_lag(cfg, steps):
    """Fixed joint observation latency [policy steps] in the actor groups (evaluation)."""
    for group in (cfg.observations.policy, cfg.observations.student):
        for term in (group.joint_pos, group.joint_vel):
            term.delay_min_lag, term.delay_max_lag = steps, steps


@configclass
class CheondungS2R8Id3K45Kd035D6EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=6))


@configclass
class CheondungS2R8Id3K45Kd035D6OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=6))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8Id3K45Kd025D6OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}, delay=6))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8Id3K45Kd035D6OL1A035EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, arm={"roll": 0.5, "hip": 0.35, "knee": 0.35}, delay=6))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8Id3K45Kd035D4OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=4))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8Id3K45Kd035D6OL2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.35, "knee": 0.35}, delay=6))
        _joint_obs_lag(self, 2)

@configclass
class CheondungS2R8Id3K45Kd025D4OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}, delay=4))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8Id3K45Kd02D6OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.2, "knee": 0.2}, delay=6))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8Id3K45Kd025D5OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}, delay=5))
        _joint_obs_lag(self, 1)


@configclass
class CheondungS2R8M2EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: model M (Id3K45Kd025D5OL1) with the knee rotor cross inertia between hip and knee
    (CheondungMotorCfg.rotor_coupling = 1) and the rotor inertia refit on the single-joint chirp of 2026-12-12
    (roll 0.5, hip 0.75, knee 0.75 x nominal). No armature randomization (the cross term takes the knee rotor
    inertia from the cfg)."""

    def __post_init__(self):
        super().__post_init__()
        _m2(self)


def _m2(cfg, arm=0.75, knee_visc=None):
    """Model M with the knee rotor cross inertia; arm = rotor inertia scale of hip and knee, knee_visc overrides the
    knee viscous friction [N*m*s/rad] (M: 0.18)."""
    _s2r8_id(cfg, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.45}, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25},
                         arm={"roll": 0.5, "hip": arm, "knee": arm}, delay=5))
    _joint_obs_lag(cfg, 1)
    acts = dict(cfg.scene.robot.actuators)
    ch = dict(rotor_coupling=1.0)
    if knee_visc is not None:
        ch["viscous_range"] = dict(acts["hip_knee"].viscous_range, **{".*_knee_joint": (knee_visc, knee_visc)})
    acts["hip_knee"] = replace(acts["hip_knee"], **ch)
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)
    cfg.events.randomize_armature.params["armature_distribution_params"] = (1.0, 1.0)


def _m2_random(cfg, arm_scale=(0.8, 1.35), knee_visc=(0.18, 0.45)):
    """M2 with the ranges the refit of 2026-12-12 left open: rotor inertia 0.75 x (0.8 .. 1.35) = 0.6 .. 1.0 x nominal
    per motor (randomize_rotor_inertia keeps the hip / knee pair consistent) and knee viscous friction 0.18 .. 0.45."""
    _m2(cfg)
    acts = dict(cfg.scene.robot.actuators)
    acts["hip_knee"] = replace(acts["hip_knee"], viscous_range=dict(acts["hip_knee"].viscous_range, **{".*_knee_joint": knee_visc}))
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)
    cfg.events.randomize_armature = EventTerm(func=randomize_rotor_inertia, mode="startup",
                                              params={"asset_cfg": ACT, "scale_range": arm_scale})


M3_ENC_LAG = (4, 4)        # physics steps (20 ms) after the command delay
M3_ENC_TAU = (0.02, 0.02)  # s


def _m3(cfg, lag=M3_ENC_LAG, tau=M3_ENC_TAU):
    """M2 + servo lag in the modelled encoder reading (CheondungMotorCfg.encoder_lag_range / encoder_tau_range)."""
    acts = dict(cfg.scene.robot.actuators)
    for name in ("hip_knee", "roll"):
        acts[name] = replace(acts[name], encoder_lag_range=lag, encoder_tau_range=tau)
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)


@configclass
class CheondungS2R8M3EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: M2 + encoder servo lag (20 ms + first order 20 ms after the command delay)."""

    def __post_init__(self):
        super().__post_init__()
        _m2(self)
        _m3(self)


def _m4(cfg):
    """M3 + motor-side joint velocity in the actor groups (CheondungMotorCfg.encoder_vel)."""
    acts = dict(cfg.scene.robot.actuators)
    for name in ("hip_knee", "roll"):
        acts[name] = replace(acts[name], encoder_vel=True)
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)
    for group in (cfg.observations.policy, cfg.observations.student):
        group.joint_vel.func = joint_vel_rel_motor_side


M5_ROLL_STICTION = 0.15  # N*m (M: 0.30)
M5_ROLL_LOAD = 0.45      # load-proportional stiction coefficient (M: 0.65)


def _m5(cfg, stiction=M5_ROLL_STICTION, load=M5_ROLL_LOAD):
    """Roll friction refit of 2026-12-12 (encoder model with servo lag, chirps lying 12-11 and hanging 11-24): with
    0.30 / 0.65 the loaded roll links stay stuck in the sim while the robot's move; every pair on the line
    0.05-0.10 / 0.65, 0.15 / 0.45, 0.20-0.25 / 0.30 fits both logs equally (roll encoder RMSE 1.15 -> 0.8 deg)."""
    acts = dict(cfg.scene.robot.actuators)
    acts["roll"] = replace(acts["roll"], stiction_range=(stiction, stiction), stiction_load_range=(load, load))
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)


@configclass
class CheondungS2R8M5EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: M4 + roll friction refit (stiction 0.15, load coefficient 0.45)."""

    def __post_init__(self):
        super().__post_init__()
        _m2(self)
        _m3(self)
        _m4(self)
        _m5(self)


def _m5_stress(cfg, mu=None, mass=None, com_x=None, delay=None, volt=None):
    """Evaluation only: model M5 with one or more conditions fixed at or beyond the edge of the training ranges.
    mu = (static, dynamic) friction of the robot bodies (the floor is 1.0, combined by multiplication; training
    0.5-1.2 / 0.4-1.0), mass = base mass factor (training 0.8-1.25), com_x = base centre of mass shift [m]
    (training +-0.05), delay = command delay [physics steps of 5 ms] (M5: 5), volt = battery voltage / 22.2 V
    (training 0.89-1.135; the robot stops below 20 V = 0.90)."""
    ev = cfg.events
    if mu is not None:
        ev.physics_material.params["static_friction_range"] = (mu[0], mu[0])
        ev.physics_material.params["dynamic_friction_range"] = (mu[1], mu[1])
    if mass is not None:
        ev.add_base_mass.params["mass_distribution_params"] = (mass, mass)
    if com_x is not None:
        ev.base_com.params["com_range"] = {"x": (com_x, com_x), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    ch = {}
    if delay is not None:
        ch.update(min_delay=delay, max_delay=delay)
    if volt is not None:
        ch.update(voltage_scale_range=(volt, volt))
    if ch:
        cfg.scene.robot = replace(
            cfg.scene.robot, actuators={k: replace(a, **ch) for k, a in cfg.scene.robot.actuators.items()})


M5_STRESS = {
    "MuLo": dict(mu=(0.35, 0.30)),
    "Load": dict(mass=1.4),
    "ComF": dict(com_x=0.08),
    "ComB": dict(com_x=-0.08),
    "Delay8": dict(delay=8),
    "VoltLo": dict(volt=0.85),
    "All": dict(mu=(0.40, 0.32), mass=1.25, delay=7, volt=0.89),
}


def _m5_stress_cls(key):
    @configclass
    class _Cfg(CheondungRoughStudentS2R8EnvCfg):
        def __post_init__(self):
            super().__post_init__()
            _m2(self)
            _m3(self)
            _m4(self)
            _m5(self)
            _m5_stress(self, **M5_STRESS[key])

    _Cfg.__name__ = _Cfg.__qualname__ = f"CheondungS2R8M5{key}EnvCfg"
    return _Cfg


CheondungS2R8M5MuLoEnvCfg = _m5_stress_cls("MuLo")
CheondungS2R8M5LoadEnvCfg = _m5_stress_cls("Load")
CheondungS2R8M5ComFEnvCfg = _m5_stress_cls("ComF")
CheondungS2R8M5ComBEnvCfg = _m5_stress_cls("ComB")
CheondungS2R8M5Delay8EnvCfg = _m5_stress_cls("Delay8")
CheondungS2R8M5VoltLoEnvCfg = _m5_stress_cls("VoltLo")
CheondungS2R8M5AllEnvCfg = _m5_stress_cls("All")


@configclass
class CheondungS2R8M4EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: M3 + motor-side joint velocity reading."""

    def __post_init__(self):
        super().__post_init__()
        _m2(self)
        _m3(self)
        _m4(self)


@configclass
class CheondungS2R8M2REnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: M2 with randomized rotor inertia and knee damping (robustness of a policy over the open range)."""

    def __post_init__(self):
        super().__post_init__()
        _m2_random(self)


@configclass
class CheondungS2R8M2Kv30EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: M2 with knee viscous friction 0.30 (walking replay wants more knee damping than the chirp)."""

    def __post_init__(self):
        super().__post_init__()
        _m2(self, knee_visc=0.30)


@configclass
class CheondungS2R8M2A10Kv30EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """Evaluation only: M2 with rotor inertia hip / knee 1.0 x nominal and knee viscous friction 0.30."""

    def __post_init__(self):
        super().__post_init__()
        _m2(self, arm=1.0, knee_visc=0.30)


@configclass
class CheondungS2R8Id3K6Kd025D6OL1EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _s2r8_id(self, **dict(_ID3, lc={"roll": 0.65, "hip": 0.15, "knee": 0.6}, kd={"roll": 1.0, "hip": 0.25, "knee": 0.25}, delay=6))
        _joint_obs_lag(self, 1)

# ---- diagnostics (evaluation only, never trained): why the S2R policies stall on steep uphill slopes ---------
# S2R2 14900 / S2R 12998 / student RL 9999 in the S2R env, slope_up 0.4 m/s: the base rises only ~8.6 cm on
# 16-17.5 deg and ~4.6 cm on 17.5-19 deg (~0.3 / 0.15 m up the slope), then the robot steps in place; student RL
# 4700 in the pre-S2R env rose 13.9 cm on 17.5-19 deg. Each variant removes one S2R actuator change:
#   DiagKnee  knee target lower limit -44 -> -90 deg (Pi IK clamp wpos1 <= 134; the downhill rear legs stretch)
#   DiagGain  nominal drive strength: gain scale fixed at 1, no gearbox / roll friction
S2R_DIAG_KNEE_LIMITS = (math.radians(-90.0), math.radians(68.0))


@configclass
class CheondungS2RDiagKneeEnvCfg(CheondungRoughStudentS2REnvCfg):
    """S2R env with the knee target lower limit at -90 deg instead of -44 deg (evaluation only)."""

    def __post_init__(self):
        super().__post_init__()
        acts = dict(self.scene.robot.actuators)
        hk = acts["hip_knee"]
        lim = dict(hk.target_limits)
        lim[".*_knee_joint"] = S2R_DIAG_KNEE_LIMITS
        acts["hip_knee"] = replace(hk, target_limits=lim)
        self.scene.robot = replace(self.scene.robot, actuators=acts)


@configclass
class CheondungS2RDiagGainEnvCfg(CheondungRoughStudentS2REnvCfg):
    """S2R env with nominal drive strength: gain scale 1, no joint friction (evaluation only)."""

    def __post_init__(self):
        super().__post_init__()
        acts = {
            name: replace(act, gain_scale_range=(1.0, 1.0), friction_range=(0.0, 0.0))
            for name, act in self.scene.robot.actuators.items()
        }
        self.scene.robot = replace(self.scene.robot, actuators=acts)


# ---- S2R round 9: stairs up and roll swing at boost (resume from S2R8 25398) --------------------------------
# Robot test of 25398 (RL17, 2026-11-26, KJ): walking very stable (no stamping), speed fine, roll tracking much
# better (almost perfect without boost); wanted: stronger stair climbing and a calmer roll at boost. Video at boost:
# each swing leg rolls out and back once per step (not a held splay), the mean stance looks normal.
# Sim (S2R8 env / S2R8Id2): stairs up forward climb collapses from 8 cm steps (8-12 cm: 4.2 / 3.6 / 3.8 / 1.3 cm,
# stumble 1-2 /s, leg hit up to 45 %), front foot apex 1.7 cm at 0.46 m/s; forward 1.0 roll p2p 7-12 deg vs
# 3-4 deg at 0.46. S2R9 keeps everything else of S2R8 (the gait the robot liked) and only:
# * stairs_up tiles 0.15 -> 0.22 (boxes 0.10 -> 0.06, slope_down 0.125 -> 0.095; flat / rough, where the boost
#   commands are drawn, unchanged)
# * an extra swing-height reward on stairs_up / stairs_down tiles only: tip above the highest ground within
#   7.5 cm (the next stair edge), target 8 cm + min(7 cm, 1.0 x step spread), sharper std (0.02) than the
#   general term (0.05, unchanged)
# * roll_mode_motion x (1 + 4 (|vx| - 0.5)) above 0.5 m/s, capped at x3 (x3 from 1.0 m/s; flat / rough only)
# The policy std is not reset (no new exploration of the gait).
S2R9_TERRAIN_PROPORTIONS = {"stairs_up": 0.22, "boxes": 0.06, "slope_down": 0.095}
S2R9_STAIRS_CLEAR = dict(weight=1.0, target_height=0.08, std=0.02, target_gain=1.0, target_extra_max=0.07)
S2R9_ROLL_VX = dict(vx_gain=4.0, vx0=0.5, vx_scale_max=3.0)


@configclass
class CheondungRoughStudentS2R9EnvCfg(CheondungRoughStudentS2R8EnvCfg):
    """S2R round 9 (stairs up, roll swing at boost); resume from S2R8 25398, std not reset."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, prop in S2R9_TERRAIN_PROPORTIONS.items():
            gen.sub_terrains[name].proportion = prop
        self.scene.terrain.terrain_generator = gen
        c = dict(S2R9_STAIRS_CLEAR)
        w = c.pop("weight")
        params = dict(self.rewards.foot_clearance.params, **c)
        params["include_types"] = S2R2_STAIRS
        self.rewards.foot_clearance_stairs = RewTerm(func=foot_clearance_scan_tiles, weight=w, params=params)
        self.rewards.roll_mode_motion.params.update(S2R9_ROLL_VX)


# S2R9b (2026-11-26 08:00): S2R9 27400 climbs stairs much better (8-12 cm forward 4.2 -> 11.3 cm, leg hit 6.9 ->
# 2.0 %) but walks slower forward (flat 0.4 ratio 0.86 -> 0.79, S2R8Id2 boost 1.0: 0.71 -> 0.58 m/s); the x3 roll
# motion cost at speed is the likely cause. Short continuation from 27775 with the speed scaling cut to x1.5.
S2R9B_ROLL_VX = dict(vx_gain=1.0, vx0=0.5, vx_scale_max=1.5)


@configclass
class CheondungRoughStudentS2R9bEnvCfg(CheondungRoughStudentS2R9EnvCfg):
    """S2R9 with a milder roll motion cost at speed."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.roll_mode_motion.params.update(S2R9B_ROLL_VX)



# ---- S2R round 10: roll lift in the swing (prepared 2026-11-28, KJ: "prepare only") ---------------------------
# The robot (25398 / 29600) lifts each swing leg with the hip roll when walking straight, most at boost: one cycloid
# lobe (10 deg) outward raises the tip ~18 mm because the leg plane sits 84 mm outboard of the roll axis, so the
# roll is the cheapest way to earn foot_clearance (which does not care which joint lifts the foot), while the knee
# swing shrank (S2R8: front knee p2p 44 -> 22 deg, apex 1.3-1.8 cm). The existing costs (roll_deviation L1 -0.2,
# roll_mode_motion -0.02 on all roll motion, roll_mode_offset) charge the stance roll too; the x3 speed scaling of
# S2R9 slowed the gait (S2R9b cut it to x1.5). Two candidates, both from S2R9b 29600 (the robot policy), std kept:
# * S2R10a: roll_swing_motion - roll speed^2 of the legs in the air only (stance free), straight walking only,
#   x2 at boost (vx_gain 2 above 0.5 m/s), stairs / slope_up excluded
# * S2R10b: roll-free clearance - foot_clearance and foot_clearance_stairs measure the tip height without the part
#   that the hip roll adds (rewards.roll_lift_dz), so only hip pitch / knee lift earn them
# Compare after ~400 iterations: roll p2p walking forward 0.46 / 1.0, knee swing and tip apex, flat tracking, falls,
# stairs climb (evaluation scripts of S2R9).
S2R10A_SWING_WEIGHT = -0.05  # roll_mode_motion is -0.02 on all four roll speeds (x1.5 at boost)
S2R10A_SWING = dict(vx_gain=2.0, vx0=0.5, vx_scale_max=2.0)
HIPS_ORDERED = ["FL_hip", "FR_hip", "RL_hip", "RR_hip"]


@configclass
class CheondungRoughStudentS2R10aEnvCfg(CheondungRoughStudentS2R9bEnvCfg):
    """S2R10a: S2R9b + roll speed cost on the swing legs only; resume from S2R9b 29600, std not reset."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.roll_swing_motion = RewTerm(
            func=roll_swing_motion,
            weight=S2R10A_SWING_WEIGHT,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["FL_roll_joint", "FR_roll_joint", "RL_roll_joint", "RR_roll_joint"],
                    preserve_order=True,
                ),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "exclude_types": S2R5_ROLL_EXCLUDE,
                **S2R10A_SWING,
            },
        )


@configclass
class CheondungRoughStudentS2R10bEnvCfg(CheondungRoughStudentS2R9bEnvCfg):
    """S2R10b: S2R9b with roll-free foot clearance (general and stairs terms); resume from S2R9b 29600."""

    def __post_init__(self):
        super().__post_init__()
        for name in ("foot_clearance", "foot_clearance_stairs"):
            term = getattr(self.rewards, name)
            feet = term.params["asset_cfg"]
            term.params["asset_cfg"] = SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)
            term.params["hip_cfg"] = SceneEntityCfg("robot", body_names=HIPS_ORDERED, preserve_order=True)
            assert feet.name == "robot"


# ---- S2R round 11: soft touchdown on the matched actuator model (KJ 2026-12-07 10:13) ------------------------
# Robot (29600): the feet swing past the touchdown point and are pulled back and down onto the ground (approach
# 131-144 deg, overshoot 13-22 mm, down 0.37-0.62 m/s); in the S2R8Id2 sim the same policy sweeps the front feet onto
# the ground (24-41 deg). Model matched to the robot (project doc cheondung_touchdown_diag_2026-12-07, eval env
# S2R8Id3K45Kd025D5OL1, distance 2.61 -> 0.80, chirp RMSE -5 %, drive torque unchanged): knee load friction 0.45,
# hip / knee Kd x0.25, command delay 25 ms, joint observation lag 20 ms. S2R11 = S2R9b with the training ranges
# moved around that model (per env and joint, so each leg draws its own values - the robot FL is the one leg the
# model does not reproduce):
# * Kd only x U(0.2, 0.5) on hip / knee (kd_scale_range, on top of the coupled Kp / Kd gain 0.8-1.3)
# * command delay 3-6 physics steps (15-30 ms, was 0-4); joint observation lag stays 0-1 policy step
# * knee load-proportional stiction 0.3-0.6 (was 0.05-0.4); hip / roll ranges and armature x0.3-0.75 unchanged
# * touchdown_velocity: foot speed just before contact, down^2 + backward^2 (heading frame), weight -2.0, ramped
#   in over the first 300 iterations; foot_clearance (swing height) stays as it is
# Resume from S2R9b 29600 (the robot policy), std not reset.
S2R11_KD_SCALE = {"hip_knee": (0.2, 0.5), "roll": (1.0, 1.0)}
S2R11_DELAY = (3, 6)
S2R11_STICTION_LOAD_KNEE = (0.3, 0.6)
S2R11_TOUCHDOWN = dict(weight=-2.0, back_weight=1.0, ramp_steps=300 * 24)


@configclass
class CheondungRoughStudentS2R11EnvCfg(CheondungRoughStudentS2R9bEnvCfg):
    """S2R11: S2R9b on the matched actuator ranges + touchdown velocity cost; resume from 29600, std not reset."""

    def __post_init__(self):
        super().__post_init__()
        acts = {}
        for name, act in self.scene.robot.actuators.items():
            ch = dict(kd_scale_range=S2R11_KD_SCALE[name], min_delay=S2R11_DELAY[0], max_delay=S2R11_DELAY[1])
            if name == "hip_knee":
                ch["stiction_load_range"] = dict(S2R8_STICTION_LOAD["hip_knee"], **{".*_knee_joint": S2R11_STICTION_LOAD_KNEE})
            acts[name] = replace(act, **ch)
        self.scene.robot = replace(self.scene.robot, actuators=acts)
        c = dict(S2R11_TOUCHDOWN)
        w = c.pop("weight")
        self.rewards.touchdown_velocity = RewTerm(
            func=touchdown_velocity,
            weight=w,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                "command_name": "base_velocity",
                **c,
            },
        )


# ---- S2R11b / S2R11c (KJ 2026-12-07 16:35: keep the old numbers, improve touchdown, change the rewards as needed) ---
# S2R11 31599 landed softly on the matched env (angles 45-74 deg, overshoot 1-5 mm, vz -30..-60 %) but lost speed
# tracking (1.0 m/s: 0.78 -> 0.57 of the command), lifted the feet 10-20 mm less and got worse on stairs.
# S2R11b: touchdown weight -2.0 -> -0.75 and a swing apex floor (3.5 cm tip lift above the lift-off ground, cost
#          ((0.035 - apex) / 1 cm)^2 per touchdown, weight -0.2).
# S2R11c: control - the S2R11 actuator ranges only, no touchdown / apex terms (what do the ranges alone cost?).
S2R11B_TOUCHDOWN_WEIGHT = -0.75
S2R11B_APEX = dict(weight=-0.2, min_height=0.035, scale=0.01)


@configclass
class CheondungRoughStudentS2R11bEnvCfg(CheondungRoughStudentS2R11EnvCfg):
    """S2R11b: S2R11 with a lighter touchdown cost and a swing apex floor."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11B_TOUCHDOWN_WEIGHT
        c = dict(S2R11B_APEX)
        w = c.pop("weight")
        self.rewards.swing_apex_floor = RewTerm(
            func=swing_apex_floor,
            weight=w,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "command_name": "base_velocity",
                **c,
            },
        )


@configclass
class CheondungRoughStudentS2R11cEnvCfg(CheondungRoughStudentS2R11EnvCfg):
    """S2R11c (control): S2R11 actuator ranges without the touchdown term."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity = None


# ---- S2R11d / S2R11e (2026-12-07 22:30) -------------------------------------------------------------------
# Results on the matched env: S2R11b and the control S2R11c both land softly (FR/RL/RR 35-87 deg, overshoot <= 6 mm),
# but both lose speed (1.0 m/s: 0.78 -> 0.63-0.64) and terrain ratio, and c (no landing term at all) already dropped to
# 0.84 / 0.73 at 100 it. So the speed loss comes from the new actuator ranges (low Kd corner + longer delay), not from
# the landing term; the training tracking reward itself stayed at 1.15-1.22.
# S2R11d: widen the ranges so they contain both the old S2R8 ranges and the matched model - Kd only x U(0.2, 1.0),
#         delay 0-6 steps, knee load friction 0.05-0.6 - plus touchdown -0.5 and apex floor 3 cm / -0.1.
# S2R11e: S2R11 ranges, tracking weight 1.5 -> 2.5 (lin) and 1.0 -> 1.5 (yaw), touchdown -0.5, apex floor 3 cm / -0.1.
S2R11D_KD_SCALE = {"hip_knee": (0.2, 1.0), "roll": (1.0, 1.0)}
S2R11D_DELAY = (0, 6)
S2R11D_STICTION_LOAD_KNEE = (0.05, 0.6)
S2R11DE_TOUCHDOWN_WEIGHT = -0.5
S2R11DE_APEX = dict(weight=-0.1, min_height=0.03)
S2R11E_TRACK = dict(lin=2.5, yaw=1.5)


def _s2r11_light_landing(cfg):
    cfg.rewards.touchdown_velocity.weight = S2R11DE_TOUCHDOWN_WEIGHT
    cfg.rewards.swing_apex_floor.weight = S2R11DE_APEX["weight"]
    cfg.rewards.swing_apex_floor.params["min_height"] = S2R11DE_APEX["min_height"]


@configclass
class CheondungRoughStudentS2R11dEnvCfg(CheondungRoughStudentS2R11bEnvCfg):
    """S2R11d: ranges covering the old S2R8 ranges and the matched model, light landing terms."""

    def __post_init__(self):
        super().__post_init__()
        acts = {}
        for name, act in self.scene.robot.actuators.items():
            ch = dict(kd_scale_range=S2R11D_KD_SCALE[name], min_delay=S2R11D_DELAY[0], max_delay=S2R11D_DELAY[1])
            if name == "hip_knee":
                ch["stiction_load_range"] = dict(S2R8_STICTION_LOAD["hip_knee"], **{".*_knee_joint": S2R11D_STICTION_LOAD_KNEE})
            acts[name] = replace(act, **ch)
        self.scene.robot = replace(self.scene.robot, actuators=acts)
        _s2r11_light_landing(self)


@configclass
class CheondungRoughStudentS2R11eEnvCfg(CheondungRoughStudentS2R11bEnvCfg):
    """S2R11e: S2R11 ranges, stronger velocity tracking, light landing terms."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = S2R11E_TRACK["lin"]
        self.rewards.track_ang_vel_z_exp.weight = S2R11E_TRACK["yaw"]
        _s2r11_light_landing(self)


# ---- S2R11f / S2R11g (2026-12-08 00:10) -------------------------------------------------------------------
# S2R11d (wide ranges) still lost speed (matched env 0.83 / 0.70 / 0.89, S2R8 env flat 0.72 vs 0.83).
# S2R11f: ranges kept close to the matched model, without the hardest corner: Kd only x U(0.3, 0.8), Kp/Kd gain
#         0.9-1.2 (was 0.8-1.3), delay 2-5 steps, knee load friction 0.2-0.6; S2R11e tracking (2.5 / 1.5) and light
#         landing terms.
# S2R11g: control on the old S2R9b actuator ranges + light landing terms (touchdown -0.5, apex floor 3 cm / -0.1):
#         does the landing term alone change the matched-env touchdown while keeping speed?
S2R11F_KD_SCALE = {"hip_knee": (0.3, 0.8), "roll": (1.0, 1.0)}
S2R11F_GAIN = {"hip_knee": (0.9, 1.2), "roll": (0.8, 1.25)}
S2R11F_DELAY = (2, 5)
S2R11F_STICTION_LOAD_KNEE = (0.2, 0.6)


@configclass
class CheondungRoughStudentS2R11fEnvCfg(CheondungRoughStudentS2R11eEnvCfg):
    """S2R11f: ranges near the matched model without the hardest corner, stronger tracking, light landing terms."""

    def __post_init__(self):
        super().__post_init__()
        acts = {}
        for name, act in self.scene.robot.actuators.items():
            ch = dict(kd_scale_range=S2R11F_KD_SCALE[name], gain_scale_range=S2R11F_GAIN[name],
                      min_delay=S2R11F_DELAY[0], max_delay=S2R11F_DELAY[1])
            if name == "hip_knee":
                ch["stiction_load_range"] = dict(S2R8_STICTION_LOAD["hip_knee"], **{".*_knee_joint": S2R11F_STICTION_LOAD_KNEE})
            acts[name] = replace(act, **ch)
        self.scene.robot = replace(self.scene.robot, actuators=acts)


@configclass
class CheondungRoughStudentS2R11gEnvCfg(CheondungRoughStudentS2R9bEnvCfg):
    """S2R11g (control): old S2R9b actuator ranges + light landing terms."""

    def __post_init__(self):
        super().__post_init__()
        feet = dict(sensor_cfg=SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    asset_cfg=SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True))
        self.rewards.touchdown_velocity = RewTerm(
            func=touchdown_velocity, weight=S2R11DE_TOUCHDOWN_WEIGHT,
            params=dict(feet, command_name="base_velocity", back_weight=1.0, ramp_steps=S2R11_TOUCHDOWN["ramp_steps"]))
        self.rewards.swing_apex_floor = RewTerm(
            func=swing_apex_floor, weight=S2R11DE_APEX["weight"],
            params=dict(feet, command_name="base_velocity", min_height=S2R11DE_APEX["min_height"], scale=0.01))


# ---- S2R11h (2026-12-08 02:00) --------------------------------------------------------------------------------
# S2R11e (tracking 2.5 / 1.5) reached 0.75 at 1.0 m/s and 0.59 on stairs up, but stayed at 0.80 of the command at
# 0.5 m/s (29600 0.97). The tracking reward exp(-err^2 / 0.25) is almost flat for small errors (a 0.1 m/s shortfall
# at 0.5 m/s still pays 0.96 of the reward), so the fine-tuned policies give up speed for the other terms.
# S2R11h: S2R11 ranges + a sharp second tracking term (same function, std 0.1 -> 0.37 of the reward at 0.1 m/s
# error), weight 1.5, normal tracking weights (1.5 / 1.0), light landing terms (touchdown -0.5, apex floor 3 cm / -0.1).
S2R11H_FINE_TRACK = dict(weight=1.5, std=0.1)


@configclass
class CheondungRoughStudentS2R11hEnvCfg(CheondungRoughStudentS2R11bEnvCfg):
    """S2R11h: S2R11 ranges, sharp velocity tracking term, light landing terms."""

    def __post_init__(self):
        super().__post_init__()
        _s2r11_light_landing(self)
        base = self.rewards.track_lin_vel_xy_exp
        self.rewards.track_lin_vel_xy_fine = RewTerm(
            func=base.func, weight=S2R11H_FINE_TRACK["weight"], params=dict(base.params, std=S2R11H_FINE_TRACK["std"]))


# ---- S2R11i (2026-12-08 05:00) --------------------------------------------------------------------------------
# KJ 2026-12-08: roll sway reduction is no longer a goal, lower the roll cost. The S2R9 speed scaling of
# roll_mode_motion already cost forward speed once (x3 -> x1.5 in S2R9b), and every S2R11 variant inherits it.
# S2R11i: S2R11h with roll_mode_motion at half weight (-0.02 -> -0.01) and without the speed scaling (x1.5 at
# boost -> x1). roll_mode_offset (splay angle under load) is unchanged.
S2R11I_ROLL_MODE_WEIGHT = -0.01
S2R11I_ROLL_VX = dict(vx_gain=0.0, vx0=0.5, vx_scale_max=1.0)


@configclass
class CheondungRoughStudentS2R11iEnvCfg(CheondungRoughStudentS2R11hEnvCfg):
    """S2R11i: S2R11h with a lower roll motion cost (half weight, no speed scaling)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.roll_mode_motion.weight = S2R11I_ROLL_MODE_WEIGHT
        self.rewards.roll_mode_motion.params.update(S2R11I_ROLL_VX)


# ---- S2R11j (2026-12-08 05:30) --------------------------------------------------------------------------------
# S2R11h on the matched env: 0.5 / -0.5 m/s back to 0.97 / 0.99 of the command and every terrain ratio at the 29600
# level, landing softer on all legs, but 1.0 m/s fell to 0.61 (29600 0.78) and the swing apex dropped 9-13 mm on
# FR / RL / RR. At 1.0 m/s the error is 0.2-0.4 m/s, where the std 0.1 term is already ~0 (no slope) - it only
# pulls near the command. S2R11j: S2R11h + a middle tracking term (std 0.25, weight 1.0) to bridge std 0.5 and 0.1,
# and the S2R11b apex floor (3.5 cm, -0.2; h used 3 cm, -0.1). Roll cost as in S2R11h (S2R11i tests that alone).
S2R11J_MID_TRACK = dict(weight=1.0, std=0.25)


@configclass
class CheondungRoughStudentS2R11jEnvCfg(CheondungRoughStudentS2R11hEnvCfg):
    """S2R11j: S2R11h + middle-scale tracking term + higher swing apex floor."""

    def __post_init__(self):
        super().__post_init__()
        base = self.rewards.track_lin_vel_xy_exp
        self.rewards.track_lin_vel_xy_mid = RewTerm(
            func=base.func, weight=S2R11J_MID_TRACK["weight"], params=dict(base.params, std=S2R11J_MID_TRACK["std"]))
        self.rewards.swing_apex_floor.weight = S2R11B_APEX["weight"]
        self.rewards.swing_apex_floor.params["min_height"] = S2R11B_APEX["min_height"]


# ---- S2R11k (2026-12-08 23:30) --------------------------------------------------------------------------------
# i and j each fixed part of h: i (lower roll cost) fixed the FR approach angle and 1.0 m/s tracking but lost 0.5 m/s
# tracking, RL apex and push-back falls; j (middle tracking + apex floor) fixed apex, terrain and 0.5 m/s tracking
# but left 1.0 m/s at 0.73, RL approach at 117 deg and FR touchdown speed at 0.41. S2R11k: S2R11j + the S2R11i roll cost.


@configclass
class CheondungRoughStudentS2R11kEnvCfg(CheondungRoughStudentS2R11jEnvCfg):
    """S2R11k: S2R11j with the S2R11i roll motion cost (half weight, no speed scaling)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.roll_mode_motion.weight = S2R11I_ROLL_MODE_WEIGHT
        self.rewards.roll_mode_motion.params.update(S2R11I_ROLL_VX)


# ---- S2R11l (2026-12-09 01:40) --------------------------------------------------------------------------------
# S2R11k passes everything except 0.5 m/s tracking (0.94, needs 0.95) and FR touchdown speed (0.39 m/s, 29600 0.32).
# With the higher apex floor of j / k the FR foot comes down faster (h 0.28 -> j 0.41 -> k 0.39) while the touchdown
# cost stayed at the light -0.5 (episode sum -0.08 against -0.37 for the apex floor). S2R11l: S2R11k with the
# touchdown velocity cost doubled (-1.0); the apex floor keeps the swing height.
S2R11L_TOUCHDOWN_WEIGHT = -1.0


@configclass
class CheondungRoughStudentS2R11lEnvCfg(CheondungRoughStudentS2R11kEnvCfg):
    """S2R11l: S2R11k with a stronger touchdown velocity cost."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11L_TOUCHDOWN_WEIGHT


# ---- S2R11m (2026-12-09 03:45) --------------------------------------------------------------------------------
# S2R11l passes every criterion except FR touchdown speed (0.42 m/s, 29600 0.32): doubling the touchdown cost did
# not lower the downward speed (k 0.35/0.39/0.34/0.28 -> l 0.38/0.42/0.38/0.34). The cost is down^2 + back_weight *
# back^2 and the backward part is already small (approach 71-102 deg), so S2R11m moves the weight to the downward
# part: weight -2.0 with back_weight 0.25 (down x2 against l, x4 against k; backward part x0.5 against l = k).
S2R11M_TOUCHDOWN = dict(weight=-2.0, back_weight=0.25)


@configclass
class CheondungRoughStudentS2R11mEnvCfg(CheondungRoughStudentS2R11lEnvCfg):
    """S2R11m: S2R11l with the touchdown cost shifted to the downward speed."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11M_TOUCHDOWN["weight"]
        self.rewards.touchdown_velocity.params["back_weight"] = S2R11M_TOUCHDOWN["back_weight"]


# ---- S2R11n (2026-12-09 06:05) --------------------------------------------------------------------------------
# S2R11m (weight -2.0, back_weight 0.25) brought the touchdown speed below 29600 on all legs (0.33/0.26/0.38/0.30)
# but the backward drag came back on FL / RR (approach 126 / 131 deg, overshoot 11.9 / 10.1 mm) and FR apex fell
# to 37 mm. Seed repeats of the l and m evals (seeds 1, 2) agree within +-0.02 m/s, +-10 deg, +-1 mm, so these
# differences are real. S2R11n keeps the downward part of m and restores the backward part of l:
# weight -2.0 with back_weight 0.5 (down 2.0 as m, backward 1.0 as l).
S2R11N_TOUCHDOWN = dict(weight=-2.0, back_weight=0.5)


@configclass
class CheondungRoughStudentS2R11nEnvCfg(CheondungRoughStudentS2R11mEnvCfg):
    """S2R11n: downward touchdown cost of S2R11m with the backward touchdown cost of S2R11l."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11N_TOUCHDOWN["weight"]
        self.rewards.touchdown_velocity.params["back_weight"] = S2R11N_TOUCHDOWN["back_weight"]


# ---- S2R11o (2026-12-09 08:05) --------------------------------------------------------------------------------
# k / l / m / n: raising the weight of the downward speed at first contact (m, n: 2.0) brings the touchdown speed
# under 29600 but loses the landing shape (backward drag back: approach 119-131 deg, FR / RL apex 37-39 mm); the
# shape is good only with weight 1.0 (l), where FR lands at 0.42 m/s. KJ 2026-12-09: change the cost form.
# S2R11o = S2R11l (touchdown cost unchanged: weight -1.0, back_weight 1.0) + swing_descent_near_ground: the downward
# tip speed is charged over the last 30 mm of the swing (dense, weight -1.0; about 1.5 x down^2 per landing at
# 0.4 m/s), so slowing the descent pays and a single-step trick at contact does not.
S2R11O_DESCENT = dict(weight=-1.0, band=0.03)


@configclass
class CheondungRoughStudentS2R11oEnvCfg(CheondungRoughStudentS2R11lEnvCfg):
    """S2R11o: S2R11l plus a cost on the downward foot speed in the last 30 mm of the swing."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_descent = RewTerm(
            func=swing_descent_near_ground,
            weight=S2R11O_DESCENT["weight"],
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "command_name": "base_velocity",
                "band": S2R11O_DESCENT["band"],
                "ramp_steps": S2R11_TOUCHDOWN["ramp_steps"],
            },
        )


# S2R11p (2026-12-09): o result (model_30500): descent speed down on all legs (0.35/0.34/0.34/0.32 m/s) and speed /
# terrain kept, but the backward sweep came back (approach FR/RL 136/137 deg, overshoot 11.6/10.6 mm; l: 102/100,
# 6.8/5.8). The dense term charged only the vertical speed, so the policy paid for it with a backward sweep.
# S2R11p = o + the same band weight on the backward foot speed (against the commanded x direction).
S2R11P_DESCENT = dict(back_weight=1.0)


@configclass
class CheondungRoughStudentS2R11pEnvCfg(CheondungRoughStudentS2R11oEnvCfg):
    """S2R11p: S2R11o plus the backward foot speed in the same near-ground band."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_descent.params["back_weight"] = S2R11P_DESCENT["back_weight"]


# S2R11q (2026-12-09): p result (model_30599): the backward sweep is gone on FL / RL / RR (approach 53 / 97 / 63 deg,
# overshoot 0 / 3.1 / 0 mm) but FR keeps it (125 deg, 10.1 mm) and the descent speed went back up
# (0.31/0.37/0.39/0.39 m/s; o: 0.35/0.34/0.34/0.32), RL apex 38.3 mm. S2R11q = p with the near-ground term doubled
# (weight -2.0; the backward part scales with it, back_weight stays 1.0).
S2R11Q_DESCENT = dict(weight=-2.0)


@configclass
class CheondungRoughStudentS2R11qEnvCfg(CheondungRoughStudentS2R11pEnvCfg):
    """S2R11q: S2R11p with the near-ground descent / backward cost weight -2.0."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_descent.weight = S2R11Q_DESCENT["weight"]


# S2R11r (2026-12-09): q result (model_30599): descent speed down again (0.38/0.33/0.35/0.34 m/s) and RL apex back
# to 41.2 mm, but the sweep returned in part on every leg (approach 119/122/110/112 deg, overshoot 9.8/7.8/5.9/5.7 mm)
# and v/cmd at 0.5 m/s fell to 0.93. The vertical part of the doubled term dominates. S2R11r = q with the backward
# part doubled relative to the vertical part (back_weight 1.0 -> 2.0, weight stays -2.0).
S2R11R_DESCENT = dict(back_weight=2.0)


@configclass
class CheondungRoughStudentS2R11rEnvCfg(CheondungRoughStudentS2R11qEnvCfg):
    """S2R11r: S2R11q with back_weight 2.0 in the near-ground descent / backward cost."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_descent.params["back_weight"] = S2R11R_DESCENT["back_weight"]


# S2R11s (2026-12-09): r result (model_30599): sweep gone (approach 106/97/99/69 deg, overshoot 8.0/6.1/3.9/2.3 mm),
# v/cmd 0.96/0.77/0.95, terrain / push pass. Left: FR descent speed 0.39 m/s (29600: 0.32, reached there with a
# 140 deg sweep) and RL apex 38.7 mm (limit 41). With the sweep closed the foot has only the last 30 mm to slow down.
# S2R11s = r with the band 0.03 -> 0.04 m (the descent has to slow down earlier; weights unchanged).
S2R11S_DESCENT = dict(band=0.04)


@configclass
class CheondungRoughStudentS2R11sEnvCfg(CheondungRoughStudentS2R11rEnvCfg):
    """S2R11s: S2R11r with the near-ground band 0.04 m."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_descent.params["band"] = S2R11S_DESCENT["band"]


# S2R11t (2026-12-09): s result (model_30599, band 0.04 m): worse than r. FR descent speed 0.34 m/s but the sweep is
# back on FL / FR (approach 124/122 deg, overshoot 12.6/9.1 mm) and the apex fell on FR / RL / RR (40.2/37.9/30.8 mm;
# limits 42/41/31). The wider band lowers the whole swing instead of slowing the descent. Band stays 0.03 m.
# S2R11t = r with the swing apex floor 0.035 -> 0.040 m (weight -0.2 unchanged) for the RL apex (r: 38.7 mm).
S2R11T_APEX_MIN_HEIGHT = 0.04


@configclass
class CheondungRoughStudentS2R11tEnvCfg(CheondungRoughStudentS2R11rEnvCfg):
    """S2R11t: S2R11r with the swing apex floor at 0.040 m."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex_floor.params["min_height"] = S2R11T_APEX_MIN_HEIGHT


# S2R11u / v (2026-12-10): review of l..t: no variant beat k / l, and a second seed of r (agent.seed=7) brought the
# sweep back on FR / RL, so the 1000 it single-seed differences between the variants were noise. The failures are per
# leg (FR sweep, RL apex) and 29600 itself is left-right asymmetric (approach FL 83 / FR 140 deg). KJ: apply
# (1) symmetry and (2) a stronger, staged landing cost.
# S2R11u = r env, trained with the left-right mirror loss (runner cfg CheondungStudentS2R11uPPORunnerCfg, symmetry.py).
# S2R11v = u + landing_weight_boost: touchdown_velocity, swing_descent and swing_apex_floor weights x1 .. x3, raised
# only while the fine tracking term holds 97 % of its level after the 300 it landing ramp.
S2R11V_BOOST = dict(max_scale=3.0, calib_start_iter=300.0, calib_iters=150.0, window_iters=10.0, scale_step=0.04,
                    hold_ratio=0.97)


@configclass
class CheondungRoughStudentS2R11uEnvCfg(CheondungRoughStudentS2R11rEnvCfg):
    """S2R11u: S2R11r env (the mirror loss is in the runner cfg) plus landing metrics in the training log."""

    def __post_init__(self):
        super().__post_init__()
        # logging only: a sim log eval cannot run beside the training on the 8 GB GPU
        self.curriculum.gait_metrics = CurrTerm(func=gait_metrics, params=dict(feet=tuple(FEET_ORDERED)))


@configclass
class CheondungRoughStudentS2R11vEnvCfg(CheondungRoughStudentS2R11uEnvCfg):
    """S2R11v: S2R11u with the landing terms boosted while the velocity tracking holds."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.landing_boost = CurrTerm(
            func=landing_weight_boost,
            params=dict(terms=("touchdown_velocity", "swing_descent", "swing_apex_floor"),
                        track_term="track_lin_vel_xy_fine", **S2R11V_BOOST),
        )


# ---- Perceptive round 1 (KJ 2026-12-03): depth-camera walking for stairs, pillars and climbing -----------------
# The actor gets a second, finer height scan ("fine_scanner", 5 cm grid, biased forward) on top of the S2R9b
# proprioceptive history; on the robot the Jetson Nano map (D415 / D405) will provide the same grid. The critic and
# the scan-based rewards keep the 0.1 m "height_scanner", so the S2R9b critic loads unchanged. New tiles:
# * pillars: square tops 32 -> 12 cm, gaps 6 -> 20 cm, height scatter 0 -> +-8 cm, 40 cm pit (PillarsTerrainCfg)
#   (A1 real stepping stones: 30 cm tops, 15 cm apart; Go2 RL could not learn below 12 cm)
# * climb_up: start inside a pit, wall 5 -> 25 cm (base origin stands 24.5 cm high) - climbing over a high step
# * climb_down: start on a box, drop 5 -> 25 cm
# Start: S2R9b 29600 (the robot's walking policy) with zero weights on the new scan inputs
# (scripts/cheondung_make_tilt_init.py --append_inputs), so iteration 0 walks exactly like the robot policy.
PERC_SCAN_RES = 0.05
PERC_SCAN_SIZE = (1.10, 0.70)  # x, y [m] -> 23 x 15 = 345 points
PERC_SCAN_OFFSET_X = 0.15  # grid centre ahead of the base: x from -0.40 to +0.70 m
PERC_SCAN_NOISE = 0.02  # [m] (real map errors from the Nano logs replace this in a later round)
PERC1_NEW_TILES = {
    "pillars": PillarsTerrainCfg(proportion=0.20),
    "climb_up": terrain_gen.MeshPitTerrainCfg(proportion=0.10, pit_depth_range=(0.05, 0.25), platform_width=2.0),
    "climb_down": terrain_gen.MeshBoxTerrainCfg(proportion=0.05, box_height_range=(0.05, 0.25), platform_width=2.0),
}
PERC1_SCALE_OLD = 0.65  # the S2R9b tiles keep their mix, scaled to 65 % of the tiles


@configclass
class PercScanCfg(ObsGroup):
    """Fine height scan for the actor (sensor height - ground height - 0.5 m), no history."""

    fine_scan = ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("fine_scanner")},
        noise=Unoise(n_min=-PERC_SCAN_NOISE, n_max=PERC_SCAN_NOISE),
        clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CheondungRoughStudentPerc1EnvCfg(CheondungRoughStudentS2R9bEnvCfg):
    """Perceptive round 1: S2R9b + fine height scan in the actor + pillars / climb tiles."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.fine_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
            offset=RayCasterCfg.OffsetCfg(pos=(PERC_SCAN_OFFSET_X, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=PERC_SCAN_RES, size=list(PERC_SCAN_SIZE)),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
        )
        self.scene.fine_scanner.update_period = self.decimation * self.sim.dt
        self.observations.scan_actor = PercScanCfg()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for t in gen.sub_terrains.values():
            t.proportion *= PERC1_SCALE_OLD
        for name, t in PERC1_NEW_TILES.items():
            gen.sub_terrains[name] = copy.deepcopy(t)
        self.scene.terrain.terrain_generator = gen


@configclass
class CheondungRoughStudentPerc1bEnvCfg(CheondungRoughStudentPerc1EnvCfg):
    """Perceptive round 1b (2026-12-03): Perc1 sent every pillars robot to level 0 by iteration 1000 and climb_up
    to ~0.4, because the travel-ratio rule demoted episodes with sideways / backward commands (blocked by pit
    walls, impossible on pillars). Now climb_up is judged by the height climbed (>= 0.8 of the wall height up,
    < 0.5 down, forward-commanded episodes only, like stairs_up) and pillars by the travel rule in forward-dominated
    episodes only (>= 70 % of the commanded travel forward). Resume from Perc1 model_2150."""

    def __post_init__(self):
        super().__post_init__()
        p = self.curriculum.terrain_levels.params
        p["height_types"] = tuple(p.get("height_types", ("stairs_up",))) + ("climb_up",)
        p["height_up_steps"] = {"climb_up": 0.8}
        p["height_down_steps"] = {"climb_up": 0.5}
        p["fwd_types"] = ("pillars",)
        p["fwd_share"] = 0.7



PERC1C_PIT_DEPTH = (0.05, 0.40)  # pillars pit depth [m] at difficulty 0 and 1
PERC1C_GAP_WEIGHT = -2.0  # per foot in contact below the pillar tops (x dt)
PERC1C_CLIMB_WEIGHT = 1.0  # 0..1 climb progress on climb_up tiles (x dt)


@configclass
class CheondungRoughStudentPerc1cEnvCfg(CheondungRoughStudentPerc1bEnvCfg):
    """Perceptive round 1c (KJ 2026-12-04): Perc1b kept pillars at level 0 (tops 32 cm, gaps 6 cm) from ~4000 it
    and climb_up flat at level ~3 (11 cm wall). Every missed step dropped the foot 40 cm into the pit and ended the
    episode, so there was almost no signal to learn from. Now: the pillars pit is 5 cm deep at level 0, growing to
    40 cm (PillarsTerrainCfg.pit_depth_range); a penalty per foot in contact below the pillar tops
    (pillar_gap_contact); a 0..1 reward for the ground climbed under the base on climb_up tiles (climb_progress).
    Resume from the end of the Perc1b continuation run."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.sub_terrains["pillars"].pit_depth_range = PERC1C_PIT_DEPTH
        feet_a = SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)
        feet_s = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)
        self.rewards.pillar_gap_contact = RewTerm(
            func=pillar_gap_contact,
            weight=PERC1C_GAP_WEIGHT,
            params={"asset_cfg": feet_a, "sensor_cfg": feet_s},
        )
        self.rewards.climb_progress = RewTerm(
            func=climb_progress,
            weight=PERC1C_CLIMB_WEIGHT,
            params={"scanner_cfg": SceneEntityCfg("height_scanner")},
        )


# ---- Depth cameras at the CAD poses (2026-12-08, preparation for the depth-image student) ---------------------
# Poses from cheondung_depth_cameras_2026-12-01 (KJ confirmed): base frame = hip-plane centre, x forward, y left,
# z up. Offsets use the "ros" optical frame (x image right, y image down, z forward); quaternions are (x, y, z, w).
# D415: left IR imager at (0.2312, 0.0201, 0.0834) m, axis 21.3 deg below horizontal, depth FOV 65 x 40 deg.
# D405: front face centre at (0.2144, 0.0, -0.0074) m, axis 50.0 deg below horizontal, depth FOV 87 x 58 deg.
# Both are ray-cast against the terrain mesh only (no renderer, the robot's own legs are not in the image) at
# 80 x 46 pixels (D415: fx = fy = 62.79 px, D405: 42.15 px), 10 Hz like the planned Nano encoder rate.
DEPTH_CAM_SIZE = (80, 46)  # width, height [px]
DEPTH_CAM_PERIOD = 0.05  # [s] 20 Hz (KJ 2026-12-11; was 0.1)
DEPTH_CAM_MAX = {"d415": 3.0, "d405": 1.0}  # [m] clipped range (D405 is good to ~0.5 m)
DEPTH_CAMS = {
    "d415": dict(pos=(0.2312, 0.0201, 0.0834), rot=(0.58404, -0.58341, 0.39887, -0.39930), fx=62.79),
    # D405 is mounted rolled 90 deg about its optical axis (measured 2026-12-09): image right = robot down / back,
    # image down = robot left; rot = upright rot (0.66444, -0.66444, 0.24191, -0.24191) x Rz(+90 deg). The image is
    # used unrotated, as the Jetson sends it.
    "d405": dict(pos=(0.2144, 0.0, -0.0074), rot=(0.0, -0.93966, 0.0, -0.34211), fx=42.15),
}


def _depth_cam_cfg(name: str) -> RayCasterCameraCfg:
    c = DEPTH_CAMS[name]
    w, h = DEPTH_CAM_SIZE
    return RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCameraCfg.OffsetCfg(pos=c["pos"], rot=c["rot"], convention="ros"),
        update_period=DEPTH_CAM_PERIOD,
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        max_distance=DEPTH_CAM_MAX[name],
        pattern_cfg=patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
            [c["fx"], 0.0, w / 2, 0.0, c["fx"], h / 2, 0.0, 0.0, 1.0], width=w, height=h
        ),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class CheondungRoughStudentPerc1cDepthEnvCfg(CheondungRoughStudentPerc1cEnvCfg):
    """Perc1c + the two depth cameras as scene sensors (not in the observations yet): sensor check and the base
    for the depth-image student (teacher = this env's fine-scan policy)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.depth_d415 = _depth_cam_cfg("d415")
        self.scene.depth_d405 = _depth_cam_cfg("d405")


# ---- Camera stage, round Holes1 (KJ 2026-12-09 / 12-10): foot placement on ground with holes ------------------
# Teacher of the camera stage. Pillars are off the plan (KJ): the terrain is flat ground with round and square
# holes that are deeper than the cameras can measure, small and sparse at level 0 (6 cm, 6 % of the 30 cm cells),
# up to 20 cm and 35 % of the cells at the top level. Actor = Perc1 layout (S2R9b proprioceptive history + the 5 cm
# fine height scan), so it starts from the robot's walking policy with zero weights on the scan inputs
# (logs/rsl_rl/cheondung_inits/perc1_from_29600.pt): iteration 0 walks exactly like the robot. The old tiles keep
# 65 % so that the walking on stairs / slopes is not forgotten.
HOLES1_TILE = HolesTerrainCfg(proportion=0.35)
HOLES1_CONTACT_WEIGHT = -2.0  # per foot in contact inside a hole (x dt), same size as PERC1C_GAP_WEIGHT


@configclass
class CheondungRoughStudentHoles1EnvCfg(CheondungRoughStudentPerc1EnvCfg):
    """Camera stage teacher, round 1: Perc1 actor (fine height scan) on the walking tiles + hole tiles."""

    def __post_init__(self):
        super().__post_init__()
        gen = self.scene.terrain.terrain_generator
        for name in PERC1_NEW_TILES:
            gen.sub_terrains.pop(name)
        gen.sub_terrains["holes"] = copy.deepcopy(HOLES1_TILE)
        # level rule for hole tiles: travel ratio, judged in forward-dominated episodes only (as Perc1b pillars)
        p = self.curriculum.terrain_levels.params
        p["fwd_types"] = ("holes",)
        p["fwd_share"] = 0.7
        self.rewards.hole_foot_contact = RewTerm(
            func=hole_foot_contact,
            weight=HOLES1_CONTACT_WEIGHT,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
            },
        )


# ---- Camera stage, round Cam1 (KJ 2026-12-10 14:20) ------------------------------------------------------------
# KJ: build on S2R11r model_31600 (soft touchdown accepted), keep that walking as it is and grow only (1) hole
# avoidance, (2) stairs / ledges up and down (height, speed). Watch the drift seen in the r long run (softer
# landing paid with the 1.0 m/s tracking after 32100).
# Env = S2R11r (every walking reward and actuator range of 31600 unchanged) + the Perc1 fine height scan in the
# actor + new tiles: holes, climb_up (ledge up 5 -> 25 cm), climb_down (ledge down 5 -> 25 cm). The old tiles keep
# their mix on 55 % of the tiles. Start = 31600 with zero weights on the 345 scan inputs
# (logs/rsl_rl/cheondung_inits/cam1_from_31600.pt), so iteration 0 walks exactly like 31600.
# Against the drift: the landing costs act from step 0 (no 300 it ramp from zero as in the S2R11 runs), the runner
# takes smaller policy steps (desired_kl 0.005), and the landing metrics are in the training log (gait_metrics).
CAM1_TILES = {
    "holes": HolesTerrainCfg(proportion=0.20),
    "climb_up": terrain_gen.MeshPitTerrainCfg(proportion=0.15, pit_depth_range=(0.05, 0.25), platform_width=2.0),
    "climb_down": terrain_gen.MeshBoxTerrainCfg(proportion=0.10, box_height_range=(0.05, 0.25), platform_width=2.0),
}
CAM1_SCALE_OLD = 0.55
CAM1_HOLE_WEIGHT = -2.0  # per foot in contact inside a hole (x dt)
CAM1_CLIMB_WEIGHT = 1.0  # 0..1 climb progress on climb_up tiles (x dt)


@configclass
class CheondungRoughStudentCam1EnvCfg(CheondungRoughStudentS2R11rEnvCfg):
    """Camera stage teacher, round Cam1: S2R11r walking + fine height scan + holes / ledge up / ledge down tiles."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.fine_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
            offset=RayCasterCfg.OffsetCfg(pos=(PERC_SCAN_OFFSET_X, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=PERC_SCAN_RES, size=list(PERC_SCAN_SIZE)),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
        )
        self.scene.fine_scanner.update_period = self.decimation * self.sim.dt
        self.observations.scan_actor = PercScanCfg()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for t in gen.sub_terrains.values():
            t.proportion *= CAM1_SCALE_OLD
        for name, t in CAM1_TILES.items():
            gen.sub_terrains[name] = copy.deepcopy(t)
        self.scene.terrain.terrain_generator = gen
        # levels: climb_up by the height climbed (as Perc1b), holes by forward-episode travel
        p = self.curriculum.terrain_levels.params
        p["height_types"] = tuple(p.get("height_types", ("stairs_up",))) + ("climb_up",)
        p["height_up_steps"] = {"climb_up": 0.8}
        p["height_down_steps"] = {"climb_up": 0.5}
        p["fwd_types"] = ("holes",)
        p["fwd_share"] = 0.7
        feet_a = SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)
        feet_s = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)
        self.rewards.hole_foot_contact = RewTerm(
            func=hole_foot_contact, weight=CAM1_HOLE_WEIGHT, params={"asset_cfg": feet_a, "sensor_cfg": feet_s}
        )
        self.rewards.climb_progress = RewTerm(
            func=climb_progress, weight=CAM1_CLIMB_WEIGHT, params={"scanner_cfg": SceneEntityCfg("height_scanner")}
        )
        # the walking is already trained with the landing costs: full cost from the first step
        for name in ("touchdown_velocity", "swing_descent"):
            getattr(self.rewards, name).params["ramp_steps"] = 0
        self.curriculum.gait_metrics = CurrTerm(func=gait_metrics, params=dict(feet=tuple(FEET_ORDERED)))


def _add_fine_scan(cfg) -> None:
    """Fine height scan sensor + actor observation group of the camera stage (same as in Cam1)."""
    cfg.scene.fine_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(PERC_SCAN_OFFSET_X, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=PERC_SCAN_RES, size=list(PERC_SCAN_SIZE)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    cfg.scene.fine_scanner.update_period = cfg.decimation * cfg.sim.dt
    cfg.observations.scan_actor = PercScanCfg()


@configclass
class CheondungCam1EvalMEnvCfg(CheondungS2R8Id3K45Kd025D5OL1EnvCfg):
    """Matched env M with the fine scan in the actor: sim log / terrain evals of camera-stage policies."""

    def __post_init__(self):
        super().__post_init__()
        _add_fine_scan(self)


# Cam1b (2026-12-10 17:30): Cam1 1499 kept the walking (v/cmd 0.98/0.79/1.00, landing FR/RL/RR as 31600, stairs up
# 0.65 -> 0.69, slope 0.79 -> 0.84) and the holes / climb_down / stairs levels rose, but climb_up fell from 4.7 to
# 3.7 (about a 13 cm ledge) and stayed there, as in Perc1b. The ledge tiles had none of the allowances the stairs
# have (high-step clearance reward, no power / tilt / roll-motion cost, fewer sideways commands). Cam1b gives
# climb_up what stairs_up has and climb_down what stairs_down has, in every tile-type list of the rewards.
CAM1B_LIKE = {"stairs_up": "climb_up", "stairs_down": "climb_down"}


@configclass
class CheondungRoughStudentCam1bEnvCfg(CheondungRoughStudentCam1EnvCfg):
    """Cam1b: Cam1 with the ledge tiles treated like the stairs in the tile-specific reward terms."""

    def __post_init__(self):
        super().__post_init__()
        for name in dir(self.rewards):
            term = getattr(self.rewards, name)
            params = getattr(term, "params", None)
            if not isinstance(params, dict):
                continue
            for key in ("exclude_types", "include_types"):
                types = params.get(key)
                if types:
                    extra = tuple(v for k, v in CAM1B_LIKE.items() if k in types and v not in types)
                    params[key] = tuple(types) + extra
        scale = dict(self.commands.base_velocity.special_terrain_scale)
        scale["climb_up"] = scale.get("stairs_up", 1.0)
        self.commands.base_velocity.special_terrain_scale = scale


# ---- Fix1 (2026-12-10 21:00): the two defects of 31600 seen on the robot ----------------------------------------
# Robot run of 31600 (RL35, rl_log_20261210_104817): (1) cannot stand still - steps in place at 2.2 Hz with a zero
# command (joint speed rms 1.20 rad/s, 29600 0.13-0.28); (2) at boost the rolls are held ~10 deg outward (front
# track width 34 cm, 29600 28-29 cm) and the robot nearly falls forward. Both are in the M sim logs as well
# (scripts/logan/stand_roll_sim.py): foot in the air at zero command after walking 29600 19 % / h 24 % / j 70 % /
# 31600 89 %; |roll| p99 at 1.0 m/s 29600 ~10 deg, 31600 ~19 deg. No reward term charged either: stand_still_calm
# costs only the pose, roll_mode_offset saturates at 15 deg, roll_mode_motion was halved in S2R11k.
# Fix1 = S2R11r from 31600 with
# * stand_quiet (feet off the ground + 0.2 x sum qd^2 at a zero command and a calm body), weight -0.3 (S2R6 used
#   -0.5 and the policy std blew up - watch the std), standing commands 0.1 -> 0.2 of the envs
# * roll_splay_fast: second roll_mode_offset on the splay mode only, saturation 30 deg, ramped in with the forward
#   command 0.3 -> 0.8 m/s (slow walking and standing unchanged), stairs / slope_up tiles excluded
# * roll_mode_motion back to the S2R9b values (-0.02, x1.5 at boost) that S2R11k halved
FIX1_QUIET_WEIGHT = -0.3
FIX1_STANDING_ENVS = 0.2
FIX1_SPLAY = dict(weight=-20.0, sat=math.radians(30.0), vx_ramp=(0.3, 0.8))


@configclass
class CheondungRoughStudentFix1EnvCfg(CheondungRoughStudentS2R11rEnvCfg):
    """Fix1: S2R11r + quiet standing cost + splay cost at speed; resume from S2R11r 31600."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = FIX1_STANDING_ENVS
        self.rewards.stand_quiet = RewTerm(
            func=stand_quiet,
            weight=FIX1_QUIET_WEIGHT,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            },
        )
        base = self.rewards.roll_mode_offset
        self.rewards.roll_splay_fast = RewTerm(
            func=roll_mode_offset,
            weight=FIX1_SPLAY["weight"],
            params=dict(base.params, mode_weights=(0.0, 0.0, 1.0, 0.0), sat=FIX1_SPLAY["sat"],
                        vx_ramp=FIX1_SPLAY["vx_ramp"]),
        )
        self.rewards.roll_mode_motion.weight = S2R4_ROLL_MODE_WEIGHT
        self.rewards.roll_mode_motion.params.update(S2R9B_ROLL_VX)
        self.curriculum.gait_metrics = CurrTerm(func=gait_metrics, params=dict(feet=tuple(FEET_ORDERED)))


# ---- Fix1b (2026-12-10 22:20) --------------------------------------------------------------------------------
# Fix1 32099 (500 it): the policy escaped stand_quiet through its calm gate. At a zero command it turned in place
# (|wz| mean 0.74 rad/s, base speed 0.13 m/s; calm only 4 % of the standing time), so the cost fell in training
# (-0.97 -> -0.22) while the sim log got worse: foot in the air 96 % (31600: 21 %, 29600: 1 %, >= 3 s into the
# stop), joint speed 1.07. Forward tracking 0.45-0.70 fell 0.97 -> 0.88, |roll| p99 at 1.0 m/s 19 -> 25 deg.
# roll_splay_fast was almost off (-0.005 per s): the command gate (vy, wz) leaves few pure forward commands.
# Fix1b = Fix1 restarted from 31600 with
# * stand_quiet without the calm gate (depends only on the command, cannot be escaped by moving); the joint
#   speed part capped at 2.0 so that stopping from a run or a push recovery cost at most 6 per step x weight
# * roll_splay_fast weight x3
FIX1B_CALM = dict(calm_lin=1.0e6, calm_yaw=1.0e6, joint_cap=2.0)
FIX1B_SPLAY_WEIGHT = -60.0


@configclass
class CheondungRoughStudentFix1bEnvCfg(CheondungRoughStudentFix1EnvCfg):
    """Fix1b: Fix1 with an ungated stand_quiet and a stronger splay cost; resume from S2R11r 31600."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_quiet.params.update(FIX1B_CALM)
        self.rewards.roll_splay_fast.weight = FIX1B_SPLAY_WEIGHT


# ---- Fix1c (2026-12-10 23:40) --------------------------------------------------------------------------------
# Fix1b 32099 (500 it from 31600): standing fixed (foot in the air >= 3 s into the stop 2 %, joint speed 0.16;
# 29600: 1 % / 0.15, 31600: 21 % / 0.24), action std 0.41 -> 0.39. Roll (scripts/logan/roll_modes_sim.py): the
# splay mode mean fell (0.45-0.70: 5.7 -> 1.8 deg, 1.0: 12.0 -> 6.8 deg; |roll| p99 at 0.45-0.70 11.1 -> 8.9), but
# at 1.0 m/s the lateral / diagonal modes swing more (std 4.6 / 4.7 -> 6.2 / 6.9 deg, diagonal |p99| 32 deg), so
# |roll| p99 at 1.0 went 19.4 -> 26.9 deg (29600: 10.5); v/cmd at 1.0 0.78 -> 0.69.
# Fix1c = Fix1b continued from its 32099 with the fast-walking roll cost on all four modes (lateral included:
# it is free in roll_mode_offset as a balance tool, here it is charged only for fast straight commands).
FIX1C_MODES = (1.0, 1.0, 1.0, 1.0)


@configclass
class CheondungRoughStudentFix1cEnvCfg(CheondungRoughStudentFix1bEnvCfg):
    """Fix1c: Fix1b with the fast-walking roll cost on all roll modes; resume from Fix1b 32099."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.roll_splay_fast.params["mode_weights"] = FIX1C_MODES


# ---- Camera stage, round Cam2 (2026-12-11) ---------------------------------------------------------------------
# Cam1 / Cam1b were built on 31600 and inherited its two defects (stepping in place at a zero command, rolls held
# outward at speed). Fix1c repaired both in the walking policy. Cam2 = the Cam1b camera-stage setup (fine height
# scan in the actor, holes / climb_up / climb_down tiles, ledges treated like stairs in the tile lists) on top of
# the Fix1c rewards (ungated stand_quiet, fast-walking roll cost on all modes), started from the chosen Fix1c
# checkpoint with zero weights on the 345 scan inputs, so iteration 0 walks exactly like that checkpoint.


def _cam_stage(cfg) -> None:
    """Camera-stage additions of Cam1 + Cam1b applied to a walking env cfg (after its own __post_init__)."""
    _add_fine_scan(cfg)
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    for t in gen.sub_terrains.values():
        t.proportion *= CAM1_SCALE_OLD
    for name, t in CAM1_TILES.items():
        gen.sub_terrains[name] = copy.deepcopy(t)
    cfg.scene.terrain.terrain_generator = gen
    p = cfg.curriculum.terrain_levels.params
    p["height_types"] = tuple(p.get("height_types", ("stairs_up",))) + ("climb_up",)
    p["height_up_steps"] = {"climb_up": 0.8}
    p["height_down_steps"] = {"climb_up": 0.5}
    p["fwd_types"] = ("holes",)
    p["fwd_share"] = 0.7
    feet_a = SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)
    feet_s = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)
    cfg.rewards.hole_foot_contact = RewTerm(
        func=hole_foot_contact, weight=CAM1_HOLE_WEIGHT, params={"asset_cfg": feet_a, "sensor_cfg": feet_s}
    )
    cfg.rewards.climb_progress = RewTerm(
        func=climb_progress, weight=CAM1_CLIMB_WEIGHT, params={"scanner_cfg": SceneEntityCfg("height_scanner")}
    )
    for name in ("touchdown_velocity", "swing_descent"):
        getattr(cfg.rewards, name).params["ramp_steps"] = 0
    cfg.curriculum.gait_metrics = CurrTerm(func=gait_metrics, params=dict(feet=tuple(FEET_ORDERED)))
    # Cam1b: ledge tiles get what the stairs have in every tile-type list
    for name in dir(cfg.rewards):
        term = getattr(cfg.rewards, name)
        params = getattr(term, "params", None)
        if not isinstance(params, dict):
            continue
        for key in ("exclude_types", "include_types"):
            types = params.get(key)
            if types:
                extra = tuple(v for k, v in CAM1B_LIKE.items() if k in types and v not in types)
                params[key] = tuple(types) + extra
    scale = dict(cfg.commands.base_velocity.special_terrain_scale)
    scale["climb_up"] = scale.get("stairs_up", 1.0)
    cfg.commands.base_velocity.special_terrain_scale = scale


@configclass
class CheondungRoughStudentCam2EnvCfg(CheondungRoughStudentFix1cEnvCfg):
    """Camera stage teacher, round Cam2: Fix1c walking + fine height scan + holes / ledge tiles (Cam1b setup)."""

    def __post_init__(self):
        super().__post_init__()
        _cam_stage(self)


@configclass
class CheondungCamEvalTEnvCfg(CheondungCam1EvalMEnvCfg):
    """Matched env M with the fine scan and the camera-stage tiles: cheondung_stairs_check.py --terrain
    holes,climb_up,climb_down (success by level on the tiles themselves)."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for t in gen.sub_terrains.values():
            t.proportion *= CAM1_SCALE_OLD
        for name, t in CAM1_TILES.items():
            gen.sub_terrains[name] = copy.deepcopy(t)
        self.scene.terrain.terrain_generator = gen


# ---- Cam2b (2026-12-11 08:50) ----------------------------------------------------------------------------------
# Cam2 1499 (from Fix1c 34100): walking kept and calmer (standing 0 %, |roll| p99 at 1.0 m/s 9.9 deg, v/cmd
# 0.95/0.87/0.98), holes walked up to 18.6 cm (fell 0 %), ledge down fine to 17 cm. Ledge up is stuck as in Cam1 /
# Cam1b: training level 3.2, tile eval climbs fully only to ~11 cm, nothing from 15 cm. climb_progress paid only
# 0.02 per s averaged over all envs. Cam2b = Cam2 continued with climb_progress x4.
CAM2B_CLIMB_WEIGHT = 4.0


@configclass
class CheondungRoughStudentCam2bEnvCfg(CheondungRoughStudentCam2EnvCfg):
    """Cam2b: Cam2 with climb_progress x4; resume from Cam2 1499."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.climb_progress.weight = CAM2B_CLIMB_WEIGHT


# ---- Depth1 (2026-12-11 15:30): depth-camera student, round 1 --------------------------------------------------
# KJ 12-11 15:15: ledge-up target ~13 cm (kinematic limit of the normal gait), camera teacher = Cam2b 2499, go on
# to the depth student. Depth1 = "scan from depth": a CNN + GRU encoder (runs on the Jetson) turns the two depth
# images into the 345-point fine height scan that the teacher's actor reads; the actor itself (proprioceptive
# history + scan) stays the teacher and runs on the Pi. The encoder is trained by supervised regression on the true
# scan while the teacher walks on its own prediction (DAgger): scripts/cheondung_depth_distill.py.
# This env = the Cam2b training env + both cameras as scene sensors. update_period 0: the script reads the cameras
# on its own 20 Hz schedule (ray casting only happens when the data is read).
@configclass
class CheondungRoughDepth1EnvCfg(CheondungRoughStudentCam2bEnvCfg):
    """Depth1: Cam2b env + D415 / D405 ray-cast depth cameras (read by scripts/cheondung_depth_distill.py)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.depth_d415 = _depth_cam_cfg("d415")
        self.scene.depth_d405 = _depth_cam_cfg("d405")
        self.scene.depth_d415.update_period = 0.0
        self.scene.depth_d405.update_period = 0.0


# ---- Cam3 (2026-12-11 18:40): a teacher that needs the scan ------------------------------------------------------
# Blind test of Cam2b 2499 (scripts/cheondung_stairs_check.py --encoder flat: the actor's scan replaced by its
# median): falls, travel ratio and feet in holes on the holes / climb_up / climb_down tiles are the same with and
# without the scan. The camera stage so far trained robustness, not perception: holes were sparse (top level 35 %
# of the 30 cm cells, 0.19 steps into a hole per metre) and a foot in a hole cost only 2 x dt.
# Cam3 = Cam2b continued from its 2499 with hole tiles a blind robot cannot walk:
# * holes 8 -> 22 cm on 15 -> 60 % of the cells (top level: about a quarter of the ground is hole)
# * holes on 30 % of the tiles (was 20 %; the other tiles scaled down together)
# * hole_foot_contact x5
# KJ 12-11 18:35: go. Pass rule of every round: tile eval with the true scan clearly better than with the blind
# scan (feet in holes per metre, falls) - tags T3_<name> / T3_<name>_blind.
CAM3_HOLES = HolesTerrainCfg(proportion=0.20, hole_size_range=(0.08, 0.22), hole_prob_range=(0.15, 0.60))
CAM3_HOLE_SHARE = 0.30
CAM3_HOLE_WEIGHT = -10.0


def _cam3_tiles(gen):
    """Replace the hole tile by the dense one and give it CAM3_HOLE_SHARE of all tiles."""
    total = sum(t.proportion for t in gen.sub_terrains.values())
    old = gen.sub_terrains["holes"].proportion
    k = (1.0 - CAM3_HOLE_SHARE) * total / (total - old)
    for t in gen.sub_terrains.values():
        t.proportion *= k
    gen.sub_terrains["holes"] = copy.deepcopy(CAM3_HOLES)
    gen.sub_terrains["holes"].proportion = CAM3_HOLE_SHARE * total


@configclass
class CheondungRoughStudentCam3EnvCfg(CheondungRoughStudentCam2bEnvCfg):
    """Cam3: Cam2b with dense hole tiles and a stronger hole cost; resume from Cam2b 2499."""

    def __post_init__(self):
        super().__post_init__()
        _cam3_tiles(self.scene.terrain.terrain_generator)
        self.rewards.hole_foot_contact.weight = CAM3_HOLE_WEIGHT


@configclass
class CheondungCamEvalT3EnvCfg(CheondungCamEvalTEnvCfg):
    """Tile eval env of Cam3: CamEvalT with the dense hole tile."""

    def __post_init__(self):
        super().__post_init__()
        _cam3_tiles(self.scene.terrain.terrain_generator)


# ---- Fix2 (2026-12-11 22:40): softer touchdown on the robot + standing pose like the tilt mode ------------------
# First robot run of Fix1c 34100 (RL38, rl_log_20261211_131001): stepping in place is gone and the overshoot is
# less than half of 29600 (0.45-0.70 m/s: 9 / 0 / 12 / 18 vs 22 / 26 / 35 / 27), but the touchdown speed is not lower
# (0.67 / 0.60 / 0.80 / 0.74 m/s; sim M log 0.42 / 0.31 / 0.37 / 0.28). Standing in the walking mode keeps the pose
# of the last step (FL knee 12 deg, FR hip 8 deg off the default pose, body 5-7 deg tilted); the tilt mode stands
# in the default pose (joints within 5 deg, body 2 deg).
# KJ 12-11 22:35: more training on 34100 - keep the overshoot reduction, concentrate on the descent speed, and
# make the standing pose like the tilt mode.
# Fix2 = Fix1c continued from 34100 with
# * landing_weight_boost on touchdown_velocity / swing_descent / swing_apex_floor: weights x1 -> x2.5 in steps of
#   0.04 per 10 it, only while track_lin_vel_xy_fine holds 97 % of its first-100-it level. The vertical and the
#   backward parts of both terms grow together (their ratio is what closed the sweep in S2R11r), the apex floor
#   grows with them so the swing is not lowered instead; landing costs act from step 0 (no ramp).
# * stand_still (sum |q - default| at a zero command, calm body) -0.5 -> -2.0
FIX2_BOOST = dict(max_scale=2.5, calib_start_iter=0.0, calib_iters=100.0, window_iters=10.0, scale_step=0.04,
                  hold_ratio=0.97)
FIX2_STAND_POSE_WEIGHT = -2.0


@configclass
class CheondungRoughStudentFix2EnvCfg(CheondungRoughStudentFix1cEnvCfg):
    """Fix2: Fix1c with a staged landing cost boost and a stronger standing pose cost; resume from Fix1c 34100."""

    def __post_init__(self):
        super().__post_init__()
        for name in ("touchdown_velocity", "swing_descent"):
            getattr(self.rewards, name).params["ramp_steps"] = 0
        self.curriculum.landing_boost = CurrTerm(
            func=landing_weight_boost,
            params=dict(terms=("touchdown_velocity", "swing_descent", "swing_apex_floor"),
                        track_term="track_lin_vel_xy_fine", **FIX2_BOOST),
        )
        self.rewards.stand_still.weight = FIX2_STAND_POSE_WEIGHT


# ---- Fix2b (2026-12-12 00:30): landing costs on what the robot log measures ---------------------------------
# Touchdown gap diagnosis (HANDOFF 12-11 23:05 and 12-12 00:30): the sampled foot velocity one policy step before
# contact (touchdown_velocity, the number of the reports so far) is not the speed the foot hits the ground with.
# By position differences Fix1c 34100 lands at 0.59 / 0.65 / 0.81 / 0.75 m/s in the sim (29600: 0.61 / 0.73 / 0.75 /
# 0.90), and on the robot at 0.84 / 0.69 / 1.07 / 1.00 (29600: 0.54 / 0.63 / 0.66 / 0.64). The swing-leg actuator
# model is not the cause (robot targets replayed on a fixed base: swing rise 1.09-1.12 x, descent 0.98-1.07 x the
# robot's). The landing is steered by a target path that dives below the ground, so the hit depends on the lag.
# Fix2b = Fix2 (staged boost of the landing terms, now with touchdown_impact in it; stand_still -2.0), continued from Fix1c 34100, plus
# * touchdown_impact: v^2 at touchdown, v = fastest foot-tip drop between policy steps over the last 3 steps
# * swing_target_rate: hip / knee target speed^2 of a swing leg in the last 3 cm of the descent
FIX2B_IMPACT_WEIGHT = -2.0  # smoke: -1.0 gave the size of touchdown_velocity, 1/5 of swing_descent
FIX2B_TARGET_RATE_WEIGHT = -0.002


@configclass
class CheondungRoughStudentFix2bEnvCfg(CheondungRoughStudentFix2EnvCfg):
    """Fix2b: Fix2 plus impact-based landing costs; resume from Fix1c 34100."""

    def __post_init__(self):
        super().__post_init__()
        feet = dict(asset_cfg=SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                    sensor_cfg=SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    command_name="base_velocity")
        self.rewards.touchdown_impact = RewTerm(func=touchdown_impact, weight=FIX2B_IMPACT_WEIGHT, params=dict(feet))
        self.rewards.swing_target_rate = RewTerm(func=swing_target_rate_near_ground,
                                                 weight=FIX2B_TARGET_RATE_WEIGHT, params=dict(feet))
        self.curriculum.landing_boost.params["terms"] = ("touchdown_velocity", "swing_descent", "swing_apex_floor",
                                                         "touchdown_impact")


# ---- Fix3 (2026-12-12 10:00): Fix1c rewards on the corrected actuator / encoder model --------------------------
# Single-joint chirp + roll refit of 2026-12-12 (HANDOFF "rotor coupling", "roll refit"): the training model missed
# (1) the knee-rotor cross inertia between hip and knee, (2) the servo lag of the motor inside the backlash gap in
# the encoder reading, (3) the motor-side joint velocity (the sim gave the link's: roll speed 2-3 x too small),
# and (4) had the roll friction too high (loaded roll links stuck). With all four the closed-loop sim of 29600 /
# 34100 moves to the robot's values (speed 0.45 -> 0.36 | robot 0.30, knee swing, apex, roll speed seen, body rates).
# Fix3 = Fix1c (rewards, terrain, commands unchanged) with these corrections in the training ranges, resumed
# from Fix1c 34100. One change only (the model), so its effect can be read alone. KJ 2026-12-12: "yes" (2000 it).
FIX3_ROTOR_SCALE = (0.6, 1.0)        # hip / knee rotor inertia x nominal (refit centre 0.75; was 0.3-0.75 diagonal)
FIX3_ROLL_ROTOR_SCALE = (0.35, 0.75)  # roll (centre 0.5 as before)
FIX3_KNEE_VISCOUS = (0.15, 0.45)     # N*m*s/rad: chirp wants 0.18, walking replay 0.45 (was 0.1-0.28)
FIX3_ROLL_STICTION = (0.05, 0.25)    # N*m (was 0.15-0.5)
FIX3_ROLL_STICTION_LOAD = (0.30, 0.65)  # (was 0.45-0.75)
FIX3_ENC_LAG = (2, 6)                # physics steps after the command delay (fit 4)
FIX3_ENC_TAU = (0.01, 0.03)          # s (fit 0.02)


def _fix3_model(cfg):
    acts = dict(cfg.scene.robot.actuators)
    hk = acts["hip_knee"]
    acts["hip_knee"] = replace(
        hk, rotor_coupling=1.0, viscous_range=dict(hk.viscous_range, **{".*_knee_joint": FIX3_KNEE_VISCOUS}),
        encoder_lag_range=FIX3_ENC_LAG, encoder_tau_range=FIX3_ENC_TAU, encoder_vel=True)
    acts["roll"] = replace(
        acts["roll"], stiction_range=FIX3_ROLL_STICTION, stiction_load_range=FIX3_ROLL_STICTION_LOAD,
        encoder_lag_range=FIX3_ENC_LAG, encoder_tau_range=FIX3_ENC_TAU, encoder_vel=True)
    cfg.scene.robot = replace(cfg.scene.robot, actuators=acts)
    for group in (cfg.observations.policy, cfg.observations.student):
        group.joint_vel.func = joint_vel_rel_motor_side
    cfg.events.randomize_armature = EventTerm(
        func=randomize_rotor_inertia, mode="startup",
        params={"asset_cfg": ACT, "scale_range": FIX3_ROTOR_SCALE, "other_scale_range": FIX3_ROLL_ROTOR_SCALE})


@configclass
class CheondungRoughStudentFix3EnvCfg(CheondungRoughStudentFix1cEnvCfg):
    """Fix3: Fix1c on the corrected actuator / encoder model (rotor cross inertia, encoder servo lag, motor-side
    joint velocity, lower roll friction); resume from Fix1c 34100."""

    def __post_init__(self):
        super().__post_init__()
        _fix3_model(self)


# ---- Fix4 (2026-12-14) ---------------------------------------------------------------------------------------
# Fix3 36099 before its first robot test: sim stress evaluation (model M5 with one condition at / beyond the edge
# of the training ranges, tags S<key>_fix3_36099[_p]) and the roll motor failure on the robot.
# * Roll motors: FR roll burnt and FL roll drive dead after 2-3 min sits (sit emote policy, 29600 for walking).
#   The drives turn target - measured into current at standstill (roll 0.42 A/deg). In the matched sim both walking
#   policies stand with the rolls pressed against each other through the floor: 36099 holds -5.7 / 7.0 / -3.2 /
#   2.7 deg (2.5 / 3.2 / 1.5 / 1.5 A, sum I^2 about 21 A^2) for the whole minute, 29600 -1.5 / 7.6 / -6.0 / 1.3.
#   No reward term charged a held torque at a zero command -> stand_roll_hold [A^2], capped (push recovery).
# * Stress: flat walking survives every condition (no falls without pushes; slippery floor and 18.9 V change
#   nothing). Weak spots: stairs down with the centre of mass 8 cm forward (36 % fell; matched model 2 %; the
#   cameras and the Jetson sit at the front and the real CoM is not measured), with 40 ms delay (16 %) and with
#   base mass x1.4 (8 %). -> CoM x range +-0.05 -> +-0.08, command delay 3-6 -> 3-8 steps (the robot's hip / knee
#   lag while walking is also about 25 ms longer than the model's).
FIX4_ROLL_HOLD = dict(weight=-0.02, cap=60.0)   # 21 A^2 standing -> -0.42 per s; one foot in the air costs -0.3
FIX4_COM_X = (-0.08, 0.08)
FIX4_DELAY = (3, 8)


@configclass
class CheondungRoughStudentFix4EnvCfg(CheondungRoughStudentFix3EnvCfg):
    """Fix4: Fix3 + roll drive current cost while standing, wider CoM x and command delay ranges; resume from
    Fix3 36099."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_roll_hold = RewTerm(
            func=stand_roll_hold,
            weight=FIX4_ROLL_HOLD["weight"],
            params={"command_name": "base_velocity", "cap": FIX4_ROLL_HOLD["cap"]},
        )
        self.events.base_com.params["com_range"] = dict(self.events.base_com.params["com_range"], x=FIX4_COM_X)
        self.scene.robot = replace(
            self.scene.robot,
            actuators={k: replace(a, min_delay=FIX4_DELAY[0], max_delay=FIX4_DELAY[1])
                       for k, a in self.scene.robot.actuators.items()})


# ---- Fix4b (2026-12-14 05:00) --------------------------------------------------------------------------------
# Fix4 stopped at 37293 (1194 of 2000 it, run cheondung_fix4/2026-12-14_02-35-19_stopped37275, KJ: start anew):
# * Episode_Reward/stand_roll_hold stayed at -0.10 for 1100 it (0.3 % of the total reward): the standing roll
#   current was not coming down -> weight x5; cap 60 -> 40 A^2 (at most -4 per s during a push recovery).
# * terrain level mean 4.43 -> 3.78, stairs_down 4.37 -> 2.98, still falling (Fix3: 4.5-4.8 steady): the delay
#   range up to 40 ms -> 3-7 steps (35 ms). CoM x +-0.08 kept.
FIX4B_ROLL_HOLD = dict(weight=-0.1, cap=40.0)
FIX4B_DELAY = (3, 7)


@configclass
class CheondungRoughStudentFix4bEnvCfg(CheondungRoughStudentFix4EnvCfg):
    """Fix4b: Fix4 with the standing roll current cost x5 and command delay 3-7 steps; resume from Fix3 36099."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_roll_hold.weight = FIX4B_ROLL_HOLD["weight"]
        self.rewards.stand_roll_hold.params["cap"] = FIX4B_ROLL_HOLD["cap"]
        self.scene.robot = replace(
            self.scene.robot,
            actuators={k: replace(a, min_delay=FIX4B_DELAY[0], max_delay=FIX4B_DELAY[1])
                       for k, a in self.scene.robot.actuators.items()})


# ---- Fix4c (2026-12-14 10:00) --------------------------------------------------------------------------------
# Fix4b 38098 (2000 it): standing roll current halved (sum I^2 21.6 -> 10.3 A^2) and push-back falls 9 -> 4 %, but
# stairs-down falls 2 -> 10 %, foot in the air while standing 3.4 -> 6.4 %, nose-up pitch 4.2 -> 5.9 deg, FL apex
# 46 -> 35 mm, terrain level 4.4 -> 3.9 in training. Two changes were mixed. Fix4c = ONE change on Fix3: the
# standing roll current cost alone (Fix4b weight and cap), CoM and delay ranges as in Fix3.
# KJ 2026-12-14: stairs, terrain tracking and speed, falls and the roll splay while walking must get better or stay.


@configclass
class CheondungRoughStudentFix4cEnvCfg(CheondungRoughStudentFix3EnvCfg):
    """Fix4c: Fix3 + roll drive current cost while standing (nothing else changed); resume from Fix3 36099."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_roll_hold = RewTerm(
            func=stand_roll_hold,
            weight=FIX4B_ROLL_HOLD["weight"],
            params={"command_name": "base_velocity", "cap": FIX4B_ROLL_HOLD["cap"]},
        )


# ---- Fix5 (2026-12-14 18:00) ---------------------------------------------------------------------------------
# Fix4b / Fix4c not adopted (standing roll current cost: the stairs_down curriculum level sank and the falls on
# 9-12 cm steps going down forward rose 13 -> 27 / 42 %). KJ: stop that line, strengthen the weak spots of 36099.
# Where 36099 falls (fixed levels, model M5): only stairs down, and only on levels 7-9 (steps 9-12 cm): fwd 5 / 15
# / 20 %, back 5 / 5 / 30 % (20 robots per level); with the CoM 8 cm forward from level 5 (7 cm) on, with 40 ms
# delay and with base mass x1.4 on levels 7-9 again. Up to 9 cm nothing falls in any condition but CoM forward.
# Why: stairs_down is promoted by the travel rule at > 0.8 of the commanded travel, and 36099 reaches 0.82-0.84
# only up to level 4 (0.79 / 0.75 / 0.70 / 0.75 / 0.66 on levels 5-9 forward, lower sideways), so the training
# level settles at 3.5 and the policy almost never sees 9-12 cm steps going down.
# Fix5 = ONE change on Fix3: stairs_down joins the relaxed travel rule of the boxes (up > 0.7, down < 0.4), so the
# level can settle around 6-8. Rewards, model ranges, CoM and delay ranges as in Fix3.


@configclass
class CheondungRoughStudentFix5EnvCfg(CheondungRoughStudentFix3EnvCfg):
    """Fix5: Fix3 + relaxed curriculum rule on stairs_down (more training on high steps going down); resume from
    Fix3 36099."""

    def __post_init__(self):
        super().__post_init__()
        p = self.curriculum.terrain_levels.params
        p["relaxed_types"] = tuple(p.get("relaxed_types", ("boxes",))) + ("stairs_down",)



# ---- Fix6 (2026-12-15 00:35) ---------------------------------------------------------------------------------
# Fix5 38098 not adopted: stairs down on 9-12 cm steps, falls fwd / back / side 13 / 13 / 8 % (36099) -> 55 / 2 / 7 %.
# Per-step dumps (cheondung_stairs_check.py --dump fwd; scripts/stairs/fall_scan.py, fall_detail.py, edge_cross.py,
# edge_gait.py in the tools folder): nearly every counted fall starts at the FIRST step edge. The front foot can
# reach 6 cm (99th percentile) to 10 cm (max) below its standing height; from 9.5 cm steps on the first front foot
# over the edge hangs in the air and the other front foot lifts on the gait rhythm before it has landed (36099: in
# 34-39 % of the crossings, no front support 0.16-0.25 s at p90; Fix5 at 11.5 cm: 84 %, 0.42 s median), the front
# end drops (nose down 40 deg against 24 deg in good crossings) and the body touches the tread. Fix1c 34100 lands
# that foot in 0.18 s at 15 deg nose down and keeps the other foot down (0-5 % events). So exposure alone (Fix5)
# taught backward / sideways descent but not this.
# Fix6 = Fix5 (stairs_down on the relaxed curriculum rule, needed to meet such steps at all) + ONE reward:
# pair_air_gap = each body end whose two feet are both in the air for more than 0.10 s, weight -5 per s
# (a 0.3 s gap costs -1.0; the term is silent in 36099's normal walking).
FIX6_PAIR_AIR = dict(weight=-5.0, grace=0.10)


@configclass
class CheondungRoughStudentFix6EnvCfg(CheondungRoughStudentFix5EnvCfg):
    """Fix6: Fix5 + cost on a body end with both feet in the air (front support at step edges); resume from Fix3
    36099."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.pair_air_gap = RewTerm(
            func=pair_air_gap,
            weight=FIX6_PAIR_AIR["weight"],
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "grace": FIX6_PAIR_AIR["grace"],
            },
        )


# ---- Fix7 (2026-12-15 05:15) ---------------------------------------------------------------------------------
# Fix6 38098 not adopted: stairs down 9-12 cm forward, events 14 % (36099) -> 48 % (1800-robot dumps), as Fix5
# (55 %); pair_air_gap did not shorten the time without front support (p90 0.22 -> 0.59 s).
# Cause found in the reward: swing_descent_near_ground uses w = 1 for the whole way below the lift-off level, so a
# foot stepping down a stair is charged over the whole drop (0.5-0.9 reward / s on those steps against 0.1-0.2 on the
# platform; scripts/stairs/descent_cost.py). More stairs-down exposure therefore taught slower foot descent (Fix1c
# 34100 0.74 m/s, 36099 0.63, Fix5 0.58) and slower walking there (0.33 -> 0.23 m/s), and the first front foot over
# an edge hangs in the air until the front end drops.
# Fix7 = Fix5 (stairs_down on the relaxed curriculum rule) + ONE change: the descent weight fades out below the
# lift-off level within 3 cm (below_band). No pair_air_gap, so Fix7 against Fix5 shows this change alone.
FIX7_DESCENT_BELOW_BAND = 0.03


@configclass
class CheondungRoughStudentFix7EnvCfg(CheondungRoughStudentFix5EnvCfg):
    """Fix7: Fix5 + swing descent cost limited to 3 cm below the lift-off level; resume from Fix3 36099."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_descent.params["below_band"] = FIX7_DESCENT_BELOW_BAND


# ---- Stairs1 (2026-12-17 01:30) ------------------------------------------------------------------------------
# KJ 2026-12-17: two walking policies. NORMAL (flat, slopes; soft step and roll care only there) and STAIRS (do not
# optimise stability or softness, only get over high obstacles fast). Stairs1 is the first STAIRS policy: the blind
# student (proprioceptive history, no camera), continued by PPO from Fix7 38000; a teacher with the height scan and
# the depth student come later. It is meant to run only while the robot is on stairs / high obstacles.
# Against Fix7:
# * terrain: stairs and blocks 80 % of the columns (slopes out), steps to 20 cm up / 25 cm down (were 12 cm).
#   The curriculum finds the height this policy can reach (camera teacher Cam2b: ledges up to ~13 cm, 2026-12-11).
# * out: the soft-landing terms (touchdown_velocity, swing_descent, feet_impact), the roll-splay terms
#   (roll_mode_motion, roll_mode_offset, roll_splay_fast) and the trot-pattern term (diagonal_mismatch).
# * weaker: vertical body velocity and roll / pitch rate costs (climbing fast IS vertical body motion), body height
#   and body tilt costs x1/3 (2026-12-11 kinematics: with a level body the foot lifts only ~10-13 cm; higher steps
#   need the body pitched / raised and the leg swung far forward).
# * kept: tracking, clearance, stumble, stall, stand terms, and everything that protects the hardware (torques,
#   joint limits, joint acceleration, action rate, leg-body keep-out, undesired contacts, mechanical power) and the
#   termination on body contact (a fall is a failed crossing).
STAIRS1_UP_HEIGHT = (0.04, 0.20)
STAIRS1_DOWN_HEIGHT = (0.04, 0.25)
STAIRS1_TILES = {"flat": 0.10, "rough": 0.10, "slope_up": 0.0, "slope_down": 0.0,
                 "stairs_up": 0.40, "stairs_down": 0.30, "boxes": 0.10}
STAIRS1_DROP = ("touchdown_velocity", "swing_descent", "feet_impact", "roll_mode_motion", "roll_mode_offset",
                "roll_splay_fast", "diagonal_mismatch")
STAIRS1_BODY = {"lin_vel_z_l2": -0.5, "ang_vel_xy_l2": -0.05, "base_height_l2": -10.0, "terrain_orientation": -0.5}


@configclass
class CheondungRoughStudentStairs1EnvCfg(CheondungRoughStudentFix7EnvCfg):
    """Stairs1: stairs specialist (blind student), Fix7 without the soft-landing / roll-splay terms on stairs up
    to 20 cm up and 25 cm down; resume from Fix7 38000."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, prop in STAIRS1_TILES.items():
            gen.sub_terrains[name].proportion = prop
        gen.sub_terrains["stairs_up"].step_height_range = STAIRS1_UP_HEIGHT
        gen.sub_terrains["stairs_down"].step_height_range = STAIRS1_DOWN_HEIGHT
        self.scene.terrain.terrain_generator = gen
        for name in STAIRS1_DROP:
            setattr(self.rewards, name, None)
        for name, w in STAIRS1_BODY.items():
            getattr(self.rewards, name).weight = w
        p = self.curriculum.quality_ramp.params
        p["targets"] = {k: v for k, v in p["targets"].items() if k not in STAIRS1_DROP}


@configclass
class CheondungS2R8M5StairsEnvCfg(CheondungS2R8M5EnvCfg):
    """Evaluation only (2026-12-17): model M5 with the Stairs1 step heights (stairs up 4-20 cm, stairs down
    4-25 cm; level L = lo + (hi - lo) * L / 10 ... (L + 1) / 10), to compare stairs policies above the 12 cm
    limit of the other eval tasks. Everything else as S2R8M5."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        gen.sub_terrains["stairs_up"].step_height_range = STAIRS1_UP_HEIGHT
        gen.sub_terrains["stairs_down"].step_height_range = STAIRS1_DOWN_HEIGHT
        self.scene.terrain.terrain_generator = gen


# ---- StairsT1 (2026-12-17 06:20): stairs teacher with the height scan ------------------------------------------
# KJ 12-17 06:10: "start the stairs teacher training" (plan told to him: height scan input, a reward for climbing,
# fixed push strength, hardware-protection terms kept). Stage 1 of the stairs policy line (teacher -> distillation
# -> depth camera); Stairs1 (blind) had moved nothing above ~12 cm up and ~12-14 cm forward down.
# StairsT1 = the Stairs1 env and rewards with
# * the fine height scan (345 points, x -0.40 .. +0.70 m) in the actor, start = Stairs1 39999 with zero weights on
#   the scan inputs (scripts/autoq_helpers/make_cam_init.py), so iteration 0 walks exactly like Stairs1 39999;
# * single ledges next to the stairs (climb_up = out of a pit 5-25 cm, climb_down = off a box 5-25 cm, as in the
#   camera stage): KJ's aim names "high obstacles", and one ledge asks for the high step once instead of at every
#   tread; the ledges get what the stairs have in every tile-type list (clearance target, no power / tilt cost);
# * climb_gain: weight x metres of new height under the base on stairs_up / climb_up (the 12-11 finding: the
#   normal gait lifts a foot only ~10-13 cm, higher needs the body pitched / raised and the leg swung far forward;
#   the camera-stage climb_progress paid for standing on top and moved the limit by 2 cm only);
# * disturbances at a fixed scale: the push curriculum lowers itself to 0 on tall stairs (Stairs1: 0.8 -> 0 within
#   600 iterations because falls stay above its 15 % limit).
# Kept: joint / torque / acceleration / action-rate / keep-out / undesired-contact costs, target clamps and the
# body-contact termination (hardware protection). Pass rule as in the camera stage: tile eval with the true scan
# clearly better than with the blind scan (cheondung_stairs_check.py --encoder flat).
STAIRST1_TILES = {"flat": 0.10, "rough": 0.05, "slope_up": 0.0, "slope_down": 0.0,
                  "stairs_up": 0.30, "stairs_down": 0.25, "boxes": 0.05}
STAIRST1_LEDGES = {
    "climb_up": terrain_gen.MeshPitTerrainCfg(proportion=0.15, pit_depth_range=(0.05, 0.25), platform_width=2.0),
    "climb_down": terrain_gen.MeshBoxTerrainCfg(proportion=0.10, box_height_range=(0.05, 0.25), platform_width=2.0),
}
STAIRST1_CLIMB_WEIGHT = 20.0  # per metre of new height under the base (a 15 cm step = 3.0)
STAIRST1_PUSH_SCALE = 0.5  # fixed: force pulses up to 30 N, kicks 0.75 m/s and 0.25 rad/s


def _ledges_like_stairs(cfg) -> None:
    """Ledge tiles get what the stairs have in every tile-type list of the rewards, the commands and the levels."""
    for name in dir(cfg.rewards):
        params = getattr(getattr(cfg.rewards, name), "params", None)
        if not isinstance(params, dict):
            continue
        for key in ("exclude_types", "include_types"):
            types = params.get(key)
            if types:
                extra = tuple(v for k, v in CAM1B_LIKE.items() if k in types and v not in types)
                params[key] = tuple(types) + extra
    scale = dict(cfg.commands.base_velocity.special_terrain_scale)
    scale["climb_up"] = scale.get("stairs_up", 1.0)
    cfg.commands.base_velocity.special_terrain_scale = scale
    p = cfg.curriculum.terrain_levels.params
    p["height_types"] = tuple(p.get("height_types", ("stairs_up",))) + ("climb_up",)
    p["height_up_steps"] = {"climb_up": 0.8}
    p["height_down_steps"] = {"climb_up": 0.5}
    if "stairs_down" in p.get("relaxed_types", ()):
        p["relaxed_types"] = tuple(p["relaxed_types"]) + ("climb_down",)


@configclass
class CheondungRoughStudentStairsT1EnvCfg(CheondungRoughStudentStairs1EnvCfg):
    """StairsT1: stairs teacher = Stairs1 + fine height scan in the actor, ledge tiles, climb_gain, fixed pushes;
    start from Stairs1 39999 with zero scan weights."""

    def __post_init__(self):
        super().__post_init__()
        _add_fine_scan(self)
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, prop in STAIRST1_TILES.items():
            gen.sub_terrains[name].proportion = prop
        for name, t in STAIRST1_LEDGES.items():
            gen.sub_terrains[name] = copy.deepcopy(t)
        self.scene.terrain.terrain_generator = gen
        _ledges_like_stairs(self)
        self.rewards.climb_gain = RewTerm(
            func=climb_gain, weight=STAIRST1_CLIMB_WEIGHT, params={"tile_types": ("stairs_up", "climb_up")}
        )
        # fall_low below 0 and fall_high above 1: the scale never moves
        self.curriculum.push_force.params.update(
            init_scale=STAIRST1_PUSH_SCALE, max_scale=STAIRST1_PUSH_SCALE, fall_low=-1.0, fall_high=2.0
        )


# ---- StairsT2 (2026-12-17 13:40): stairs teacher, paws-up-first climbing ---------------------------------------
# KJ 12-17 13:25 "start" on the proposal after the climbing-motion study of StairsT1 1999 (per-step dumps on the
# ledge tiles; tools scripts/stairs1/climb_study.py, ledge_reach.py):
# * StairsT1 gets onto a ledge "body over the edge first, feet come up underneath" (the landing foot is under or
#   behind its hip), so it stops near the belly clearance: 16 cm forward, ~20 cm backward (it rears more there);
# * at 20-24 cm the counted falls are the level body's end touching the wall (base contact = episode end) before
#   any foot is up; torque (p95 8-14 N*m) and the joint range (a straddle pose exists up to 25 cm) are not the limit;
# * nothing in the rewards pays for leading feet on top (climb_gain reads the ground under the base only) and the
#   ledge curriculum sits at ~15 cm.
# StairsT2 = StairsT1 (rewards, scan, pushes, termination unchanged), from StairsT1 1999, plus
# * foot_climb_gain: each foot's new standing height above the tile origin, weight x metres per foot, paid once
#   (leading feet set on the ledge are paid when they land);
# * lead_raise_gain: the leading body end raised in front of a wall higher than 12 cm, paid once per episode up to
#   12 cm of raise (about 25 deg) - the pose that lets the body end clear the wall and the leading feet reach over;
# * ledges up 12-25 cm (was 5-25: level L is now 12.65 + 1.3 L cm, so the levels are fine around the limit) on
#   30 % of the columns (was 15 %); stairs and the down ledges keep 20 / 20 / 15 %.
# Kept: joint / torque / acceleration / action-rate / keep-out / undesired-contact costs, target clamps and the
# body-contact termination (hardware protection). Eval task unchanged (Isaac-Velocity-Rough-S2R8M5StairsT-Cheondung,
# ledges 5-25 cm), so StairsT2 is compared with StairsT1 on the same tiles.
STAIRST2_TILES = {"flat": 0.05, "rough": 0.05, "slope_up": 0.0, "slope_down": 0.0,
                  "stairs_up": 0.20, "stairs_down": 0.20, "boxes": 0.05, "climb_up": 0.30, "climb_down": 0.15}
STAIRST2_CLIMB_UP_RANGE = (0.12, 0.25)
STAIRST2_FOOT_GAIN = 8.0  # per metre and foot (two leading feet set on a 20 cm ledge = 3.2, all four = 6.4)
STAIRST2_LEAD_RAISE = dict(weight=15.0, min_wall=0.12, cap=0.12)  # at most 15 x (0.12 - 0.02) = 1.5 per episode
STAIRST2_UP_TILES = ("stairs_up", "climb_up")


@configclass
class CheondungRoughStudentStairsT2EnvCfg(CheondungRoughStudentStairsT1EnvCfg):
    """StairsT2: StairsT1 + pay for leading feet standing higher and for the leading end raised at a wall, ledges
    up 12-25 cm on 30 % of the columns; resume from StairsT1 1999."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, prop in STAIRST2_TILES.items():
            gen.sub_terrains[name].proportion = prop
        gen.sub_terrains["climb_up"].pit_depth_range = STAIRST2_CLIMB_UP_RANGE
        self.scene.terrain.terrain_generator = gen
        self.rewards.foot_climb_gain = RewTerm(
            func=foot_climb_gain,
            weight=STAIRST2_FOOT_GAIN,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "scanner_cfg": SceneEntityCfg("fine_scanner"),
                "tile_types": STAIRST2_UP_TILES,
            },
        )
        self.rewards.lead_raise_gain = RewTerm(
            func=lead_raise_gain,
            weight=STAIRST2_LEAD_RAISE["weight"],
            params={
                "scanner_cfg": SceneEntityCfg("fine_scanner"),
                "command_name": "base_velocity",
                "tile_types": STAIRST2_UP_TILES,
                "min_wall": STAIRST2_LEAD_RAISE["min_wall"],
                "cap": STAIRST2_LEAD_RAISE["cap"],
            },
        )


# ---- StairsT3 (2026-12-17 19:00): stairs teacher, body may touch an edge while climbing ---------------------------
# KJ 12-17 "start" on the proposal after the StairsT2 evals (HANDOFF 18:50): StairsT2 rears up and sets the leading
# feet higher (single ledge forward ~16 -> ~19-20 cm), but what is left fails on the body-contact termination:
# * ledges 22-24 cm: 33 of 40 runs end with the body end touching the wall at ~10 deg of pitch, before the rear-up;
# * stairs_up forward "falls" 9 -> 35 %: all of them the reared-up body touching a step, none a tip-over.
# StairsT3 = StairsT2 (rewards, scan, tiles, pushes unchanged), from StairsT2 3998, with ONE change, on the
# stairs_up / climb_up tiles only:
# * termination base_contact -> base_contact_climb: a body touch no longer ends the episode there; it ends when the
#   robot has tipped over (> 60 deg) or the body stays in contact for more than 1 s (lying on the belly / stuck);
# * base_touch_cost: every step with a body contact costs weight x (1 + force / 50 N, force part capped at 6), so a
#   brush is cheap, a touch that carries weight or a hard hit is not (the body is the printed shell).
# Every other tile keeps the old rule (any body contact ends the episode). Hardware-protection costs unchanged.
# Eval note: cheondung_stairs_check.py counts "fell" at the first body touch - for StairsT3 read tip-overs and touch
# time separately (dumps: base_hit, g).
STAIRST3_TOUCH = dict(weight=-5.0, force_scale=50.0, force_cap=6.0, max_touch_s=1.0)


@configclass
class CheondungRoughStudentStairsT3EnvCfg(CheondungRoughStudentStairsT2EnvCfg):
    """StairsT3: StairsT2 + the body may touch on stairs_up / climb_up tiles (ends on tip-over or > 1 s of contact,
    touch charged by base_touch_cost); resume from StairsT2 3998."""

    def __post_init__(self):
        super().__post_init__()
        self.terminations.base_contact.func = base_contact_climb
        self.terminations.base_contact.params.update(
            tile_types=STAIRST2_UP_TILES, max_touch_s=STAIRST3_TOUCH["max_touch_s"]
        )
        self.rewards.base_touch = RewTerm(
            func=base_touch_cost,
            weight=STAIRST3_TOUCH["weight"],
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "tile_types": STAIRST2_UP_TILES,
                "force_scale": STAIRST3_TOUCH["force_scale"],
                "force_cap": STAIRST3_TOUCH["force_cap"],
            },
        )


@configclass
class CheondungS2R8M5StairsTEnvCfg(CheondungS2R8M5StairsEnvCfg):
    """Evaluation only (2026-12-17): the tall-stairs eval env with the fine scan in the actor and the ledge tiles
    of StairsT1 (cheondung_stairs_check.py --terrain stairs_up,stairs_down,climb_up,climb_down [--encoder flat])."""

    def __post_init__(self):
        super().__post_init__()
        _add_fine_scan(self)
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, t in STAIRST1_LEDGES.items():
            gen.sub_terrains[name] = copy.deepcopy(t)
        self.scene.terrain.terrain_generator = gen


# ---- Jump1 (2026-12-18 10:30): jump-up specialist, first run ------------------------------------------------------
# KJ 12-18: three modes (normal walk -> stairs gait -> jump-up when the step is too high for the stairs gait); "wait
# order lifted, jump-up goal = continuous 25 cm, train on your own and keep going after each report".
# What the stairs teachers showed (StairsT1-T3, perfect height scan): ~12-13 cm continuous stairs, ~18-20 cm single
# ledge; above that the leading feet never get above the edge and the body front bumps the wall - with or without
# the body-contact termination. Torque and joint range are not the limit; the gait and its costs are.
# Jump1 = StairsT3 (scan, climb gains, body-touch rule, pushes) from StairsT3 5997, changed toward a bound / jump:
# * forward only: commands vx 0.3-0.8 m/s, small vy / yaw, no pure side / back / turn commands (the depth cameras
#   look forward; the mode is entered facing the stairs);
# * tiles: stairs_up 45 % with steps 10-28 cm (level L = 10 + 1.8 L cm; 25 cm = level 8.3), ledges up 15-32 cm on
#   35 %, the rest 5 % each (flat, boxes, stairs_down, climb_down);
# * foot_reach_gain: pays each foot tip's new height in front of an edge, standing or in the air, up to the edge
#   + 4 cm - the missing signal between "foot stays below the edge" and "foot stands on top";
# * costs that punish the motion a jump is made of: lin_vel_z_l2 out, base_height_l2 -10 -> -2, ang_vel_xy_l2
#   -0.05 -> -0.02, action_rate_l2 and dof_acc_l2 fixed at half their ramp targets (-0.01, -2.5e-7), the fine
#   (std 0.1) speed tracking 1.5 -> 0.5 (a bound moves in pulses);
# * landing_force: foot contact force above 220 N (2 x body weight on one foot) costs -0.05 per N and step - the
#   hardware-protection term for landings (printed gears). Kept unchanged: torque cost, joint limits, leg-body
#   keep-out, undesired contacts, target clamps, tip-over / 1 s body-contact termination on the up tiles.
# Weights are estimates. Eval task: Isaac-Velocity-Rough-S2R8M5Jump-Cheondung (same step heights as the training).
JUMP1_TILES = {"flat": 0.05, "rough": 0.0, "slope_up": 0.0, "slope_down": 0.0, "stairs_up": 0.45,
               "stairs_down": 0.05, "boxes": 0.05, "climb_up": 0.35, "climb_down": 0.05}
JUMP1_STAIRS_UP = (0.10, 0.28)
JUMP1_CLIMB_UP = (0.15, 0.32)
JUMP1_CMD = dict(lin_vel_x=(0.3, 0.8), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.8, 0.8), standing=0.1)
JUMP1_REACH_GAIN = 8.0  # per metre and foot, as foot_climb_gain
JUMP1_BODY = {"base_height_l2": -2.0, "ang_vel_xy_l2": -0.02, "track_lin_vel_xy_fine": 0.5}
JUMP1_FIXED = {"action_rate_l2": -0.01, "dof_acc_l2": -2.5e-7}  # taken out of the quality ramp
JUMP1_LANDING = dict(weight=-0.05, threshold=220.0)


def _jump_tiles(gen) -> None:
    for name, prop in JUMP1_TILES.items():
        gen.sub_terrains[name].proportion = prop
    gen.sub_terrains["stairs_up"].step_height_range = JUMP1_STAIRS_UP
    gen.sub_terrains["climb_up"].pit_depth_range = JUMP1_CLIMB_UP


@configclass
class CheondungRoughStudentJump1EnvCfg(CheondungRoughStudentStairsT3EnvCfg):
    """Jump1: jump-up specialist = StairsT3 with forward-only commands, tall up tiles (stairs 10-28 cm, ledges
    15-32 cm), foot_reach_gain, relaxed body-motion / smoothness costs and a landing force cost; resume from
    StairsT3 5997."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        _jump_tiles(gen)
        self.scene.terrain.terrain_generator = gen
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = JUMP1_CMD["lin_vel_x"]
        cmd.ranges.lin_vel_y = JUMP1_CMD["lin_vel_y"]
        cmd.ranges.ang_vel_z = JUMP1_CMD["ang_vel_z"]
        cmd.rel_standing_envs = JUMP1_CMD["standing"]
        cmd.rel_turn_envs = 0.0
        cmd.rel_side_envs = 0.0
        cmd.rel_back_envs = 0.0
        cmd.fast_vx_max = 0.0
        feet = SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)
        self.rewards.foot_reach_gain = RewTerm(
            func=foot_reach_gain,
            weight=JUMP1_REACH_GAIN,
            params={
                "asset_cfg": feet,
                "scanner_cfg": SceneEntityCfg("fine_scanner"),
                "command_name": "base_velocity",
                "tile_types": STAIRST2_UP_TILES,
            },
        )
        self.rewards.lin_vel_z_l2 = None
        for name, w in {**JUMP1_BODY, **JUMP1_FIXED}.items():
            getattr(self.rewards, name).weight = w
        p = self.curriculum.quality_ramp.params
        p["targets"] = {k: v for k, v in p["targets"].items() if k not in JUMP1_FIXED}
        self.rewards.landing_force = RewTerm(
            func=base_mdp.contact_forces,
            weight=JUMP1_LANDING["weight"],
            params={
                "threshold": JUMP1_LANDING["threshold"],
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
            },
        )


@configclass
class CheondungS2R8M5JumpEnvCfg(CheondungS2R8M5StairsTEnvCfg):
    """Evaluation only (2026-12-18): the StairsT eval env with the Jump1 step heights (stairs up 10-28 cm, ledges
    up 15-32 cm; level L = lo + (hi - lo) * L / 10 ... (L + 1) / 10)."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        gen.sub_terrains["stairs_up"].step_height_range = JUMP1_STAIRS_UP
        gen.sub_terrains["climb_up"].pit_depth_range = JUMP1_CLIMB_UP
        self.scene.terrain.terrain_generator = gen


# ---- Jump2 (2026-12-18 15:40): Jump1 + anti-flip ---------------------------------------------------------------------
# Jump1 7996 result (evals on Isaac-Velocity-Rough-S2R8M5Jump-Cheondung, forward, 20 robots per level, against
# StairsT3 5997 on the same tiles):
# * single ledge, got on top: 16 cm 20, 17.5 cm 18, 19 cm 16, 21 cm 9, 22.6 cm 13, 24 cm 9, 26-29 cm 3-4, 31 cm 0
#   (StairsT3: about half at 18 cm, 4 at 20-22 cm, 0 at 24 cm) -> reach ~19-20 cm -> ~24 cm;
# * stairs, steps climbed in 8 s: 11 cm 2.7 (StairsT3 1.5), 14.5 cm 2.2 (0.8), 16 cm 1.5 (0.6), 18-20 cm 1.0 (0.4),
#   22-28 cm 0.4-0.7 (0.0-0.3);
# * no jump appeared: flight (no foot loaded) a few % of the time, peak upward base speed 0.5-0.9 m/s while hip and
#   knee already reach their no-load speed (15.1 / 18.9 rad/s). The manoeuvre is a rear-up: body pitch +40..+60 deg,
#   front feet lifted ~37 cm, then the rear legs push;
# * main failure = backward tip-over: stairs 20-25 % at 12-15 cm, 45-70 % at 16-20 cm, 95 % above 21 cm; ledges
#   25-50 % at 21-24 cm, 75-85 % above 26 cm (in the eval the robots end on their backs). Nothing in Jump1 charged
#   the tip-over itself (the episode just ended);
# * hardware load up against StairsT3: peak foot force per robot median 349 -> 410 N (3.8 x weight), hip torque p95
#   10.9 -> 16.0 N*m, above 90 % of the hip limit in 1.3 % of the steps.
# Jump2 = Jump1 (tiles, commands, gains, costs unchanged), from Jump1 7996, with the tip-over charged:
# * tip_over: one-time -5 when the robot tips over (> 60 deg) on the stairs_up / climb_up tiles (about the reward of
#   one climbed 25 cm step: climb_gain 5 + part of the foot gains);
# * pitch_over: nose-up pitch above 48 deg costs up to -5 per second (linear, full at 68 deg), every tile - the
#   successful ledge climbs of Jump1 stayed at +40..+53 deg, the flips went through +60.
# Geometry note for the goal (continuous 25 cm): on the 0.31 m tread a 25 cm rise is a 39 deg staircase; with the
# feet one tread apart (wheelbase 0.30 m) the centre of mass at standing leg length is over the REAR feet, so the
# climb needs a crouched body there (margin ~6 cm at 15 cm leg length). Deeper treads are much easier - open
# question to KJ which stairs he means; tiles unchanged in this run.
JUMP2_TIP = -5.0
JUMP2_PITCH = dict(weight=-5.0, start_deg=48.0, full_deg=68.0)


@configclass
class CheondungRoughStudentJump2EnvCfg(CheondungRoughStudentJump1EnvCfg):
    """Jump2: Jump1 + one-time tip-over charge on the climbing tiles + cost of nose-up pitch above 48 deg; resume
    from Jump1 7996."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.tip_over = RewTerm(
            func=tip_over_event, weight=JUMP2_TIP, params={"tile_types": STAIRST2_UP_TILES}
        )
        self.rewards.pitch_over = RewTerm(
            func=pitch_over,
            weight=JUMP2_PITCH["weight"],
            params={"start_deg": JUMP2_PITCH["start_deg"], "full_deg": JUMP2_PITCH["full_deg"]},
        )


# ---- Jump3 (2026-12-18 22:40): Jump2 + stairs-up zones by tread depth -------------------------------------------------
# KJ 12-18 16:05 / 16:15: deeper treads may be mixed in as a learning aid, the GOAL and the pass judgement stay
# continuous 25 cm stairs on the 0.31 m tread; zones by tread depth, each with its own step-height curriculum, the
# share of the deep zones reduced from run to run. KJ 22:30: "start the training schedule, go on by your own
# judgement afterwards, report".
# Jump2 9995 result (HANDOFF 21:00): single ledge half or more on top up to ~26 cm, but on the 0.31 m staircase the
# wall is at ~21 cm steps (60 % clear ONE 20 cm step, 0.3-0.7 steps above it). On the 0.31 m tread the feet of both
# body ends never stand on one tread (wheelbase 0.30 m), so every step is climbed from a split stance; on a 0.50 m
# tread all four feet fit on one tread = the single-ledge climb (which works) repeated, 0.40 m is in between.
# Jump3 = Jump2 (commands, gains, costs, termination unchanged), from Jump2 9995, with ONE change, the tiles:
# * stairs_up (0.31 m tread, the goal tile) 45 -> 30 % of the columns, new zones stairs_up_d40 / stairs_up_d50
#   (tread 0.40 / 0.50 m, same step heights 10-28 cm) 15 % each, ledges up 35 -> 20 %, the rest 5 % each;
# * the new zones get what stairs_up has in every tile-type list (rewards, body-touch termination, command shares,
#   height-judged level curriculum with its own level per zone).
# Height field cells are 0.1 m: 0.31 / 0.41 / 0.51 give 3 / 4 / 5 cells (6 / 5 / 4 steps per side of the 6 m tile).
# Evals: goal tile = Isaac-Velocity-Rough-S2R8M5Jump-Cheondung (unchanged, 0.31 m); side information on the deep
# treads = ...JumpD40 / ...JumpD50 (the same eval env with the stairs_up tread set to 0.40 / 0.50 m).
JUMP3_TILES = {"flat": 0.05, "rough": 0.0, "slope_up": 0.0, "slope_down": 0.0, "stairs_up": 0.30,
               "stairs_down": 0.05, "boxes": 0.05, "climb_up": 0.20, "climb_down": 0.05,
               "stairs_up_d40": 0.15, "stairs_up_d50": 0.15}
JUMP3_TREADS = {"stairs_up_d40": 0.41, "stairs_up_d50": 0.51}  # 4 / 5 height-field cells


def _tiles_like(cfg, src: str, new: tuple) -> list:
    """Every tile-type list or dict of the rewards, terminations, level curriculum and command shares that names
    ``src`` also gets the names in ``new``. Returns what was changed (for the config check)."""
    changed = []
    for group_name in ("rewards", "terminations", "curriculum"):
        group = getattr(cfg, group_name)
        for name in dir(group):
            if name.startswith("_"):
                continue
            params = getattr(getattr(group, name), "params", None)
            if not isinstance(params, dict):
                continue
            for key, val in list(params.items()):
                if isinstance(val, (tuple, list)) and src in val:
                    params[key] = tuple(val) + tuple(n for n in new if n not in val)
                    changed.append(f"{group_name}.{name}.{key}")
                elif isinstance(val, dict) and src in val:
                    params[key] = {**{n: val[src] for n in new}, **val}
                    changed.append(f"{group_name}.{name}.{key}")
    scale = dict(cfg.commands.base_velocity.special_terrain_scale)
    if src in scale:
        for n in new:
            scale.setdefault(n, scale[src])
        cfg.commands.base_velocity.special_terrain_scale = scale
        changed.append("commands.base_velocity.special_terrain_scale")
    return changed


def _tread_zones(gen, treads: dict) -> None:
    """Add copies of the stairs_up tile with other tread depths (appended, so the old column order is kept)."""
    for name, tread in treads.items():
        t = copy.deepcopy(gen.sub_terrains["stairs_up"])
        t.step_width = tread
        gen.sub_terrains[name] = t


@configclass
class CheondungRoughStudentJump3EnvCfg(CheondungRoughStudentJump2EnvCfg):
    """Jump3: Jump2 + stairs-up zones with 0.40 / 0.50 m treads next to the 0.31 m goal tile (learning aid; goal
    and judgement on 0.31 m); resume from Jump2 9995."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        _tread_zones(gen, JUMP3_TREADS)
        for name, prop in JUMP3_TILES.items():
            gen.sub_terrains[name].proportion = prop
        self.scene.terrain.terrain_generator = gen
        _tiles_like(self, "stairs_up", tuple(JUMP3_TREADS))


@configclass
class CheondungS2R8M5JumpD40EnvCfg(CheondungS2R8M5JumpEnvCfg):
    """Evaluation only (2026-12-18): the jump eval env with the stairs_up tread at 0.40 m (side information; the
    goal tile is the 0.31 m one of Isaac-Velocity-Rough-S2R8M5Jump-Cheondung)."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        gen.sub_terrains["stairs_up"].step_width = JUMP3_TREADS["stairs_up_d40"]
        self.scene.terrain.terrain_generator = gen


@configclass
class CheondungS2R8M5JumpD50EnvCfg(CheondungS2R8M5JumpEnvCfg):
    """Evaluation only (2026-12-18): the jump eval env with the stairs_up tread at 0.50 m (side information)."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        gen.sub_terrains["stairs_up"].step_width = JUMP3_TREADS["stairs_up_d50"]
        self.scene.terrain.terrain_generator = gen


# ---- Down1 (2026-12-18 23:00): first DOWN teacher ------------------------------------------------------------------
# KJ 12-18 21:10-21:20 (CLAUDE.md "Four motion modes"): going down gets its own policy, ONE policy for every down
# step (4-25 cm, no low / high split), forward descent first (the cameras keep seeing the steps); backward only if
# the forward descent fails at the high end. KJ 22:30: run the schedule on your own judgement.
# Where the line stands (StairsT3 5997, scan teacher, eval task Isaac-Velocity-Rough-S2R8M5StairsT-Cheondung):
# going down was never the topic of the stairs teachers (30-35 % of the columns, all command directions); the Jump
# line got worse at it. The blind students fell forward at the first step edge above ~12 cm (front foot hangs in the
# air, the front end drops onto the tread); the scan lowered that (ledge forward falls 43 -> 28 % in StairsT1).
# Down1 = StairsT3 (scan, rewards, body-contact rules, pushes unchanged), from StairsT3 5997, as a down specialist:
# * forward only: vx 0.2-0.7 m/s, small vy / yaw, no pure side / back / turn commands (as the Jump line);
# * tiles: stairs_down 45 % (steps 4-25 cm), climb_down = off a box 35 % (5-25 cm), 5 % each flat / boxes /
#   stairs_up / climb_up (so the policy keeps walking and small ups; the up tiles keep the StairsT heights);
# * landing_force: foot contact force above 220 N costs -0.05 per N and step (hardware protection for the printed
#   gears, the same term as in the Jump line; stepping off a 25 cm edge is a landing).
# Kept: every body-motion cost of StairsT3 (lin_vel_z, ang_vel_xy, base height, orientation: a descent should be
# controlled, unlike the jump), the body-contact termination on the down tiles (any body touch ends the episode
# there), joint / torque / keep-out costs, target clamps. Nothing down-specific is rewarded yet: this run measures
# what exposure + the scan give; the evals decide what Down2 needs (edge approach, nose-down pitch, foot placement).
DOWN1_TILES = {"flat": 0.05, "rough": 0.0, "slope_up": 0.0, "slope_down": 0.0, "stairs_up": 0.05,
               "stairs_down": 0.45, "boxes": 0.05, "climb_up": 0.05, "climb_down": 0.35}
DOWN1_STAIRS_DOWN = (0.04, 0.25)
DOWN1_CLIMB_DOWN = (0.05, 0.25)
DOWN1_CMD = dict(lin_vel_x=(0.2, 0.7), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.8, 0.8), standing=0.1)


@configclass
class CheondungRoughStudentDown1EnvCfg(CheondungRoughStudentStairsT3EnvCfg):
    """Down1: first down teacher = StairsT3 with forward-only commands, down tiles on 80 % of the columns (stairs
    4-25 cm, ledges 5-25 cm) and the landing force cost; resume from StairsT3 5997."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, prop in DOWN1_TILES.items():
            gen.sub_terrains[name].proportion = prop
        gen.sub_terrains["stairs_down"].step_height_range = DOWN1_STAIRS_DOWN
        gen.sub_terrains["climb_down"].box_height_range = DOWN1_CLIMB_DOWN
        self.scene.terrain.terrain_generator = gen
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = DOWN1_CMD["lin_vel_x"]
        cmd.ranges.lin_vel_y = DOWN1_CMD["lin_vel_y"]
        cmd.ranges.ang_vel_z = DOWN1_CMD["ang_vel_z"]
        cmd.rel_standing_envs = DOWN1_CMD["standing"]
        cmd.rel_turn_envs = 0.0
        cmd.rel_side_envs = 0.0
        cmd.rel_back_envs = 0.0
        cmd.fast_vx_max = 0.0
        self.rewards.landing_force = RewTerm(
            func=base_mdp.contact_forces,
            weight=JUMP1_LANDING["weight"],
            params={
                "threshold": JUMP1_LANDING["threshold"],
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
            },
        )


# ---- Jump4 (2026-12-19 05:00): Jump2 + the body may rest on an edge while climbing ------------------------------------
# KJ 12-19 04:20: "when Down1 ends, run Jump4". Jump3 (deeper tread zones) did not move the wall on the 0.31 m tread
# and is not the base; Jump4 starts from Jump2 9995 with the Jump2 tiles.
# Where the wall is (scripts/stairs1/stairs_stance.py / stairs_f1r0.py on the Jump2 and Jump3 dumps, 0.31 m tread):
# from ~20 cm steps the robots stop in ONE stance - front pair on step 1, rear pair still on the floor (pitch +36..+41
# deg) - and tip over from it (19.9 cm: 8 of 20 get the rear pair up, 21.7 cm 2, 25.3 cm 2 / 0). In that stance the
# rear hip is at the height of step 1 (+2.6 cm at 19.9 cm steps, -0.4 at 21.7, -3.5 at 25.3) while a rear foot needs
# the hip ~11 cm above the tread to be set on it (shortest leg; the 13 cm limit of the walking gait is the same
# number). On a single ledge of the same height the policy solves this by walking the front feet 42-47 cm onto the
# plateau and pulling the body over the edge; on the staircase the next riser is 31 cm further and blocks that. So the
# rear end has to be carried by something else while its feet come up: a hop (not found in three runs; hip and knee
# already at their no-load speed) or the body lying on a step edge for a moment (a mantle / belly-supported climb).
# The second one was priced out so far: body contact costs -5 x (1 + force / 50 N) per second and ends the episode
# after 1 s (StairsT3 rule, kept through Jump1-3), although KJ allowed the body to touch an edge while climbing
# (12-17 19:20).
# Jump4 = Jump2 (tiles, commands, gains, tip-over and pitch costs unchanged), from Jump2 9995, with the body-support
# rule relaxed on the up tiles:
# * unbroken body contact allowed for 4 s instead of 1 s before the episode ends (tip-over still ends it);
# * base_touch weight -5 -> -1 (resting half the weight on an edge for 1.5 s: about -3 against ~+20 of gains for
#   one 25 cm step);
# * base_slam (new, hardware protection): body contact force above 150 N (1.4 x body weight) costs -0.05 per N and
#   second above it, so the cheaper touch does not pay for dropping the body onto an edge.
# What to check in the result: steps climbed on the 0.31 m tread first; then how long and how hard the body rests on
# the edges (the body is a box in the model: cameras and covers of the real underside are not modelled) - whether such
# a climb is acceptable on the robot is KJ's decision.
JUMP4_TOUCH = dict(weight=-1.0, max_touch_s=4.0)
JUMP4_SLAM = dict(weight=-0.05, threshold=150.0)


@configclass
class CheondungRoughStudentJump4EnvCfg(CheondungRoughStudentJump2EnvCfg):
    """Jump4: Jump2 + longer and cheaper body support on the up tiles (4 s, weight -1) + a cost on hard body hits;
    resume from Jump2 9995."""

    def __post_init__(self):
        super().__post_init__()
        self.terminations.base_contact.params["max_touch_s"] = JUMP4_TOUCH["max_touch_s"]
        self.rewards.base_touch.weight = JUMP4_TOUCH["weight"]
        self.rewards.base_slam = RewTerm(
            func=base_mdp.contact_forces,
            weight=JUMP4_SLAM["weight"],
            params={
                "threshold": JUMP4_SLAM["threshold"],
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
            },
        )


# ---- Down2 (2026-12-19 15:00): Down1 + a price on the nose dive -----------------------------------------------------
# Down1 7996 (evals 12-19, forward): single ledges are clean down to ~23 cm (tip-overs 10 -> 2 %), continuous stairs
# on the 0.31 m tread are not: clean to ~12-14 cm, 35-60 % tip-overs from 14.5 cm up.
# What the falls are (dumps STD_downF_*, scripts/stairs/edge_cross.py, fall_detail.py, stairs1/approach_angle.py):
# * forward somersaults that start at a step edge, mostly the first one (tip ~1.0 s after the base passes the platform
#   edge, 0.4-1.5 treads out): pitch -13 deg before the edge, -22 at it, -39 half a second later, then over at
#   2-4 rad/s. The robots that get down keep the pitch at -17..-21 deg (p5 -28).
# * why a ledge works and stairs do not: body length (hip axes 0.30 m) = one tread (0.31 m). After the front feet are
#   on tread 1 the next drop comes before the rear feet have left the level above (front two steps below the rear =
#   pitch 44-48 deg at 14.5-16.6 cm steps). It is the mirror of the up wall (front on step 1, rear on the floor).
# * speed: at 0.2 m/s (18 s) the tip-overs per step descended are about half those at 0.4 m/s, not zero.
# * approach angle (the eval spawns with a random yaw): square on (< 20 deg off the face normal) 56 % tip-overs,
#   30-45 deg 24 % (Down1 and StairsT3 pooled, steps 13.5-24 cm) - an oblique descent lengthens the tread along the
#   body. The policy cannot choose it (yaw is commanded); reported to KJ as an operating rule / later design point.
# Nothing in Down1 charged the dive itself: on the down tiles the first body touch ends the episode with no charge.
# Down2 = Down1 (tiles, commands, body-contact rules unchanged), from Down1 7996, plus two terms on the down tiles:
# * nose_dive: nose-down pitch beyond 30 deg costs up to -5 per second (linear, full at 50 deg);
# * body_fall: one-time -5 when the episode ends there by a body touch or a tip-over (as tip_over in Jump2, which cut
#   the tip-overs on the up stairs 60 -> 38 %).
DOWN_TILES = ("stairs_down", "climb_down")
DOWN2_DIVE = dict(weight=-5.0, start_deg=30.0, full_deg=50.0)
DOWN2_FALL = -5.0


@configclass
class CheondungRoughStudentDown2EnvCfg(CheondungRoughStudentDown1EnvCfg):
    """Down2: Down1 + nose-down pitch cost (> 30 deg) and a one-time fall charge on the down tiles; resume from
    Down1 7996."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.nose_dive = RewTerm(
            func=nose_dive,
            weight=DOWN2_DIVE["weight"],
            params={
                "start_deg": DOWN2_DIVE["start_deg"],
                "full_deg": DOWN2_DIVE["full_deg"],
                "tile_types": DOWN_TILES,
            },
        )
        self.rewards.body_fall = RewTerm(
            func=body_fall_event,
            weight=DOWN2_FALL,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": self.terminations.base_contact.params["threshold"],
                "tile_types": DOWN_TILES,
            },
        )


# ---- Down3 (2026-12-19 20:00): Down1 + pay every foot for each lower step, charge the fall ---------------------------
# Down2 9995 (Down1 + nose_dive from 30 deg + body_fall -5) is NOT adopted: stairs-down tip-overs 22 -> 0 %, but by
# refusing. On steps of 15.6 cm and more the robots put the front pair on step 1 and stand there (19 s run: longest
# stop 11-14 s; at least 3 steps down: 15.6 cm 3 of 20, 17.7 cm and above 0 of 20; Down1 in 8 s: 15 / 11 / 6-7 of 20).
# Even on 11-13 cm steps it is slower than Down1. Action std grew 0.57 -> 1.49.
# Why: from "front pair on step 1, rear pair on the level above" there are two ways on. (a) the front pair steps down
# again = two steps of difference = pitch 44-48 deg at 14.5-16.6 cm: Down1's way, it ends in the somersaults, and the
# 30 deg limit and the fall charge closed it. (b) the rear pair comes down onto the same tread (body 0.30 m, tread
# 0.31 m: feet tucked under the body) = never more than one step of difference (28 deg at 16 cm, 40 deg at 25 cm):
# no run has found it, and nothing pays for it - progress is paid only through velocity tracking, which a stalled
# robot loses slowly, while a fall costs at once.
# Down3 = Down1 (tiles, commands, body-contact rules), from Down1 7996 (not from Down2: refusal habit, high noise):
# * foot_descend_gain: 8 per metre and foot of new lowest standing height (the mirror of foot_climb_gain) on the
#   down tiles - each foot set on a lower step is paid once, the rear feet as much as the front feet, so bringing
#   the rear pair down pays as much as moving the front pair on, and standing still pays nothing;
# * body_fall: one-time -10 on the down tiles (a 16 cm step pays 4 feet x 0.16 m x 8 = 5: going on is worth it while
#   the fall risk per step is below one third; Down1 was at 10-15 % per step);
# * nose_dive: from 42 deg (one step of difference at 25 cm = 40 deg stays free), full at 60 deg, -5 per second.
DOWN3_FOOT_GAIN = 8.0
DOWN3_FALL = -10.0
DOWN3_DIVE = dict(weight=-5.0, start_deg=42.0, full_deg=60.0)


@configclass
class CheondungRoughStudentDown3EnvCfg(CheondungRoughStudentDown1EnvCfg):
    """Down3: Down1 + per-foot pay for each lower step, a one-time fall charge (-10) and a nose-down pitch cost from
    42 deg on the down tiles; resume from Down1 7996."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.foot_descend_gain = RewTerm(
            func=foot_climb_gain,
            weight=DOWN3_FOOT_GAIN,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                "scanner_cfg": SceneEntityCfg("fine_scanner"),
                "tile_types": DOWN_TILES,
                "descend": True,
            },
        )
        self.rewards.body_fall = RewTerm(
            func=body_fall_event,
            weight=DOWN3_FALL,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": self.terminations.base_contact.params["threshold"],
                "tile_types": DOWN_TILES,
            },
        )
        self.rewards.nose_dive = RewTerm(
            func=nose_dive,
            weight=DOWN3_DIVE["weight"],
            params={
                "start_deg": DOWN3_DIVE["start_deg"],
                "full_deg": DOWN3_DIVE["full_deg"],
                "tile_types": DOWN_TILES,
            },
        )


# ---- Jump5 (2026-12-19 20:30): Jump4 + the tip-over priced higher, sideways lean charged ---------------------------
# KJ 2026-12-19 20:10: "Jump5 = keep / strengthen the climbing, tip over less".
# Jump4 11994 over 19 s on the 0.31 m stairs (dump JPD_upF_jump4_11994_t20; stairs1/up_tip_study.py): 70 % climb 4+
# steps of 16-20 cm in a row, but 5 / 2 / 10 of 20 tip over on the way at 16.3 / 18.1 / 19.9 cm (5 more only after
# the top, at the tile border) and 15 of 20 at 21.7 cm. How:
# * direction at the tip frame: backward 15, SIDEWAYS 13 (|roll| >= 45 deg, mostly together with 50-57 deg of pitch),
#   forward 2. Nothing in the Jump line charges roll (terrain_orientation -0.5 only); upright climbers stay at
#   |roll| median 13, p99 41 deg.
# * fast: 0.6 s before the tip the pitch is 34 deg (median; upright climbers 29 deg, p90 44) - the pitch_over cost
#   from 48 deg does not see it coming; pitch rate 50-130 deg/s.
# * the tip-over costs -5 once, a climbed 20 cm step pays about +16 (climb_gain 4, foot_climb_gain 6.4, reach gain):
#   cheap against the gains.
# Jump5 = Jump4 (tiles, commands, gains, body support unchanged), from Jump4 11994:
# * tip_over -5 -> -10 (a 20 cm step still pays more than a tip-over costs: no reason to refuse, the Down2 mistake);
# * roll_over (new): |roll| above 35 deg costs up to -5 per second (full at 55 deg) on the up tiles.
JUMP5_TIP = -10.0
JUMP5_ROLL = dict(weight=-5.0, start_deg=35.0, full_deg=55.0)


@configclass
class CheondungRoughStudentJump5EnvCfg(CheondungRoughStudentJump4EnvCfg):
    """Jump5: Jump4 + tip-over charge -10 + cost of sideways lean above 35 deg on the up tiles; resume from Jump4
    11994."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.tip_over.weight = JUMP5_TIP
        self.rewards.roll_over = RewTerm(
            func=roll_over,
            weight=JUMP5_ROLL["weight"],
            params={
                "start_deg": JUMP5_ROLL["start_deg"],
                "full_deg": JUMP5_ROLL["full_deg"],
                "tile_types": STAIRST2_UP_TILES,
            },
        )


# ---- Jump6 (2026-12-20 08:30): Jump5 + a flatter body on the stairs --------------------------------------------------
# KJ 2026-12-20 08:00 "resume" (the series goes on by my own judgement) after the Jump5 report.
# Jump5 13993 (0.31 m tread, 19 s): tip-overs on the way up 5/2/10/15 -> 3/2/3/10 of 20 at 16.3/18.1/19.9/21.7 cm,
# 4+ steps 16/18/13/4 of 20: the ~21 cm wall did not move (fourth run).
# Where the wall is in the Jump5 dump (stairs1/stairs_f1r0.py, stairs_stance.py on JPD_upF_jump5_13993_t20): still the
# stance "front pair on step 1, rear pair on the floor" (tips from it 5/7/8/8 at 21.7-27.1 cm). In it the body is held
# PARALLEL TO THE STAIRCASE: pitch +34..+38 deg (the 21.7 cm stairs are a 35 deg slope), base 28-30 cm above the
# floor, so the rear hip is 20 cm above the floor = 1.9 cm BELOW step 1 at 21.7 cm, -6.1 at 25.3 (+2.0..+3.5 at
# 18-20 cm, where 18-19 of 20 get the rear pair up). A rear foot can be set on a tread only with its hip ~5-7 cm above
# it (ledge_reach.py, policy range: foot 4.5-7.5 cm below the hip when 10-20 cm ahead of / behind it).
# The legs allow more: longest leg 28.7 cm, so with the rear legs stretched the rear hip can be +7.0 / +5.2 / +3.4 cm
# above step 1 at 21.7 / 23.5 / 25.3 cm - with a body pitch of ~15-25 deg (front legs crouched on step 1: front hip
# 14-17 cm above its feet) instead of 34-38. Nothing charges the nose-up stance below 48 deg (pitch_over), and
# terrain_orientation asks for half the slope only weakly (-0.036 of the episode reward).
# Jump6 = Jump5 (commands, gains, tip / roll / pitch costs, body support unchanged), from Jump5 13993:
# * nose_up (new, stairs_up tiles only): nose-up pitch above 20 deg costs up to -1 per second (full at 40 deg):
#   -0.7 / s at 34 deg (about -4 over the 5.7 s the robots stand in that stance at 21.7 cm, a climbed 20 cm step
#   pays ~+16), -0.25 / s at 25 deg. Ledges (climb_up) keep the rear-up technique (+40..+53 deg) uncharged.
# * stairs_up step heights 10-28 -> 16-28 cm in the training (levels of 1.2 cm instead of 1.8 cm around the wall;
#   16 cm is already climbed by 16 of 20). The eval task keeps 10-28 cm.
# Expectation: the static margin says 22-24 cm can open, 25 cm stays marginal (+3.4 cm). What to check: rear hip
# above step 1 and pitch in the stance (stairs_f1r0.py), 4+ steps at 21.7 / 23.5 cm, and that 16-20 cm is not lost.
JUMP6_NOSE_UP = dict(weight=-1.0, start_deg=20.0, full_deg=40.0)
JUMP6_STAIRS_UP = (0.16, 0.28)


@configclass
class CheondungRoughStudentJump6EnvCfg(CheondungRoughStudentJump5EnvCfg):
    """Jump6: Jump5 + cost of nose-up pitch above 20 deg on the stairs_up tiles + stairs_up steps 16-28 cm; resume
    from Jump5 13993."""

    def __post_init__(self):
        super().__post_init__()
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        gen.sub_terrains["stairs_up"].step_height_range = JUMP6_STAIRS_UP
        self.scene.terrain.terrain_generator = gen
        self.rewards.nose_up = RewTerm(
            func=pitch_over,
            weight=JUMP6_NOSE_UP["weight"],
            params={
                "start_deg": JUMP6_NOSE_UP["start_deg"],
                "full_deg": JUMP6_NOSE_UP["full_deg"],
                "tile_types": ("stairs_up",),
            },
        )


# ---- Jump7 (2026-12-20 14:10): Jump5 with the action clip 5 -> 9 (hip targets up to the target clamps) --------------
# Jump6 15992 result (NOT adopted): the nose_up cost stayed at -0.10..-0.11 through the run and the stance did not
# change (front pair on step 1, rear pair on the floor: pitch +33 deg, rear hip -0.3 cm against step 1 at 21.7 cm,
# -2.2 at 23.5, -5.2 at 25.3; Jump5 -1.9 / -2.0 / -6.1). 19 s, 0.31 m tread, 4+ steps of 20: 16.3 cm 16 -> 14,
# 18.1 cm 18 -> 16, 19.9 cm 13 -> 10, 21.7 cm 4 -> 6; rear pair onto step 1 at 21.7 / 23.5 / 25.3 cm 13/6/1 -> 14/9/3;
# slower on the low steps (8 s: 10-17 cm 1.0-2.0 -> 0.7-1.3 steps; the training had no steps below 16 cm).
# What the Jump6 dump shows about the limit (JPD_upF_jump6_15992_t20, targets "tgt"): the policy output is clipped at
# +-5 (runner clip_actions) x 0.25 rad = +-71.6 deg around the default pose for EVERY joint, and the hip-pitch targets
# sit on that clip: rear hips at +72 deg for 38 % (RL) / 17 % (RR) of the upright time on the 21-28 cm stairs, front
# hips at -72 deg for 24 % / 15 %. The joint target clamps are wider (hip -116..108 deg). ledge_reach.py: with the
# +-71.6 deg range a foot 10-20 cm ahead of / behind its hip gets at most to 4.5-7.5 cm BELOW the hip; with the clamp
# range a foot 15-20 cm ahead gets 4-6 cm ABOVE the hip. So the "rear hip must be 5-7 cm above the tread" rule that
# makes the ~21 cm wall on the 0.31 m tread (longest leg 28.7 cm) comes from the action clip, not from the leg.
# (Knee and hip-roll targets are clamped tighter than the clip already, a wider clip changes only the hip pitch.)
# Precedent: the emote Wave5+ runners use clip_actions 9 for the same reason (raised FR hip).
# Jump7 = Jump5 env unchanged (tiles 10-28 cm, gains, tip -10, roll cost; NO nose_up), from Jump5 13993, runner
# clip_actions 5 -> 9 (+-129 deg before the target clamps). Evals of Jump7 checkpoints need the same clip: task
# Isaac-Velocity-Rough-S2R8M5JumpC9-Cheondung. DEPLOYMENT of a Jump7 policy must clip the outputs at 9 and keep the
# hip target clamps (robot session's job, on KJ's word only).
# What to check: 4+ steps at 21.7 / 23.5 / 25.3 cm, rear-foot lift and hip targets in the wall stance, tip-overs and
# load (a wider target = a larger position error = more torque demand; costs unchanged).


@configclass
class CheondungRoughStudentJump7EnvCfg(CheondungRoughStudentJump5EnvCfg):
    """Jump7: the Jump5 env unchanged; the change is in the runner (clip_actions 9). Resume from Jump5 13993."""

    def __post_init__(self):
        super().__post_init__()


# ---- Jump9 (2026-12-20 21:30): Jump5 + no full pay for standing at the wall + look-ahead 5 s -----------------------
# KJ 2026-12-20 ~21:15 "go on with Jump9" after the blind-spot analysis of the Jump reward (HANDOFF 21:00, tool
# stairs1/reward_blind_spots.py on the new-mass Jump5 dumps, 60 robots per height, 0.4 m/s):
# * tracking pay without progress 1.84-2.13 per s, with progress 2.09-2.30: standing in front of the step costs
#   nothing; robots make no progress for 28 / 51 / 63 % of the time at 19.9 / 23.5 / 25.3 cm;
# * gamma 0.99 at 50 Hz looks 2 s ahead, the rear pair follows the front pair after 2.3 s (16-20 cm), 4.4 s (23.5),
#   8.5 s (25.3): 56 of 60 robots at 25.3 cm end with the front pair up and the rear pair down.
# Jump9 = Jump5 (tiles, gains, commands, posture costs unchanged) on the weighed masses +
# * stall_tracking_cut: on the up tiles the tracking pay falls to 50 % between 2 and 4 s after the last progress
#   (new outward distance or new standing height of the feet; 3 cm); turning round is no progress;
# * runner gamma 0.99 -> 0.996 (1 / (1 - gamma) = 250 steps = 5 s);
# * tip_over -10 -> -15: the cut takes up to ~0.9 per s x 5 s = ~4.6 from the value of staying upright in front of the
#   step, so the charge grows by the same amount - tipping over must not become the cheaper way out.
# What to check: rear pair after the front pair (time, share) and 4+ steps at 21.7 / 23.5 / 25.3 cm, tip-overs,
# share of time without progress; in training Episode_Reward/stall_cut and the base_contact share (0.47 before).
JUMP9_TRACKING = (
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "track_lin_vel_y_exp",
    "track_lin_vel_x_exp",
    "track_lin_vel_xy_fine",
    "track_lin_vel_xy_mid",
)
JUMP9_TIP = -15.0


@configclass
class CheondungRoughStudentJump9EnvCfg(CheondungRoughStudentJump5EnvCfg):
    """Jump9: Jump5 + tracking pay halved while there is no climbing progress + tip-over charge -15; the runner looks
    5 s ahead (gamma 0.996)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.tip_over.weight = JUMP9_TIP
        self.rewards.stall_cut = RewTerm(
            func=stall_tracking_cut,
            weight=-1.0,
            params={"term_names": JUMP9_TRACKING, "tile_types": STAIRST2_UP_TILES},
        )


# ---- Flat1 (2026-12-22): flat-ground walking specialist from 29600 ---------------------------------------------
# KJ 2026-12-22: on the robot (asphalt) 29600 walks better than Fix7 38000; "no more sharing with the stairs: walk
# better on flat ground", "keep the body height while walking and standing", "running: when 1 m/s is tracked well,
# raise it up to 2 m/s". Sim-to-real replay of the robot runs (scripts/simgap/s2r_cmp.py, HANDOFF 2026-12-22):
# 29600's sim (corrected model M5) shakes as its robot run does (body rates x1.0), 38000's sim is 2x quieter than
# its robot run, i.e. the Fix line bought a smoothness that does not exist on the robot. So Flat1 starts again from
# the robot-proven 29600 and keeps its rewards (S2R9b), with:
# * the corrected actuator / encoder model in training (_fix3_model, as Fix3);
# * tiles without stairs: flat 40, rough 35 (asphalt), slopes 10 + 10, low boxes 5 %;
# * base_height_l2 -30 -> -90 (body height held while walking and standing; target 0.245 m unchanged);
# * vx_shortfall (new, -2 per m/s of missing forward speed on flat / rough): 29600 reaches 0.62 m/s at a 1.0 m/s
#   command on the corrected model and the exponential tracking terms are flat that far from the command;
# * speed_levels (new curriculum): forward command limit on flat / rough starts at 1.0 m/s and grows by 0.1 up to
#   2.0 each time the robots commanded near the limit average 0.8 x their command (S2R9b had a fixed 1.5).
FLAT1_TILES = {"flat": 0.40, "rough": 0.35, "slope_up": 0.10, "slope_down": 0.10, "stairs_up": 0.0,
               "stairs_down": 0.0, "boxes": 0.05}
FLAT1_BASE_HEIGHT = -90.0
FLAT1_SHORTFALL = dict(weight=-2.0, min_command=0.3, cap=1.0, tile_types=("flat", "rough"))
FLAT1_SPEED = dict(start=1.0, top=2.0, step=0.1, ratio_up=0.8, band=0.8, window=2400)


@configclass
class CheondungRoughStudentFlat1EnvCfg(CheondungRoughStudentS2R9bEnvCfg):
    """Flat1: flat-ground specialist, S2R9b rewards on the corrected model, no stairs, body height held, forward
    speed limit grown by tracking (1.0 -> 2.0 m/s); resume from S2R9b 29600."""

    def __post_init__(self):
        super().__post_init__()
        _fix3_model(self)
        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        for name, prop in FLAT1_TILES.items():
            gen.sub_terrains[name].proportion = prop
        self.scene.terrain.terrain_generator = gen
        self.rewards.base_height_l2.weight = FLAT1_BASE_HEIGHT
        c = dict(FLAT1_SHORTFALL)
        self.rewards.vx_shortfall = RewTerm(func=vx_shortfall, weight=c.pop("weight"), params=c)
        self.commands.base_velocity.fast_vx_max = FLAT1_SPEED["start"]
        self.curriculum.speed_levels = CurrTerm(func=speed_command_levels, params=dict(FLAT1_SPEED))


# Flat2 (KJ 2026-12-22 "학습 시작해"): Flat1 continued from flat1_32199 with ONE change - the speed-limit gate is judged on
# the flat tiles only. In Flat1 the gate ratio over all tiles stayed at 0.75 (< 0.80) although the flat tile tracked 0.93,
# so the range above 1.0 m/s never opened. The walking / standing height gap is accepted by KJ (no height change).
FLAT2_SPEED = dict(FLAT1_SPEED, tile_types=("flat",), min_envs=16)


@configclass
class CheondungRoughStudentFlat2EnvCfg(CheondungRoughStudentFlat1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.speed_levels = CurrTerm(func=speed_command_levels, params=dict(FLAT2_SPEED))


# Flat3 (KJ 2026-12-22: "try 3"): Flat2 36198 continued with ONE change - half of the flat / rough envs keep drawing their
# forward command only up to 1.0 m/s. In Flat2 every such env drew vx uniformly up to the grown limit (1.8 m/s), so the
# share of slow forward commands shrank as the limit rose and the 0.5 m/s tracking fell 0.96 -> 0.87 while the speeds
# above 1.0 m/s improved. The speed limit restarts at 1.5 (its state is not in the checkpoint; Flat2 passed that gate).
FLAT3_SLOW = dict(share=0.5, vmax=1.0)
FLAT3_SPEED = dict(FLAT2_SPEED, start=1.5)


@configclass
class CheondungRoughStudentFlat3EnvCfg(CheondungRoughStudentFlat2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.fast_slow_share = FLAT3_SLOW["share"]
        self.commands.base_velocity.fast_slow_max = FLAT3_SLOW["vmax"]
        self.commands.base_velocity.fast_vx_max = FLAT3_SPEED["start"]
        self.curriculum.speed_levels = CurrTerm(func=speed_command_levels, params=dict(FLAT3_SPEED))
