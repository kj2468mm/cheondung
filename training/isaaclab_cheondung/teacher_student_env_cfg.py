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
from .curriculum import reward_weight_ramp
from .terrains import PillarsTerrainCfg
from .observations import joint_pos_rel_motor_side, projected_gravity_biased
from .rewards import (
    climb_progress,
    diagonal_contact_mismatch,
    foot_clearance_scan_tiles,
    leg_body_keepout,
    mechanical_power,
    pillar_gap_contact,
    roll_mode_motion,
    roll_mode_offset,
    roll_swing_motion,
    stance_stall,
    stand_quiet,
    stand_still_calm,
    swing_apex_floor,
    swing_descent_near_ground,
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
DEPTH_CAM_PERIOD = 0.1  # [s]
DEPTH_CAM_MAX = {"d415": 3.0, "d405": 1.0}  # [m] clipped range (D405 is good to ~0.5 m)
DEPTH_CAMS = {
    "d415": dict(pos=(0.2312, 0.0201, 0.0834), rot=(0.58404, -0.58341, 0.39887, -0.39930), fx=62.79),
    "d405": dict(pos=(0.2144, 0.0, -0.0074), rot=(0.66444, -0.66444, 0.24191, -0.24191), fx=42.15),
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
