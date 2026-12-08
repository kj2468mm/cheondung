"""Cheondung velocity-tracking environment on flat ground."""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ... import mdp
from ...velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg
from .cheondung_cfg import ACTUATED_JOINTS, CHEONDUNG_CFG
from .commands import CheondungVelocityCommandCfg
from .disturbances import impulse_push, impulse_push_reset, push_curriculum
from .events import reset_cheondung_joints
from .rewards import feet_air_time_yaw, stand_still_yaw
from .rewards import foot_clearance as foot_clearance_reward

STANDING_HEIGHT = 0.245  # base origin above the ground in the CAD standing pose [m]

# base mesh in the base link frame: x -0.306..0.266, y +-0.086, z -0.036..0.144 m (CoM at x -0.044, z 0.062)
# force application points are sampled inside this box, about 2.5 cm in from the edges
PUSH_POS_RANGE = {"x": (-0.28, 0.24), "y": (-0.08, 0.08), "z": (-0.03, 0.13)}
# pulse force at curriculum scale 1 (PA-LOCO, Go1 ~12 kg: xy +-60 N, z +-10 N)
PUSH_FORCE_XY, PUSH_FORCE_Z = 60.0, 10.0
PUSH_INTERVAL = (6.0, 12.0)  # seconds between pulses
ACT = SceneEntityCfg("robot", joint_names=ACTUATED_JOINTS, preserve_order=True)


OBS_LAG = {"delay_min_lag": 0, "delay_max_lag": 1}  # sensor latency 0..1 policy step (0..20 ms)


@configclass
class CheondungObservationsCfg:
    """Policy sees only what the real robot can measure; the critic also gets base linear velocity."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), **OBS_LAG)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), **OBS_LAG)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": ACT}, noise=Unoise(n_min=-0.01, n_max=0.01), **OBS_LAG
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": ACT}, noise=Unoise(n_min=-1.5, n_max=1.5), **OBS_LAG
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Noise- and delay-free state for the critic."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ACT})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ACT})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class CheondungRewards(RewardsCfg):
    # -30 = Go2 value (was -10: about 2 cm RMS height error)
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-30.0, params={"target_height": STANDING_HEIGHT})
    # return to the default standing pose when neither translation nor rotation is commanded
    stand_still = RewTerm(
        func=stand_still_yaw,
        weight=-0.5,
        params={"command_name": "base_velocity", "asset_cfg": ACT},
    )
    # lift the foot tip during the swing (real gait uses foot_h = 80 mm)
    foot_clearance = RewTerm(
        func=foot_clearance_reward,
        weight=0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "target_height": 0.06,
            "std": 0.05,
            "tanh_mult": 2.0,
        },
    )
    # keep the legs under the body (no splayed hips)
    roll_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_roll_joint"])},
    )


@configclass
class CheondungFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    observations: CheondungObservationsCfg = CheondungObservationsCfg()
    rewards: CheondungRewards = CheondungRewards()

    def __post_init__(self):
        super().__post_init__()

        # physics: PhysX (mimic joints verified there); Python actuator path for the coupled model
        self.sim.physics.default = self.sim.physics.physx
        self.sim.use_newton_actuators = False

        # scene: flat ground, no height scanner
        self.scene.robot = replace(CHEONDUNG_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None

        # commands: vx/vy around the phone controller limits (BOOST 650 mm/s); yaw up to 1.6 rad/s (2x the 45 deg/s phone limit)
        #   per resample: 15 % turn-in-place, 10 % standing, rest = random (vx, vy, wz) with 30 % heading control
        #   resampling every 4..8 s gives many stop -> start transitions (start by stepping, not by leaning)
        self.commands.base_velocity = CheondungVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 8.0),
            rel_standing_envs=0.1,
            rel_heading_envs=0.3,
            rel_turn_envs=0.15,
            turn_rate_range=(0.3, 1.6),
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=CheondungVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 0.8), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-1.6, 1.6), heading=(-math.pi, math.pi)
            ),
        )

        # actions: the 12 actuated joints only (mimic joints follow the knees)
        self.actions.joint_pos.joint_names = ACTUATED_JOINTS
        self.actions.joint_pos.preserve_order = True
        self.actions.joint_pos.scale = 0.25

        # events
        self.events.reset_robot_joints = EventTerm(
            func=reset_cheondung_joints,
            mode="reset",
            params={"position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0)},
        )
        # TPU 85A feet on common floors (wood, tile, concrete, mats)
        self.events.physics_material.params["static_friction_range"] = (0.5, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.4, 1.0)
        self.events.physics_material.params["make_consistent"] = True
        self.events.base_external_force_torque = None
        # start from tilted, moving states so balance recovery is practiced every episode
        #   z offset: a 0.3 rad tilt lowers the hip on one side by about 4.5 cm
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (0.03, 0.06),
            "roll": (-0.3, 0.3),
            "pitch": (-0.3, 0.3),
            "yaw": (-math.pi, math.pi),
        }
        # velocity kicks every 8..12 s; the range grows with the push curriculum (0.5 -> 1.0 m/s, 0 -> 0.5 rad/s)
        self.events.push_robot.interval_range_s = (8.0, 12.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
        # force pulses on the base at random points (0.1..0.3 s every 6..12 s), magnitude from the curriculum
        self.events.impulse_push = EventTerm(
            func=impulse_push,
            mode="interval",
            interval_range_s=(0.0, 0.0),  # evaluated every policy step; the term keeps its own timers
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "force_xy": PUSH_FORCE_XY,
                "force_z": PUSH_FORCE_Z,
                "scale": 0.0,
                "duration_range": (0.1, 0.3),
                "interval_range": PUSH_INTERVAL,
                "pos_range": PUSH_POS_RANGE,
            },
        )
        self.events.impulse_push_reset = EventTerm(
            func=impulse_push_reset,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base"), "interval_range": PUSH_INTERVAL},
        )
        # disturbance curriculum: +5 % per 4096 resets while falls < 5 %, -5 % when falls > 15 %
        self.curriculum.push_force = CurrTerm(func=push_curriculum)

        # rewards
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.dof_torques_l2.weight = -2.0e-4
        self.rewards.dof_torques_l2.params["asset_cfg"] = ACT
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = ACT
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.feet_air_time.func = feet_air_time_yaw  # also active for turn-in-place
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_air_time.params["threshold"] = 0.2  # real swing = GAIT_T*(1-DUTY) = 0.55*0.35 = 0.19 s
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
        # stronger body tilt / tilt-rate penalties: start a motion with a step, not by leaning the body
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.ang_vel_xy_l2.weight = -0.1
        self.rewards.dof_pos_limits.weight = -1.0
        self.rewards.dof_pos_limits.params["asset_cfg"] = ACT

        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"

    def play_mode(self):
        """Play / keyboard: no disturbances, upright start."""
        super().play_mode()
        self.events.impulse_push = None
        self.events.impulse_push_reset = None
        self.curriculum.push_force = None
        self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)}
