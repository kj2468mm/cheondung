"""Cheondung articulation configuration.

Values marked PLACEHOLDER must be replaced once ODrive settings / measurements are available.
"""

import math
import os

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from .actuators import CheondungMotorCfg

# Robot URDF (override with the CHEONDUNG_URDF environment variable). Since 2026-12-20: link masses from weighing the
# real legs (1.575 kg each, base 4.80 kg, total 11.1 kg as before); cheondung.urdf has the older estimate (legs 1.29 kg).
CHEONDUNG_URDF = os.environ.get(
    "CHEONDUNG_URDF",
    os.path.join(os.path.expanduser("~"), "cheondung", "description", "urdf", "cheondung_mass1220.urdf"),
)

LEGS = ("FL", "FR", "RL", "RR")
# Actuated joints in a fixed order (used for observations, actions and deployment).
ACTUATED_JOINTS = [f"{g}_{j}_joint" for g in LEGS for j in ("roll", "hip", "knee")]
MIMIC_JOINTS_RE = ".*_(crank|rodBE|rodCF|foot)_joint"

# Motor data (joint side, after the gearbox). Gear ratios: roll 36, hip 20, knee 16.
#   effort  = Kt * I_lim * N        (PLACEHOLDER: I_lim = 20 A)
#   no-load = motor no-load speed / N at 22.2 V (PLACEHOLDER: measure on the robot)
#   stall   = 3 x effort            (PLACEHOLDER: Kt * V / R_phase * N once R_phase is known)
EFFORT = {"hip": 25.6, "knee": 20.5, "roll": 16.6}  # N*m
NO_LOAD = {"hip": 15.1, "knee": 18.9, "roll": 23.2}  # rad/s
STALL = {k: 3.0 * v for k, v in EFFORT.items()}
# Reflected rotor inertia J*N^2. The knee motor inertia also loads the hip joint (diagonal approximation).
ARMATURE = {"hip": 0.036 + 0.023, "knee": 0.023, "roll": 0.026}  # kg*m^2
KP, KD = 20.0, 0.6  # N*m/rad, N*m*s/rad (motor side)
# Randomized per environment at every reset (sim dt = 5 ms)
CMD_DELAY = (0, 4)  # command latency [physics steps] -> 0..20 ms
BACKLASH_MAX = math.radians(1.5)  # hip/knee dead band width upper bound [rad] (PLACEHOLDER: measure on the robot)
# 6S pack: 25.2 V full .. ~19.8 V under load, relative to the 22.2 V nominal motor data
VOLTAGE_SCALE = (19.8 / 22.2, 25.2 / 22.2)
BACKLASH_MAX_ROLL = math.radians(5.0)  # roll dead band width upper bound [rad] (cycloid 18:1 + belt; measure on the robot)

CHEONDUNG_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=CHEONDUNG_URDF,
        fix_base=False,
        merge_fixed_joints=False,
        activate_contact_sensors=True,
        joint_drive=sim_utils.UrdfFileCfg.JointDriveCfg(
            target_type={".*_(roll|hip|knee)_joint": "position", MIMIC_JOINTS_RE: "none"},
            gains=sim_utils.UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # q = 0 is the CAD standing pose; foot spheres are 0.245 m below the base origin
        pos=(0.0, 0.0, 0.27),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip_knee": CheondungMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_knee_joint"],
            couple_knee=True,
            actuator_effort_limit={".*_hip_joint": EFFORT["hip"], ".*_knee_joint": EFFORT["knee"]},
            saturation_effort={".*_hip_joint": STALL["hip"], ".*_knee_joint": STALL["knee"]},
            actuator_velocity_limit={".*_hip_joint": NO_LOAD["hip"], ".*_knee_joint": NO_LOAD["knee"]},
            # the hip joint carries hip + knee motor torque, so do not let the solver clip it
            effort_limit_sim=200.0,
            armature={".*_hip_joint": ARMATURE["hip"], ".*_knee_joint": ARMATURE["knee"]},
            stiffness=KP,
            damping=KD,
            friction=0.0,
            min_delay=CMD_DELAY[0],
            max_delay=CMD_DELAY[1],
            backlash_range=(0.0, BACKLASH_MAX),
            voltage_scale_range=VOLTAGE_SCALE,
        ),
        "roll": CheondungMotorCfg(
            joint_names_expr=[".*_roll_joint"],
            actuator_effort_limit=EFFORT["roll"],
            saturation_effort=STALL["roll"],
            actuator_velocity_limit=NO_LOAD["roll"],
            effort_limit_sim=200.0,
            armature=ARMATURE["roll"],
            stiffness=KP,
            damping=KD,
            friction=0.0,
            min_delay=CMD_DELAY[0],
            max_delay=CMD_DELAY[1],
            backlash_range=(0.0, BACKLASH_MAX_ROLL),
            voltage_scale_range=VOLTAGE_SCALE,
        ),
    },
)
"""Cheondung with motor-space hip/knee coupling and DC-motor saturation."""
