"""Cheondung velocity tracking on mixed terrain (flat, rough, slopes, stairs, boxes) without a camera.

Two presets with the same observations and network (an ADVANCED run resumes from a BASIC checkpoint):
  * Isaac-Velocity-Rough-Cheondung           BASIC: stairs <= 12 cm, slopes <= 19 deg, disturbances <= 0.5
  * Isaac-Velocity-Rough-Advanced-Cheondung  ADVANCED: stairs <= 15 cm, slopes <= 25 deg, disturbances <= 1.0

Differences from the flat task:
  * terrain generator with a 10-level curriculum (``terrains.CHEONDUNG_TERRAINS_CFG``)
  * policy observations carry a 5-step history (0.1 s) so steps and slopes can be felt through the legs
  * the critic also gets a height scan around the base (training only, not needed on the robot)
  * base height and foot clearance are measured relative to the ground, not to the tile origin
  * leg collision shapes for the lower leg (foot link shaft) and rodBE (``cheondung_terrain.urdf``)
  * disturbance curriculum capped at scale 0.5 (starts at 0; the flat task went up to 1.0)
"""

import os

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass, replace

from ... import mdp
from .cheondung_cfg import CHEONDUNG_CFG, CHEONDUNG_URDF
from .flat_env_cfg import CheondungFlatEnvCfg, CheondungObservationsCfg
from .curriculum import reset_command_progress, terrain_levels_progress, track_command_progress
from .disturbances import push_curriculum
from .rewards import feet_air_time_terrain, feet_stumble, foot_clearance_scan, terrain_orientation_l2
from .terrains import CHEONDUNG_TERRAINS_ADVANCED_CFG, CHEONDUNG_TERRAINS_BASIC_CFG

# same robot plus collision cylinders on the lower-leg shaft and rodBE (stair edges must not pass through)
CHEONDUNG_TERRAIN_URDF = os.environ.get(
    "CHEONDUNG_TERRAIN_URDF", os.path.join(os.path.dirname(CHEONDUNG_URDF), "cheondung_terrain_mass1220.urdf")
)
HISTORY = 5  # policy observation history [policy steps] = 0.1 s
PUSH_SCALE_MAX = 0.5  # BASIC: disturbance curriculum cap while terrain is learned (flat task went up to 1.0)
PUSH_SCALE_MAX_ADVANCED = 1.0  # ADVANCED: pulses up to 60 N, kicks 1.0 m/s and 0.5 rad/s
# Curriculum state is not stored in checkpoints. These start values suit runs resumed from a terrain
# checkpoint (the v7 run spent ~400 iterations climbing back from level 0..3 and scale 0).
# For a run from scratch use INIT_TERRAIN_LEVEL_MAX = 3 and PUSH_SCALE_INIT = 0.0.
INIT_TERRAIN_LEVEL_MAX = 5
PUSH_SCALE_INIT = 0.5


def _clip_rates(group):
    """Bound rate observations so a rare contact glitch (joint speed spike) cannot drive the networks far out
    of range. Normal values stay well inside: joint speed <= ~19 rad/s (motor no-load), body rates << 20 rad/s."""
    group.joint_vel.clip = (-30.0, 30.0)
    group.base_ang_vel.clip = (-20.0, 20.0)
    if getattr(group, "base_lin_vel", None) is not None:
        group.base_lin_vel.clip = (-10.0, 10.0)


@configclass
class CheondungRoughObservationsCfg(CheondungObservationsCfg):
    @configclass
    class PolicyCfg(CheondungObservationsCfg.PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.history_length = HISTORY
            self.flatten_history_dim = True
            _clip_rates(self)

    @configclass
    class CriticCfg(CheondungObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0)
        )

        def __post_init__(self):
            super().__post_init__()
            _clip_rates(self)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class CheondungRoughEnvCfg(CheondungFlatEnvCfg):
    observations: CheondungRoughObservationsCfg = CheondungRoughObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # robot with lower-leg collision shapes
        self.scene.robot = replace(
            CHEONDUNG_CFG,
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=replace(CHEONDUNG_CFG.spawn, asset_path=CHEONDUNG_TERRAIN_URDF),
        )

        # terrain + curriculum (start on the easier half)
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = CHEONDUNG_TERRAINS_BASIC_CFG
        self.scene.terrain.max_init_terrain_level = INIT_TERRAIN_LEVEL_MAX
        # level up / down by the share of commanded travel actually achieved (the stock distance-from-spawn
        # rule demotes good walkers when commands change direction every 4..8 s)
        # stairs_up: judged by steps actually climbed (up >= 3 steps; down < 1 step only in episodes with
        # >= 2 m of forward command, since stairs cannot be climbed backwards / sideways); boxes: relaxed travel
        # ratio 0.7 / 0.4 (backward and sideways commands there never reach 0.8); others: 0.8 / 0.5
        self.curriculum.terrain_levels = CurrTerm(
            func=terrain_levels_progress,
            params={
                "relaxed_types": ("boxes",),
                "relaxed_up_ratio": 0.7,
                "relaxed_down_ratio": 0.4,
                "height_types": ("stairs_up",),
                "up_steps": 3.0,
                "down_steps": 1.0,
                "min_fwd_down_distance": 2.0,
            },
        )
        self.events.track_progress = EventTerm(func=track_command_progress, mode="interval", interval_range_s=(0.0, 0.0))
        self.events.reset_progress = EventTerm(func=reset_command_progress, mode="reset")
        self.scene.terrain.terrain_generator.curriculum = True

        # height scan around the base: critic input and ground reference for the base height reward
        # the URDF importer 3.0 nests the links under Robot/Geometry/ (base -> FR_hip -> FR_thigh ...)
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.0, 0.6]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # disturbances: curriculum from 0 (no pulses, 0.5 m/s kicks) up to 0.5 (pulses up to 30 N,
        # kicks 0.75 m/s and 0.25 rad/s); it rises only while falls stay below 5 %
        self.curriculum.push_force = CurrTerm(
            func=push_curriculum, params={"max_scale": PUSH_SCALE_MAX, "init_scale": PUSH_SCALE_INIT}
        )

        # rewards relative to the ground under the robot
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        # foot clearance above the ground under the foot (height scan), so stair edges are cleared up and down
        self.rewards.foot_clearance.func = foot_clearance_scan
        self.rewards.foot_clearance.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.foot_clearance.params["scanner_cfg"] = SceneEntityCfg("height_scanner")
        # swing target rises with the local step height dh (scan spread around the fitted ground plane):
        # 6 cm on flat ground and slopes, ~7.9 cm on 5 cm stairs, 9 cm (cap) on 8 cm stairs and up
        self.rewards.foot_clearance.params["target_gain"] = 0.55
        self.rewards.foot_clearance.params["target_extra_max"] = 0.03
        # air-time reward x (1 + min(1, dh / 4.5 cm)): 0.25 on flat ground and slopes, up to 0.5 on stairs
        self.rewards.feet_air_time.func = feet_air_time_terrain
        self.rewards.feet_air_time.params["scanner_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.feet_air_time.params["dh_full"] = 0.045
        # toe / shin kicking a riser or block sideways
        self.rewards.feet_stumble = RewTerm(
            func=feet_stumble,
            weight=-0.5,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        # body tilt relative to half the ground slope (fitted to the height scan) instead of the world
        # horizontal: on a 19 deg slope the body pitches ~9.5 deg, so the uphill legs keep room to lift
        self.rewards.flat_orientation_l2 = None
        self.rewards.terrain_orientation = RewTerm(
            func=terrain_orientation_l2,
            weight=-1.5,
            params={"scanner_cfg": SceneEntityCfg("height_scanner"), "alpha": 0.5},
        )
        # thighs, hip housings and the shank box must not hit steps
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_(hip|thigh|shank)"

    def play_mode(self):
        super().play_mode()
        self.curriculum.terrain_levels = None


@configclass
class CheondungRoughAdvancedEnvCfg(CheondungRoughEnvCfg):
    """ADVANCED preset: harder terrain and the full disturbance range; resume from a BASIC checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = CHEONDUNG_TERRAINS_ADVANCED_CFG
        self.scene.terrain.terrain_generator.curriculum = True
        self.curriculum.push_force.params["max_scale"] = PUSH_SCALE_MAX_ADVANCED
