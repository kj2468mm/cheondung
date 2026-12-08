"""Drive a trained Cheondung policy with the keyboard (Isaac Lab 3.0, RSL-RL checkpoint).

Usage (from the IsaacLab folder):
    uv run --extra isaacsim python scripts/cheondung_keyboard.py --task Isaac-Velocity-Flat-Cheondung
        --num_envs 1 --viz kit physics=isaacsim_physx [--checkpoint path/to/model_999.pt]

Keys (hold = move, release = stop):
    Up / Down      forward / backward (vx: forward = speed limit below, backward = min(speed limit, 1.0))
    Left / Right   strafe left / right (vy 0.6 m/s)
    Z / X          turn left / right (yaw rate 1.6 rad/s)
    O / P          speed limit -/+ 0.25 m/s (0.25 .. 1.5, start 1.5; trained forward 1.5 / backward 1.0 on flat
                   and rough tiles, forward 1.0 / backward 0.5 on slopes, stairs and boxes)
    L              reset command to zero
    R              stand the robot up again where it is (upright, current heading, default joint pose)
    V              reset the robot to the start tile

Pushes (velocity kick in the robot heading frame, like the training push event):
    T / G          push forward / backward
    F / H          push left / right
    Y              push in a random direction
    N / M          push magnitude -/+ 0.25 m/s (default 0.5 m/s = training level, max 2.0 m/s)

Ball (1 kg, launched 1.5 m away from a random direction at the base):
    B              throw the ball
    U / I          ball speed -/+ 1 m/s (default 5 m/s, max 15 m/s)

Camera:
    C              move the camera behind the robot (third person, along its current heading);
                   afterwards it keeps following at that offset (it does not turn with the robot)

Simulation speed:
    J / K          slower / faster: x0.25, x0.5, x1, x2, x4, max (start: --rate, default 1)
                   (x2 and above only as fast as the PC can simulate and render; the status line shows the real rate)

Falling does not reset the robot here (base contact termination is off): press R.
There is no automatic reset either (episode time-out set to ~1 day).

Terrain task (Isaac-Velocity-Rough-Cheondung):
    --terrain flat | rough | slope_up | slope_down | stairs_up | stairs_down | boxes   one type only
    --terrain all  the full training map (10 levels x 20 tiles); the robot starts facing +x, so
                   forward = harder levels, left = next terrain type (tiles are 6 x 6 m)
    --level 0..9   start level (default 0)
    --start NAME   start tile type with --terrain all (default flat; the map is laid out with the flat
                   tiles in the middle: rough | slope_up | slope_down | FLAT | stairs_up | stairs_down | boxes)
    e.g. ... --task Isaac-Velocity-Rough-Cheondung --checkpoint latest --terrain all --level 2
The camera then follows the robot, and the status line shows the tile under the robot.

Tilt task (Isaac-Velocity-Tilt-StudentRL-Cheondung, body pose policy; detected from the "tilt" command):
    Up / Down      pitch: head up / head down (14 deg, hold)
    Left / Right   roll: lean left / lean right (20 deg, hold)
    Z / X          yaw: turn the body left / right over the planted feet (21 deg, hold)
    O / P          height -/+ 10 mm (range +-30 mm, stays until changed; L sets it back to 0)
    The command ramps at the phone-controller rates (roll / pitch 0.125 s, yaw / height 0.3 s to full scale).
    Pushes, ball, R / V, camera and speed keys work as above; the training force pulses are off.
    e.g. ... --task Isaac-Velocity-Tilt-StudentRL-Cheondung --checkpoint <run>/model_7300.pt

Emote task (Isaac-Velocity-Emote*-StudentRL-Cheondung; detected from the "emote" command, no automatic emotes):
    Up (hold)      sit: sits down while held and stays seated, stands up again on release
    Z              wave once (from standing)
    X              play bow once (from standing)
    Pushes, ball, R / V, camera and speed keys work as above; the training force pulses are off.
    e.g. ... --task Isaac-Velocity-EmoteSit2-StudentRL-Cheondung --checkpoint <run>/model_6975.pt
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import copy  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args  # noqa: E402
from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

# command magnitudes while a key is held (trained, round 5: vx -0.5..1.0, on flat / rough tiles -1.0..1.5,
# vy +-0.6, wz +-1.6). The vx key gives +-1 and is scaled to the speed limit (backward capped at BACK_MAX).
VX, VY, WZ = 1.0, 0.6, 1.6
FWD_MAX, FWD_STEP, FWD_LIMIT = 1.5, 0.25, 1.5  # speed limit: start, step, highest [m/s]
BACK_MAX = 1.0  # highest backward speed [m/s]
CMD_MIN = (-BACK_MAX, -0.6, -1.6)
CMD_MAX = (FWD_LIMIT, 0.6, 1.6)
# push magnitude [m/s]: training pushes are up to 0.5 m/s in x and y every 10..15 s
PUSH_V, PUSH_STEP, PUSH_MAX = 0.5, 0.25, 2.0
# ball: momentum = mass * speed (1 kg at 5 m/s = 5 N*s, about the training push on an 11 kg robot)
BALL_RADIUS, BALL_MASS = 0.08, 1.0  # [m], [kg]
BALL_SPEED, BALL_SPEED_STEP, BALL_SPEED_MAX = 5.0, 1.0, 15.0  # horizontal launch speed [m/s]
BALL_DIST, BALL_HEIGHT = 1.5, 0.15  # launch distance from the base, launch height above the base [m]
# True: the camera follows robot 0 (mouse view control is overridden). False: free camera.
FOLLOW_CAMERA = False
# third-person view set with C: offset in the robot heading frame [m] (behind, side, up) and look-at point
CHASE_EYE = (-1.3, 0.0, 0.55)
FOLLOW_EYE, FOLLOW_LOOKAT = (1.5, 1.5, 0.8), (0.0, 0.0, 0.0)  # default follow offset (world frame) [m]
CHASE_LOOKAT = (0.4, 0.0, 0.05)
# tilt task: full-scale pose per held key (phone controller m = 1 ranges) [rad], height step and range [m]
TILT_R, TILT_P, TILT_Y = 0.3491, 0.2443, 0.3665  # 20, 14, 21 deg
TILT_H_STEP, TILT_H_MAX = 0.010, 0.030


def _pop_arg(name: str, default):
    """Remove '--name value' from sys.argv (the Isaac Lab parser does not know it) and return the value."""
    if name in sys.argv:
        i = sys.argv.index(name)
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


TERRAIN = _pop_arg("--terrain", None)  # keep only this sub-terrain of the terrain generator
LEVEL = int(_pop_arg("--level", "0"))  # difficulty level (row) to place the robot on
START = _pop_arg("--start", "flat")  # start tile type with --terrain all
RATES = (0.25, 0.5, 1.0, 2.0, 4.0, float("inf"))  # simulation speed steps (inf = no waiting)
RATE0 = float(_pop_arg("--rate", "1.0"))


def _probe_cam_api() -> bool:
    """True if a camera-placement function is available (checked after the app has started)."""
    try:
        from isaaclab.sim import SimulationContext  # noqa: PLC0415

        if hasattr(SimulationContext, "set_camera_view"):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from isaacsim.core.utils.viewports import set_camera_view  # noqa: F401,PLC0415

        return True
    except Exception:  # noqa: BLE001
        return False


def _terrain_names(gen_cfg) -> list[str]:
    """Sub-terrain name per terrain column (same rule as the curriculum generator)."""
    import numpy as np  # noqa: PLC0415

    names = list(gen_cfg.sub_terrains.keys())
    props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=float)
    cum = np.cumsum(props / props.sum())
    return [names[int(np.min(np.where(j / gen_cfg.num_cols + 0.001 < cum)[0]))] for j in range(gen_cfg.num_cols)]


def main():
    args_cli = _parse_args(sys.argv[1:])
    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)

    # the keyboard owns the command: no resampling, no heading control, no standing envs, no pushes
    tilt_mode = getattr(env_cfg.commands, "tilt", None) is not None
    emote_mode = getattr(env_cfg.commands, "emote", None) is not None
    if emote_mode:
        env_cfg.commands.emote.idle_range = (1.0e9, 1.0e9)  # emotes start from the keys only
        for ev in ("impulse_push", "impulse_push_reset"):
            if getattr(env_cfg.events, ev, None) is not None:
                setattr(env_cfg.events, ev, None)
        if getattr(env_cfg.curriculum, "push_force", None) is not None:
            env_cfg.curriculum.push_force = None
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    elif tilt_mode:
        tcmd = env_cfg.commands.tilt
        tcmd.resampling_time_range = (1.0e9, 1.0e9)
        tcmd.rel_zero_envs = 1.0  # targets come from the keyboard only
        for ev in ("impulse_push", "impulse_push_reset"):
            if getattr(env_cfg.events, ev, None) is not None:
                setattr(env_cfg.events, ev, None)
        if getattr(env_cfg.curriculum, "push_force", None) is not None:
            env_cfg.curriculum.push_force = None
        # start upright facing +x (training starts from random stances)
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    else:
        cmd = env_cfg.commands.base_velocity
        cmd.resampling_time_range = (1.0e9, 1.0e9)
        cmd.heading_command = False
        cmd.rel_standing_envs = 0.0
        if hasattr(cmd, "rel_turn_envs"):
            cmd.rel_turn_envs = 0.0
    if getattr(env_cfg.events, "push_robot", None) is not None:
        env_cfg.events.push_robot = None
    # a fall does not reset the robot (the ball would also trigger it); use R
    env_cfg.terminations.base_contact = None
    # no automatic reset after the 20 s training episode length
    env_cfg.episode_length_s = 1.0e5
    # ball to throw at the robot (parked on the ground next to the robot until thrown)
    env_cfg.scene.ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=BALL_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.4, 0.0)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.6, dynamic_friction=0.5, restitution=0.3
            ),
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
                PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=10.0),
            ],
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=BALL_MASS),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -3.0, BALL_RADIUS), rot=(0.0, 0.0, 0.0, 1.0)),
    )
    # start exactly in the default standing pose
    env_cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    # terrain task: one sub-terrain type only, robot placed on a fixed level after the env is built
    gen = getattr(env_cfg.scene.terrain, "terrain_generator", None)
    terrain_mode = TERRAIN is not None and gen is not None and env_cfg.scene.terrain.terrain_type == "generator"
    if TERRAIN is not None and not terrain_mode:
        print(f"[WARN] --terrain ignored: task {args_cli.task} has no terrain generator")
    if terrain_mode:
        if TERRAIN != "all" and TERRAIN not in gen.sub_terrains:
            print(f"[ERROR] unknown terrain '{TERRAIN}', available: all, {list(gen.sub_terrains.keys())}")
            return
        gen = copy.copy(gen)
        if TERRAIN == "all":
            # viewing layout: flat tiles in the middle, so every terrain type is a short walk from the start
            order = ["rough", "slope_up", "slope_down", "flat", "stairs_up", "stairs_down", "boxes"]
            keys = [k for k in order if k in gen.sub_terrains] + [k for k in gen.sub_terrains if k not in order]
            gen.sub_terrains = {k: gen.sub_terrains[k] for k in keys}
        else:
            sub = copy.copy(gen.sub_terrains[TERRAIN])
            sub.proportion = 1.0
            gen.sub_terrains = {TERRAIN: sub}
            gen.num_cols = 2
        gen.curriculum = True
        env_cfg.scene.terrain.terrain_generator = gen
        if getattr(env_cfg.curriculum, "terrain_levels", None) is not None:
            env_cfg.curriculum.terrain_levels = None
        col_names = _terrain_names(gen)
        start_cols = [j for j, nm in enumerate(col_names) if nm == START] if TERRAIN == "all" else []
        start_col = start_cols[len(start_cols) // 2] if start_cols else 0  # middle tile of that type
        # face +x: forward = harder levels (rows), left = next columns (terrain types)
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    # follow camera: moved by this script every step (the tile in terrain mode is far from the world origin);
    # mouse view control is overridden while following
    follow = FOLLOW_CAMERA or terrain_mode
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.eye = (2.0, 2.0, 1.2)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.2)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            print("[ERROR] No checkpoint found.")
            return
        print(f"[INFO] Loading model checkpoint from: {resume_path}")

        if follow and not _probe_cam_api():
            # no camera API: let the viewer follow the robot root instead (C will not work)
            print("[WARN] camera API not found: using the viewer's own follow mode")
            env_cfg.viewer.origin_type = "asset_root"
            env_cfg.viewer.asset_name = "robot"
            env_cfg.viewer.env_index = 0
            env_cfg.viewer.eye = FOLLOW_EYE
            env_cfg.viewer.lookat = FOLLOW_LOOKAT
            follow = False
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        if terrain_mode:
            u = env.unwrapped
            t = u.scene.terrain
            lv = min(max(LEVEL, 0), gen.num_rows - 1)
            t.terrain_levels[:] = lv
            t.terrain_types[:] = start_col
            t.env_origins[:] = t.terrain_origins[lv, start_col]
            u.reset()
            print(f"[INFO] Terrain: {TERRAIN}, level {lv}, start tile {col_names[start_col]}")
            if TERRAIN == "all":
                groups = []
                for j, nm in enumerate(col_names):
                    if not groups or groups[-1][0] != nm:
                        groups.append([nm, j, j])
                    else:
                        groups[-1][2] = j
                print("[INFO] Map: forward (+x) = harder level, left (+y) = tiles " + ", ".join(
                    f"{nm} {a}-{b}" if a != b else f"{nm} {a}" for nm, a, b in groups))
            tile_xy = t.terrain_origins[..., :2].reshape(-1, 2)
            n_cols = t.terrain_origins.shape[1]

        # keyboard (needs the Kit app, i.e. --viz kit)
        from isaaclab.devices.keyboard import Se2Keyboard, Se2KeyboardCfg

        sens = (1.0, 1.0, 1.0) if (tilt_mode or emote_mode) else (VX, VY, WZ)  # tilt / emote: +-1 per axis
        keyboard = Se2Keyboard(
            Se2KeyboardCfg(v_x_sensitivity=sens[0], v_y_sensitivity=sens[1], omega_z_sensitivity=sens[2],
                           sim_device=env.unwrapped.device)
        )
        reset_request = {"flag": False, "full": False}
        keyboard.add_callback("R", lambda: reset_request.__setitem__("flag", True))
        # forward limit: changed from the key callbacks, applied to the vx key in the main loop
        fwd_lim = {"max": FWD_MAX}

        def _fwd_cb(delta):
            def cb():
                fwd_lim["max"] = min(max(fwd_lim["max"] + delta, FWD_STEP), FWD_LIMIT)
                print(f"\n[INFO] Speed limit: forward {fwd_lim['max']:.2f}, backward {min(fwd_lim['max'], BACK_MAX):.2f} m/s")

            return cb

        # tilt: height offset [m], changed with O / P, cleared with L
        tilt_h = {"h": 0.0}

        def _h_cb(delta):
            def cb():
                tilt_h["h"] = min(max(tilt_h["h"] + delta, -TILT_H_MAX), TILT_H_MAX)
                print(f"\n[INFO] Height offset: {tilt_h['h'] * 1000.0:+.0f} mm")

            return cb

        if emote_mode:
            pass  # O / P / L unused
        elif tilt_mode:
            keyboard.add_callback("O", _h_cb(-TILT_H_STEP))
            keyboard.add_callback("P", _h_cb(TILT_H_STEP))
            keyboard.add_callback("L", lambda: tilt_h.__setitem__("h", 0.0))
        else:
            keyboard.add_callback("O", _fwd_cb(-FWD_STEP))
            keyboard.add_callback("P", _fwd_cb(FWD_STEP))
        keyboard.add_callback("V", lambda: reset_request.__setitem__("full", True))
        import math

        import isaaclab.utils.math as math_utils

        # pushes: requested from the key callback, applied in the main loop
        push = {"dir": None, "mag": PUSH_V}

        def _push_cb(direction):
            return lambda: push.__setitem__("dir", direction)

        def _mag_cb(delta):
            def cb():
                push["mag"] = min(max(push["mag"] + delta, PUSH_STEP), PUSH_MAX)
                print(f"\n[INFO] Push magnitude: {push['mag']:.2f} m/s")

            return cb

        for key, direction in (("T", (1.0, 0.0)), ("G", (-1.0, 0.0)), ("F", (0.0, 1.0)), ("H", (0.0, -1.0))):
            keyboard.add_callback(key, _push_cb(direction))
        keyboard.add_callback("Y", _push_cb("random"))
        keyboard.add_callback("N", _mag_cb(-PUSH_STEP))
        keyboard.add_callback("M", _mag_cb(PUSH_STEP))

        # ball throw: requested from the key callback, applied in the main loop
        throw = {"go": False, "speed": BALL_SPEED}

        def _speed_cb(delta):
            def cb():
                throw["speed"] = min(max(throw["speed"] + delta, BALL_SPEED_STEP), BALL_SPEED_MAX)
                print(f"\n[INFO] Ball speed: {throw['speed']:.1f} m/s ({BALL_MASS * throw['speed']:.1f} N*s)")

            return cb

        keyboard.add_callback("B", lambda: throw.__setitem__("go", True))
        keyboard.add_callback("U", _speed_cb(-BALL_SPEED_STEP))
        keyboard.add_callback("I", _speed_cb(BALL_SPEED_STEP))

        # camera: requested from the key callback, applied in the main loop
        cam_req = {"go": False}
        keyboard.add_callback("C", lambda: cam_req.__setitem__("go", True))
        # camera offset from the robot base [m] while following (world frame)
        cam = {"eye": FOLLOW_EYE, "look": FOLLOW_LOOKAT, "set": None}

        def _find_cam_setter():
            sim = getattr(env.unwrapped, "sim", None)
            if sim is not None and hasattr(sim, "set_camera_view"):
                return lambda e, t: sim.set_camera_view(eye=list(e), target=list(t)), "sim.set_camera_view"
            try:
                from isaacsim.core.utils.viewports import set_camera_view  # noqa: PLC0415

                return lambda e, t: set_camera_view(eye=list(e), target=list(t)), "isaacsim set_camera_view"
            except Exception:  # noqa: BLE001
                return None, "none"

        cam["set"], how = _find_cam_setter()
        print(f"[INFO] Camera control: {how}")

        def _place_cam(eye, look):
            if cam["set"] is None:
                return
            try:
                cam["set"](eye, look)
            except Exception as e:  # noqa: BLE001
                print(f"\n[WARN] camera move failed, camera control disabled: {e}")
                cam["set"] = None

        def _follow_cam():
            r = term.robot.data.root_pos_w.torch[0].cpu().tolist()
            _place_cam(tuple(a + b for a, b in zip(cam["eye"], r)), tuple(a + b for a, b in zip(cam["look"], r)))

        def _chase_view():
            """Place the camera behind the robot along its heading (offset kept fixed afterwards)."""
            robot = term.robot
            root = robot.data.root_pos_w.torch[0]
            fwd = math_utils.quat_apply(
                robot.data.root_quat_w.torch[0:1], torch.tensor([[1.0, 0.0, 0.0]], device=root.device)
            )[0]
            yaw = math.atan2(fwd[1].item(), fwd[0].item())
            cy, sy = math.cos(yaw), math.sin(yaw)

            def rot(p):
                return (cy * p[0] - sy * p[1], sy * p[0] + cy * p[1], p[2])

            cam["eye"], cam["look"] = rot(CHASE_EYE), rot(CHASE_LOOKAT)
            _follow_cam()  # without follow mode the camera stays at this spot
            print("\n[INFO] Camera behind the robot")

        u_env = env.unwrapped
        start_origin = u_env.scene.env_origins[0].clone()

        def _reset_to(origin, pose_range):
            """Reset env 0 with a temporary env origin and reset_base pose range (both restored afterwards)."""
            origins = u_env.scene.terrain.env_origins if u_env.scene.terrain is not None else u_env.scene.env_origins
            cfg = u_env.event_manager.get_term_cfg("reset_base")
            saved = copy.deepcopy(cfg.params["pose_range"])
            cfg.params["pose_range"] = pose_range
            u_env.event_manager.set_term_cfg("reset_base", cfg)
            origins[0] = origin
            u_env.reset()
            cfg.params["pose_range"] = saved
            u_env.event_manager.set_term_cfg("reset_base", cfg)

        def _recover_in_place():
            """Upright, current heading, default joints, at the current xy on top of the ground below."""
            robot = term.robot
            p = robot.data.root_pos_w.torch[0]
            fwd = math_utils.quat_apply(
                robot.data.root_quat_w.torch[0:1], torch.tensor([[1.0, 0.0, 0.0]], device=p.device)
            )[0]
            yaw = math.atan2(fwd[1].item(), fwd[0].item())
            origin = u_env.scene.env_origins[0].clone()
            origin[0], origin[1] = p[0], p[1]
            scanner = u_env.scene.sensors.get("height_scanner")
            if scanner is not None:
                h = scanner.data.ray_hits_w.torch[0]
                near = (torch.linalg.norm(h[:, :2] - p[:2], dim=1) < 0.3) & torch.isfinite(h[:, 2])
                if bool(near.any()):
                    origin[2] = h[near, 2].max()  # highest ground within 0.3 m (never spawn inside a step)
            _reset_to(origin, {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (yaw, yaw)})
            print("\n[INFO] Stood up in place")
        ball = env.unwrapped.scene["ball"]

        print(keyboard)
        print("\tStand up in place: R, back to the start: V")
        print("\tCamera behind the robot: C")
        print("\tSimulation speed slower / faster: J / K")

        # simulation speed: index into RATES, changed from the key callbacks
        rate = {"i": min(range(len(RATES)), key=lambda i: abs(RATES[i] - RATE0) if RATE0 != float("inf") else -i)}

        def _rate_cb(delta):
            def cb():
                rate["i"] = min(max(rate["i"] + delta, 0), len(RATES) - 1)
                r = RATES[rate["i"]]
                print(f"\n[INFO] Simulation speed: {'max' if r == float('inf') else f'x{r:g}'}")

            return cb

        keyboard.add_callback("J", _rate_cb(-1))
        keyboard.add_callback("K", _rate_cb(1))
        rate_steps, rate_t = 0, time.time()
        real_rate = 1.0
        print(f"\tThrow ball: B, ball speed -/+: U / I (now {BALL_SPEED:.1f} m/s, {BALL_MASS:.1f} kg)")
        print("\tPush forward / backward: T / G, left / right: F / H, random: Y")
        print(f"\tPush magnitude -/+: N / M (now {PUSH_V:.2f} m/s)")
        if emote_mode:
            print("\tEmote: sit = hold Up (release = stand up), wave = Z, play bow = X")
        elif tilt_mode:
            print("\tTilt: pitch Up / Down, roll Left / Right, yaw Z / X, height -/+ O / P, height 0: L")
        else:
            print(f"\tSpeed limit -/+: O / P (now {FWD_MAX:.2f} m/s; flat / rough: fwd 1.5 back 1.0, elsewhere fwd 1.0 back 0.5)")

        term = env.unwrapped.command_manager.get_term(
            "tilt" if tilt_mode else ("emote" if emote_mode else "base_velocity"))
        if emote_mode:
            from isaaclab_tasks.core.velocity.config.cheondung import emote_mdp as em  # noqa: PLC0415

            all_ids = torch.arange(env.unwrapped.num_envs, device=env.unwrapped.device)
            ekeys = {"wave": False, "bow": False}
            emote_names = {-1: "stand", em.WAVE: "wave", em.BOW: "bow", em.SIT: "sit"}

            def _start_emote(mode_id):
                term.mode[:] = mode_id
                term.t[:] = 0.0
                term.hold_len[:] = 1.0e9  # sit: released only by the key
                term.hold[:] = 1.0 if mode_id == em.SIT else 0.0
                term._anchor(all_ids)
        cmd_min = torch.tensor(CMD_MIN, device=env.unwrapped.device)
        cmd_max = torch.tensor(CMD_MAX, device=env.unwrapped.device)
        dt = env.unwrapped.step_dt
        obs = env.get_observations()
        last_print = 0.0
        print("[INFO] Keyboard playback is running, press Ctrl+C in this window to exit...")
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                t0 = time.time()
                with torch.inference_mode():
                    if reset_request["flag"]:
                        reset_request["flag"] = False
                        _recover_in_place()
                        obs = env.get_observations()
                    if reset_request["full"]:
                        reset_request["full"] = False
                        cfg_pr = u_env.event_manager.get_term_cfg("reset_base").params["pose_range"]
                        _reset_to(start_origin, copy.deepcopy(cfg_pr))
                        obs = env.get_observations()
                    if push["dir"] is not None:
                        robot = term.robot
                        dev = env.unwrapped.device
                        n = env.unwrapped.num_envs
                        if push["dir"] == "random":
                            ang = 2.0 * math.pi * torch.rand(n, device=dev)
                            d = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=1)
                        else:
                            d = torch.tensor([push["dir"][0], push["dir"][1], 0.0], device=dev).repeat(n, 1)
                        vel = robot.data.root_vel_w.torch.clone()
                        vel[:, :3] += push["mag"] * math_utils.quat_apply_yaw(robot.data.root_quat_w.torch, d)
                        robot.write_root_velocity_to_sim_index(
                            root_velocity=vel, env_ids=torch.arange(n, device=dev)
                        )
                        print(f"\n[INFO] Push {push['dir']} at {push['mag']:.2f} m/s")
                        push["dir"] = None
                    if cam_req["go"]:
                        cam_req["go"] = False
                        _chase_view()
                    if throw["go"]:
                        throw["go"] = False
                        dev = env.unwrapped.device
                        n = env.unwrapped.num_envs
                        target = term.robot.data.root_pos_w.torch.clone()
                        ang = 2.0 * math.pi * torch.rand(n, device=dev)
                        start = target.clone()
                        start[:, 0] += BALL_DIST * torch.cos(ang)
                        start[:, 1] += BALL_DIST * torch.sin(ang)
                        start[:, 2] += BALL_HEIGHT
                        # ballistic shot that reaches the base center with the chosen horizontal speed
                        d = target - start
                        t = torch.linalg.norm(d[:, :2], dim=1) / throw["speed"]
                        ball_vel = torch.zeros(n, 6, device=dev)
                        ball_vel[:, :2] = d[:, :2] / t.unsqueeze(1)
                        ball_vel[:, 2] = (d[:, 2] + 0.5 * 9.81 * t * t) / t
                        quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).repeat(n, 1)  # (x, y, z, w)
                        ids = torch.arange(n, device=dev)
                        ball.write_root_pose_to_sim_index(root_pose=torch.cat([start, quat], dim=1), env_ids=ids)
                        ball.write_root_velocity_to_sim_index(root_velocity=ball_vel, env_ids=ids)
                        print(f"\n[INFO] Ball thrown at {throw['speed']:.1f} m/s")
                    c = keyboard.advance().clone()
                    if emote_mode:
                        k = torch.clamp(c, -1.0, 1.0)
                        idle = int(term.mode[0]) < 0
                        if float(k[0]) > 0.5:  # Up held: sit down / stay seated
                            if idle:
                                _start_emote(em.SIT)
                            elif int(term.mode[0]) == em.SIT:
                                term.hold[:] = 1.0
                        elif int(term.mode[0]) == em.SIT:
                            term.hold[:] = 0.0  # released: stand up (the term ends the sit at phase 0)
                        for name, on, mid in (("wave", float(k[2]) > 0.5, em.WAVE), ("bow", float(k[2]) < -0.5, em.BOW)):
                            if on and not ekeys[name] and int(term.mode[0]) < 0:
                                _start_emote(mid)
                            ekeys[name] = on
                    elif tilt_mode:
                        # Up = head up (negative pitch), Left = lean left (negative roll), Z = yaw left
                        k = torch.clamp(c, -1.0, 1.0)
                        tgt = torch.stack((-k[1] * TILT_R, -k[0] * TILT_P, k[2] * TILT_Y,
                                           torch.tensor(tilt_h["h"], device=c.device)))
                        term.target[:] = tgt  # the command term ramps toward it at the controller rates
                    else:
                        c[0] = c[0] * (fwd_lim["max"] if float(c[0]) > 0.0 else min(fwd_lim["max"], BACK_MAX))
                        c = torch.max(torch.min(c, cmd_max), cmd_min)
                        # the new command enters the observation computed by this step (one step of lag)
                        term.vel_command_b[:] = c
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                    if follow:
                        _follow_cam()
                rate_steps += 1
                if t0 - last_print > 0.5:
                    now = time.time()
                    real_rate = rate_steps * dt / max(now - rate_t, 1.0e-6)
                    rate_steps, rate_t = 0, now
                    v = term.robot.data.root_lin_vel_b.torch[0]
                    w = term.robot.data.root_ang_vel_b.torch[0, 2]
                    tile = ""
                    if terrain_mode:
                        k = int(torch.argmin(torch.linalg.norm(tile_xy - term.robot.data.root_pos_w.torch[0, :2], dim=1)))
                        tile = f"  |  tile {col_names[k % n_cols]} L{k // n_cols}   "
                    if emote_mode:
                        jp = term.robot.data.joint_pos.torch[0:1, term._jids]
                        eq = math.degrees(float(torch.sqrt(term.joint_error(jp))[0]))
                        print(
                            f"emote {emote_names.get(int(term.mode[0]), '?'):5s} phase {float(term.cmd[0, 3]):4.2f} "
                            f"hold {int(term.hold[0])}  |  err joints {eq:5.1f} deg "
                            f"ori {math.degrees(float(term.ori_error()[0])):5.1f} deg "
                            f"h {float(term.height_error()[0]) * 1000.0:+5.0f} mm  |  speed x{real_rate:.2f}   ",
                            end="\r",
                        )
                    elif tilt_mode:
                        cm = term.command[0]
                        print(
                            f"cmd roll {math.degrees(cm[0]):+5.1f} pitch {math.degrees(cm[1]):+5.1f} "
                            f"yaw {math.degrees(cm[2]):+5.1f} deg h {cm[3] * 1000.0:+4.0f} mm  |  "
                            f"err tilt {math.degrees(term.tilt_error()[0]):4.1f} yaw {math.degrees(term.yaw_error()[0]):+5.1f} deg "
                            f"h {term.height_error()[0] * 1000.0:+4.0f} mm  |  speed x{real_rate:.2f}   ",
                            end="\r",
                        )
                    else:
                        print(
                            f"cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}  |  "
                            f"actual vx {v[0]:+.2f} vy {v[1]:+.2f} wz {w:+.2f}{tile}  |  speed x{real_rate:.2f}   ",
                            end="\r",
                        )
                    last_print = t0
                r = RATES[rate["i"]]
                if r != float("inf"):
                    sleep = dt / r - (time.time() - t0)
                    if sleep > 0:
                        time.sleep(sleep)


if __name__ == "__main__":
    main()
