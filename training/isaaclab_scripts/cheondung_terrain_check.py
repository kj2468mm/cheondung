"""Stage-0 check of the Cheondung terrain task before a long training run.

Builds Isaac-Velocity-Rough-Cheondung with robots spread over ALL difficulty levels, holds the default
standing pose (or small random actions with --random) and prints what matters:
  * observation sizes (policy 225 = 5 x 45 with history, critic 125 = 48 + 77 height scan)
  * robots per terrain type and level
  * every 2 s, per terrain type: share of fallen robots, share with hip/thigh/shank contact,
    base height above the scanned ground (standing pose: about 0.245 m)
No disturbances, no terrain curriculum, falls do not reset (time-out resets every 20 s still happen).

Usage (from the IsaacLab folder):
    uv run --extra isaacsim python scripts/cheondung_terrain_check.py --task Isaac-Velocity-Rough-Cheondung
        --num_envs 200 --viz kit physics=isaacsim_physx [--random]
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env  # noqa: E402

RANDOM = "--random" in sys.argv
if RANDOM:
    sys.argv.remove("--random")
RANDOM_STD = 0.5  # action noise (action scale 0.25 -> about 0.125 rad joint target noise)
PRINT_EVERY = 2.0  # [s]
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "terrain_check_log.txt")


def log(*args, **kwargs):
    """Print and append the same line to terrain_check_log.txt next to this script."""
    print(*args, **kwargs)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        print(*args, file=f, **{k: v for k, v in kwargs.items() if k != "end"})


def _terrain_names(gen_cfg) -> list[str]:
    """Sub-terrain name per terrain column (same rule as the curriculum generator)."""
    names = list(gen_cfg.sub_terrains.keys())
    props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=float)
    cum = np.cumsum(props / props.sum())
    return [names[int(np.min(np.where(j / gen_cfg.num_cols + 0.001 < cum)[0]))] for j in range(gen_cfg.num_cols)]


def main():
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(f"cheondung_terrain_check {time.strftime('%Y-%m-%d %H:%M:%S')}  args {sys.argv[1:]}\n")
        f.write(f"CHEONDUNG_TERRAIN_URDF = {os.environ.get('CHEONDUNG_TERRAIN_URDF', '(not set)')}\n")
    args_cli = _parse_args(sys.argv[1:])
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

    # robots on every difficulty level, fixed in place
    env_cfg.scene.terrain.max_init_terrain_level = None
    env_cfg.curriculum.terrain_levels = None
    if getattr(env_cfg.curriculum, "push_force", None) is not None:
        env_cfg.curriculum.push_force = None
    # no disturbances, upright start in the default pose, no reset on falls
    for name in ("impulse_push", "impulse_push_reset", "push_robot"):
        if getattr(env_cfg.events, name, None) is not None:
            setattr(env_cfg.events, name, None)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-3.14, 3.14)}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    env_cfg.terminations.base_contact = None
    # report contact forces from the ground separately (net force = ground + everything else)
    env_cfg.scene.contact_forces.filter_prim_paths_expr = ["/World/ground"]
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.eye = (8.0, 8.0, 6.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.0)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        apply_env_overrides(args_cli, env_cfg)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        u = env.unwrapped
        obs, _ = u.reset()

        log("\n================ CHEONDUNG TERRAIN CHECK ================")
        for k, v in obs.items():
            log(f"[obs] {k:8s} shape {tuple(v.shape)}")
        log("[obs] expected: policy (N, 225), critic (N, 125)")

        terrain = u.scene.terrain
        col_names = _terrain_names(env_cfg.scene.terrain.terrain_generator)
        types = terrain.terrain_types.cpu().numpy()
        levels = terrain.terrain_levels.cpu().numpy()
        env_names = np.array([col_names[t] for t in types])
        kinds = list(dict.fromkeys(col_names))
        for kd in kinds:
            sel = env_names == kd
            log(f"[terrain] {kd:12s} robots {sel.sum():4d}  levels {np.bincount(levels[sel], minlength=10).tolist()}")

        robot = u.scene["robot"]
        contact = u.scene.sensors["contact_forces"]
        scanner = u.scene.sensors["height_scanner"]
        bad_ids, bad_names = contact.find_bodies(".*_(hip|thigh|shank)")
        part_ids = {k: contact.find_bodies(f".*_{k}")[0] for k in ("hip", "thigh", "shank")}
        log(f"[contact] undesired-contact bodies: {bad_names}")
        # self-collision flag as it ended up on the articulation root of env 0
        from pxr import Usd, UsdPhysics  # noqa: PLC0415

        import isaaclab.sim as sim_utils  # noqa: PLC0415

        stage = sim_utils.get_current_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                attr = prim.GetAttribute("physxArticulation:enabledSelfCollisions")
                val = attr.Get() if attr and attr.IsValid() else "not authored (PhysX default: True)"
                log(f"[selfcoll] articulation root {prim.GetPath()}  physxArticulation:enabledSelfCollisions = {val}")
                log(f"[selfcoll] applied schemas: {list(prim.GetAppliedSchemas())}")
        log(f"[actions] {'random, std %.2f' % RANDOM_STD if RANDOM else 'zero (default standing pose)'}")
        log("=========================================================\n")

        n_act = u.action_manager.total_action_dim
        dt = u.step_dt
        last = time.time()
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                t0 = time.time()
                with torch.inference_mode():
                    act = torch.zeros(u.num_envs, n_act, device=u.device)
                    if RANDOM:
                        act += RANDOM_STD * torch.randn_like(act)
                    u.step(act)
                    if t0 - last > PRINT_EVERY:
                        last = t0
                        fallen = (robot.data.projected_gravity_b.torch[:, 2] > -0.5).cpu().numpy()
                        f = contact.data.net_forces_w.torch[:, bad_ids]
                        bad = (torch.linalg.norm(f, dim=-1).max(dim=1).values > 1.0).cpu().numpy()
                        hits = scanner.data.ray_hits_w.torch[..., 2]
                        hits = torch.where(torch.isfinite(hits), hits, torch.nan)
                        h = (robot.data.root_pos_w.torch[:, 2] - torch.nanmean(hits, dim=1)).cpu().numpy()
                        log(f"--- t = {u.episode_length_buf[0].item() * dt:5.1f} s")
                        nf = torch.linalg.norm(contact.data.net_forces_w.torch, dim=-1)
                        parts = {k: (nf[:, ids].max(dim=1).values > 1.0).float().mean().item() * 100 for k, ids in part_ids.items()}
                        p10, p50, p90 = np.nanpercentile(h, [10, 50, 90])
                        log(
                            f"  [all] base height p10/p50/p90 {p10:.3f}/{p50:.3f}/{p90:.3f} m   "
                            f"contact hip {parts['hip']:.1f} %  thigh {parts['thigh']:.1f} %  shank {parts['shank']:.1f} %"
                        )
                        # partner check for thigh contacts: ground share and force direction
                        th_ids = part_ids["thigh"]
                        fm_proxy = contact.data.force_matrix_w
                        if fm_proxy is None:
                            log("  [thigh contacts] force matrix unavailable (ground filter not resolved)")
                            continue_check = False
                        else:
                            continue_check = True
                        fm = fm_proxy.torch.sum(dim=2, keepdim=True) if continue_check else None  # (N, B, 1, 3)
                        f_net = contact.data.net_forces_w.torch[:, th_ids]  # (N, 4, 3)
                        f_gnd = fm[:, th_ids, 0] if continue_check else torch.zeros_like(f_net)
                        n_net = torch.linalg.norm(f_net, dim=-1)
                        n_gnd = torch.linalg.norm(f_gnd, dim=-1)
                        hit = n_net > 1.0
                        if continue_check and bool(hit.any()):
                            gshare = (n_gnd[hit] / n_net[hit]).mean().item() * 100
                            vert = (f_net[hit][:, 2].abs() / n_net[hit]).mean().item()
                            log(
                                f"  [thigh contacts] {int(hit.sum())} bodies, mean |F| {n_net[hit].mean().item():.1f} N, "
                                f"from ground {gshare:.0f} %, vertical part {vert:.2f}"
                            )
                            e, b_ = [int(x) for x in hit.nonzero()[0]]
                            names = [contact.body_names[i] for i in th_ids]
                            th_z = robot.data.body_pos_w.torch[e, robot.find_bodies(names[b_])[0][0], 2].item()
                            log(
                                f"  [example] env {e} {names[b_]} F_net {f_net[e, b_].cpu().numpy().round(1)} "
                                f"F_ground {f_gnd[e, b_].cpu().numpy().round(1)} thigh origin z {th_z:.3f} "
                                f"base z {robot.data.root_pos_w.torch[e, 2].item():.3f} base height {h[e]:.3f}"
                            )
                        low = h < 0.17
                        if low.any():
                            log(
                                f"  [base < 0.17 m] {low.mean() * 100:.1f} % of robots, "
                                f"of these with hip/thigh/shank contact {bad[low].mean() * 100:.1f} %"
                            )
                        for kd in kinds:
                            sel = env_names == kd
                            if sel.any():
                                log(
                                    f"  {kd:12s} fallen {fallen[sel].mean() * 100:5.1f} %   "
                                    f"hip/thigh/shank contact {bad[sel].mean() * 100:5.1f} %   "
                                    f"base height {np.nanmean(h[sel]):.3f} m"
                                )
                sleep = dt - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)


if __name__ == "__main__":
    main()
