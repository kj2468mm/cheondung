"""Depth1: train a depth-image encoder (CNN + GRU) that predicts the teacher's fine height scan.

The camera-stage teacher (proprioceptive history + 345-point height scan) keeps walking; the encoder gets the two
ray-cast depth images (D415, D405; 80 x 46, 20 Hz) and is trained by supervised regression on the true (noise-free)
scan. A growing share of the robots walks on the encoder's own, delayed prediction instead of the true scan
(DAgger), so the encoder sees the states its errors lead to.

Sim-to-real model of the images (applied before the encoder, same preprocessing as the Jetson pipeline: clip to
the far range, divide by it; invalid -> far):
  * range noise: sigma = NOISE_REL x distance (D415 additionally x distance / 1 m)
  * invalid pixels: per-env rate 0..INVALID_MAX, random rectangles (blobs), D415 closer than its minimum range
  * dropped frames (the previous frame is repeated)
  * latency: the prediction reaches the actor DELAY steps (50 Hz) after the capture, per env, redrawn at reset
A second channel carries the validity mask (1 = valid pixel).

Capture schedule: all envs capture on the same policy steps, 20 Hz on average (steps 0, 3, 5, 8, 10, ...); the
GRU advances once per capture, as it will on the Jetson.

Usage (from the IsaacLab folder, nothing else on the GPU):
    uv run --extra isaacsim python scripts/cheondung_depth_distill.py --task Isaac-Velocity-Rough-Depth1-Cheondung
        --num_envs 512 --viz none --checkpoint <teacher model_N.pt> physics=isaacsim_physx
        [--iters 1000] [--rollout 25] [--lr 3e-4] [--beta_iters 300] [--resume <encoder.pt>] [--tag depth1]
Output: logs/rsl_rl/cheondung_depth1/<time>_<tag>/encoder_<it>.pt and one log line per iteration
(scan RMSE in cm: all points / points of the hole and edge class, action error of the teacher on the prediction,
falls per robot-second for robots walking on the prediction and on the true scan).
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402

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


def _pop_arg(name: str, default: str) -> str:
    """Remove '--name value' from sys.argv (the Isaac Lab parser does not know it) and return the value."""
    if name in sys.argv:
        i = sys.argv.index(name)
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


CAMS = ("depth_d415", "depth_d405")
FAR = {"depth_d415": 3.0, "depth_d405": 1.0}  # [m] clip range (DEPTH_CAM_MAX)
NEAR = {"depth_d415": 0.32, "depth_d405": 0.07}  # [m] closer than this = invalid
NOISE_REL = 0.01
INVALID_MAX = 0.10
BLOBS = 3  # random invalid rectangles per image (each with probability 0.5)
DROP_P = 0.02
DELAY_STEPS = (3, 7)  # 60..140 ms at 50 Hz
SCAN_GROUP = "scan_actor"
SCAN_CLIP = 1.0
HIDDEN = 256
LATENT = 128


class DepthScanEncoder(nn.Module):
    """Two small CNNs (one per camera, 2 x 46 x 80 in) -> GRU -> height scan."""

    def __init__(self, scan_dim: int, hidden: int = HIDDEN, latent: int = LATENT):
        super().__init__()

        def cnn():
            return nn.Sequential(
                nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(64 * 3 * 5, latent), nn.ELU(),
            )

        self.cnns = nn.ModuleList([cnn() for _ in CAMS])
        self.gru = nn.GRU(latent * len(CAMS), hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 256), nn.ELU(), nn.Linear(256, scan_dim))

    def forward(self, imgs: list[torch.Tensor], h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([c(x) for c, x in zip(self.cnns, imgs)], dim=-1)
        out, h = self.gru(z.unsqueeze(0), h)
        return self.head(out.squeeze(0)), h


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def true_scan(scanner) -> torch.Tensor:
    """Noise-free fine height scan, same formula as mdp.height_scan (sensor height - hit height - 0.5 m)."""
    z = _t(scanner.data.pos_w)[:, 2].unsqueeze(1) - _t(scanner.data.ray_hits_w)[..., 2] - 0.5
    return torch.nan_to_num(z, nan=SCAN_CLIP, posinf=SCAN_CLIP, neginf=-SCAN_CLIP).clamp(-SCAN_CLIP, SCAN_CLIP)


class DepthFrames:
    """Reads both cameras and applies the error model; call -> (N, 2, H, W) per camera: depth / far, validity."""

    def __init__(self, u):
        self.cams = [u.scene.sensors[c] for c in CAMS]
        self.n, self.dev = u.num_envs, u.device
        self.inv_rate = torch.rand(self.n, device=self.dev) * INVALID_MAX
        self.prev_img = [None for _ in CAMS]

    def resample(self, ids: torch.Tensor):
        self.inv_rate[ids] = torch.rand(len(ids), device=self.dev) * INVALID_MAX

    def __call__(self) -> list[torch.Tensor]:
        n, dev = self.n, self.dev
        out = []
        for i, (name, cam) in enumerate(zip(CAMS, self.cams)):
            d = _t(cam.data.output["distance_to_image_plane"]).clone()
            if d.dim() == 4:
                d = d[..., 0]
            far = FAR[name]
            d = torch.nan_to_num(d, nan=far, posinf=far, neginf=far)
            noise = NOISE_REL * d * (d if name == "depth_d415" else 1.0)
            d = d + torch.randn_like(d) * noise
            invalid = (d >= far) | (d < NEAR[name]) | (torch.rand_like(d) < self.inv_rate[:, None, None])
            h, w = d.shape[1:]
            for _ in range(BLOBS):
                on = torch.rand(n, device=dev) < 0.5
                y0 = torch.randint(0, h, (n,), device=dev)
                x0 = torch.randint(0, w, (n,), device=dev)
                hh = torch.randint(2, 12, (n,), device=dev)
                ww = torch.randint(2, 20, (n,), device=dev)
                yy = torch.arange(h, device=dev)[None, :, None]
                xx = torch.arange(w, device=dev)[None, None, :]
                blob = (yy >= y0[:, None, None]) & (yy < (y0 + hh)[:, None, None])
                blob = blob & (xx >= x0[:, None, None]) & (xx < (x0 + ww)[:, None, None])
                invalid = invalid | (blob & on[:, None, None])
            d = torch.where(invalid, torch.full_like(d, far), d).clamp(0.0, far) / far
            img = torch.stack([d, (~invalid).float()], dim=1)
            if self.prev_img[i] is not None:
                drop = torch.rand(n, device=dev) < DROP_P
                img = torch.where(drop[:, None, None, None], self.prev_img[i], img)
            self.prev_img[i] = img
            out.append(img)
        return out


def capture_step(step: int) -> bool:
    """Global 20 Hz capture schedule on the 50 Hz policy steps (0, 3, 5, 8, 10, ...)."""
    return step == 0 or int(step * 0.4) != int((step - 1) * 0.4)


class ScanPredictor:
    """Inference wrapper for evals: depth images -> encoder -> delayed scan prediction, one call per policy step."""

    def __init__(self, u, path: str, delay_steps: tuple[int, int] = DELAY_STEPS):
        ck = torch.load(path, map_location=u.device, weights_only=False)
        self.enc = DepthScanEncoder(ck["scan_dim"], ck["hidden"], ck["latent"]).to(u.device)
        self.enc.load_state_dict(ck["encoder"])
        self.enc.eval()
        self.iteration = ck["iteration"]
        self.frames = DepthFrames(u)
        self.scanner = u.scene.sensors["fine_scanner"]
        n, dev = u.num_envs, u.device
        self.n, self.dev = n, dev
        self.h = torch.zeros(1, n, ck["hidden"], device=dev)
        self.delay = torch.randint(delay_steps[0], delay_steps[1] + 1, (n,), device=dev)
        self.buf = true_scan(self.scanner)[:, None, :].repeat(1, delay_steps[1] + 1, 1)
        self.step = 0
        self.fresh = None  # newest prediction (no delay) and the true scan of the same capture
        self.fresh_true = None

    @torch.no_grad()
    def __call__(self) -> torch.Tensor:
        """Advance one policy step; returns the scan the actor would get now (delayed prediction)."""
        if capture_step(self.step):
            pred, self.h = self.enc(self.frames(), self.h)
            self.fresh = pred.clamp(-SCAN_CLIP, SCAN_CLIP)
            self.fresh_true = true_scan(self.scanner)
            cur, self.is_capture = self.fresh, True
        else:
            cur, self.is_capture = self.buf[:, 0], False
        self.buf = torch.cat([cur[:, None, :], self.buf[:, :-1]], dim=1)
        self.step += 1
        return self.buf[torch.arange(self.n, device=self.dev), self.delay]


def main():
    args_cli = _parse_args(sys.argv[1:])
    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        teacher_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if teacher_path is None:
            print("[ERROR] No teacher checkpoint found.")
            return
        out_dir = os.path.abspath(
            os.path.join("logs", "rsl_rl", "cheondung_depth1", time.strftime("%Y-%m-%d_%H-%M-%S") + "_" + TAG)
        )
        os.makedirs(out_dir, exist_ok=True)
        log_path = os.path.join(out_dir, "train_log.txt")

        def log(line: str):
            print(line, flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

        log(f"cheondung_depth_distill {time.strftime('%Y-%m-%d %H:%M:%S')} args {sys.argv[1:]}")
        log(f"teacher {teacher_path}")

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(teacher_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        dev, n = u.device, u.num_envs
        scanner = u.scene.sensors["fine_scanner"]

        frames = DepthFrames(u)

        with torch.no_grad():
            obs = env.get_observations()
            scan_dim = obs[SCAN_GROUP].shape[1]
        enc = DepthScanEncoder(scan_dim).to(dev)
        opt = torch.optim.Adam(enc.parameters(), lr=LR)
        it0 = 0
        if RESUME:
            ck = torch.load(RESUME, map_location=dev, weights_only=False)
            enc.load_state_dict(ck["encoder"])
            opt.load_state_dict(ck["optimizer"])
            it0 = ck["iteration"] + 1
            log(f"resumed {RESUME} at iteration {it0}")
        n_par = sum(p.numel() for p in enc.parameters())
        log(f"envs {n}, scan {scan_dim}, encoder parameters {n_par}, rollout {ROLLOUT}, lr {LR}")

        h = torch.zeros(1, n, HIDDEN, device=dev)
        d_max = DELAY_STEPS[1] + 1
        delay = torch.randint(DELAY_STEPS[0], DELAY_STEPS[1] + 1, (n,), device=dev)
        with torch.no_grad():
            pred_buf = true_scan(scanner)[:, None, :].repeat(1, d_max, 1)  # [:, k] = prediction made k steps ago
        on_pred = torch.zeros(n, dtype=torch.bool, device=dev)
        step = 0
        terrain = u.scene.terrain

        for it in range(it0, it0 + ITERS):
            t_start = time.time()
            beta = BETA_MAX * min(1.0, (it + 1) / max(1, BETA_ITERS))
            preds, targets = [], []
            h = h.detach()
            act_err_sum, act_err_n = 0.0, 0
            falls = torch.zeros(2, device=dev)
            alive = torch.zeros(2, device=dev)
            for _ in range(ROLLOUT):
                capture = capture_step(step)
                if capture:
                    with torch.no_grad():
                        imgs = frames()
                        target = true_scan(scanner)
                        if DUMP and step == 50:
                            import numpy as np

                            np.savez(DUMP, d415=imgs[0][:16].cpu().numpy(), d405=imgs[1][:16].cpu().numpy(),
                                     scan=target[:16].cpu().numpy())
                    pred, h = enc(imgs, h)
                    preds.append(pred)
                    targets.append(target)
                    cur = pred.detach().clamp(-SCAN_CLIP, SCAN_CLIP)
                else:
                    cur = pred_buf[:, 0]
                with torch.no_grad():
                    pred_buf = torch.cat([cur[:, None, :], pred_buf[:, :-1]], dim=1)
                    used = pred_buf[torch.arange(n, device=dev), delay]
                    obs_in = obs.clone()
                    obs_in[SCAN_GROUP] = torch.where(on_pred[:, None], used, obs[SCAN_GROUP])
                    act = policy(obs_in)
                    if step % 5 == 0:
                        obs_p = obs.clone()
                        obs_p[SCAN_GROUP] = used
                        act_err_sum += (policy(obs_p) - policy(obs)).abs().mean().item()
                        act_err_n += 1
                    obs, _, dones, extras = env.step(act)
                    dones = dones.bool()
                    t_out = extras.get("time_outs", torch.zeros_like(dones)).bool()
                    fell = dones & ~t_out
                    for k, m in enumerate((on_pred, ~on_pred)):
                        falls[k] += (fell & m).sum()
                        alive[k] += m.sum()
                    if dones.any():
                        ids = dones.nonzero(as_tuple=False).squeeze(-1)
                        on_pred[ids] = torch.rand(len(ids), device=dev) < beta
                        delay[ids] = torch.randint(DELAY_STEPS[0], DELAY_STEPS[1] + 1, (len(ids),), device=dev)
                        frames.resample(ids)
                        pred_buf[ids] = true_scan(scanner)[ids][:, None, :]
                h = h * (~dones).float()[None, :, None]
                step += 1

            p, t = torch.stack(preds), torch.stack(targets)
            loss = nn.functional.smooth_l1_loss(p, t, beta=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                err = (p - t).abs()
                rmse = (err.square().mean().sqrt() * 100).item()
                # "relief" points: differ from the env's median scan height by more than 4 cm (holes, edges, steps)
                relief = (t - t.median(dim=-1, keepdim=True).values).abs() > 0.04
                rmse_relief = (err[relief].square().mean().sqrt() * 100).item() if relief.any() else float("nan")
                rmse_flat = (err[~relief].square().mean().sqrt() * 100).item()
                dt = u.step_dt
                fall_pred = (falls[0] / (alive[0] * dt).clamp(min=1.0)).item()
                fall_true = (falls[1] / (alive[1] * dt).clamp(min=1.0)).item()
                lvl = terrain.terrain_levels.float().mean().item()
            log(
                f"it {it:5d} loss {loss.item():.5f} rmse_cm {rmse:6.2f} flat {rmse_flat:6.2f} relief {rmse_relief:6.2f} "
                f"relief_share {relief.float().mean().item():.3f} act_err {act_err_sum / max(1, act_err_n):.4f} "
                f"beta {beta:.2f} falls_per_s pred {fall_pred:.4f} true {fall_true:.4f} level {lvl:.2f} "
                f"time {time.time() - t_start:.1f}s"
            )
            if (it + 1) % SAVE_EVERY == 0 or it == it0 + ITERS - 1:
                path = os.path.join(out_dir, f"encoder_{it}.pt")
                torch.save(
                    {
                        "encoder": enc.state_dict(),
                        "optimizer": opt.state_dict(),
                        "iteration": it,
                        "teacher": teacher_path,
                        "cams": CAMS,
                        "far": FAR,
                        "near": NEAR,
                        "scan_dim": scan_dim,
                        "hidden": HIDDEN,
                        "latent": LATENT,
                    },
                    path,
                )
                log(f"saved {path}")
        log("DONE " + out_dir)


if __name__ == "__main__":
    ITERS = int(_pop_arg("--iters", "1000"))
    ROLLOUT = int(_pop_arg("--rollout", "25"))  # policy steps per update (25 steps = 10 captures)
    LR = float(_pop_arg("--lr", "3e-4"))
    BETA_ITERS = int(_pop_arg("--beta_iters", "300"))  # share of robots on the prediction ramps 0 -> BETA_MAX
    BETA_MAX = float(_pop_arg("--beta_max", "0.8"))
    RESUME = _pop_arg("--resume", "")
    TAG = _pop_arg("--tag", "depth1")
    SAVE_EVERY = int(_pop_arg("--save_every", "100"))
    DUMP = _pop_arg("--dump", "")  # path: save the first frames (after the error model) and the true scan
    main()
