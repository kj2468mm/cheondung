"""Export a Cheondung actor (student distillation or student RL checkpoint) to a numpy .npz for the Raspberry Pi.

The Pi runs the MLP with numpy only (rl_policy.py). The file holds:
    W0..W3, b0..b3     float32 layer weights (ELU between layers, linear output = action mean)
    meta               json string: history, term dims, action scale / clip, joint order, source, iteration
    x_test, y_test     a test input and the torch output, checked by rl_policy.py at load time

Usage (from the IsaacLab folder, no simulator needed):
    uv run python scripts/cheondung_export_policy.py --ckpt logs/rsl_rl/cheondung_student/<run>/model_5495.pt
        [--dst <file.npz>] [--cmd_dim 4] [--clip 9]
"""

import argparse
import json
import os

import numpy as np
import torch

TERM_NAMES = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions")
TERM_DIMS = (3, 3, 3, 12, 12, 12)   # command slot: 3 for walking, --cmd_dim 4 for the tilt policy (roll, pitch, yaw, h)
HISTORY = 50
ACTION_SCALE = 0.25
ACTION_CLIP = 5.0
JOINT_NAMES = [f"{g}_{j}_joint" for g in ("FL", "FR", "RL", "RR") for j in ("roll", "hip", "knee")]


def actor_state(ck):
    for key in ("actor_state_dict", "student_state_dict"):
        if key in ck:
            return key, ck[key]
    raise KeyError(f"no actor in checkpoint (keys: {list(ck.keys())})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--dst", default=None)
    parser.add_argument("--cmd_dim", type=int, default=3, help="command entries per step (walk 3, tilt 4, emote 7)")
    parser.add_argument("--clip", type=float, default=ACTION_CLIP, help="action clip of the runner (wave E5: 9)")
    args = parser.parse_args()
    term_dims = list(TERM_DIMS)
    term_dims[2] = args.cmd_dim

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    key, sd = actor_state(ck)
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    n_in = sd[f"mlp.{layers[0]}.weight"].shape[1]
    assert n_in == HISTORY * sum(term_dims), f"expected {HISTORY * sum(term_dims)} inputs, found {n_in}"
    assert not any("normalizer" in k for k in sd), "observation normalizer found - export it too"

    out = {}
    mods = []
    for i, li in enumerate(layers):
        w = sd[f"mlp.{li}.weight"].float()
        b = sd[f"mlp.{li}.bias"].float()
        out[f"W{i}"] = w.numpy().astype(np.float32)
        out[f"b{i}"] = b.numpy().astype(np.float32)
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data[:] = w
        lin.bias.data[:] = b
        mods.append(lin)
        if i < len(layers) - 1:
            mods.append(torch.nn.ELU())
    net = torch.nn.Sequential(*mods)

    # test input in the range of real observations
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, n_in, generator=g) * 0.3
    with torch.no_grad():
        y = net(x)
    out["x_test"] = x.numpy().astype(np.float32)
    out["y_test"] = y.numpy().astype(np.float32)

    meta = {
        "source": os.path.abspath(args.ckpt),
        "state_dict": key,
        "iteration": int(ck.get("iter", -1)),
        "history": HISTORY,
        "term_names": TERM_NAMES,
        "term_dims": term_dims,
        "history_layout": "per term, oldest step first (Isaac Lab flatten_history_dim)",
        "action_scale": ACTION_SCALE,
        "action_clip": args.clip,
        "default_joint_pos": [0.0] * 12,
        "joint_names": JOINT_NAMES,
        "hidden": [int(out[f"W{i}"].shape[0]) for i in range(len(layers) - 1)],
        "activation": "elu",
    }
    out["meta"] = np.array(json.dumps(meta))

    dst = args.dst
    if dst is None:
        run = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
        exp = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt))))
        it = meta["iteration"]
        dst = f"policy_{exp}_{run}_{it}.npz"
    np.savez(dst, **out)
    print(f"[INFO] wrote {os.path.abspath(dst)}  ({key}, iteration {meta['iteration']}, inputs {n_in})")


if __name__ == "__main__":
    main()
