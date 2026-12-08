"""Build the teacher's starting checkpoint from a terrain (v10) checkpoint.

The teacher actor sees [policy (225) | scan (77)]. The v10 actor sees only the policy part, so the first layer
is widened with zero weights for the 77 scan inputs: at iteration 0 the teacher acts exactly like v10 and
then learns to use the scan. The critic is unchanged (it already had the scan). The Adam state of the
first layer is widened with zeros the same way, so the checkpoint loads with the default options.

Usage (from the IsaacLab folder, no simulator needed):
    uv run python scripts/cheondung_make_teacher_init.py
        [--src logs/rsl_rl/cheondung_rough/2026-11-21_06-46-58/model_4448.pt]
        [--dst logs/rsl_rl/cheondung_inits/teacher_from_v10.pt]
The file is written outside the experiment folders, so "--checkpoint latest" never picks it.
"""

import argparse
import os

import torch

POLICY_DIM = 225  # 5-step history x 45
SCAN_DIM = 77  # 11 x 7 rays (1.0 x 0.6 m, 0.1 m grid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=os.path.join("logs", "rsl_rl", "cheondung_rough", "2026-11-21_06-46-58", "model_4448.pt"))
    parser.add_argument("--dst", default=os.path.join("logs", "rsl_rl", "cheondung_inits", "teacher_from_v10.pt"))
    args = parser.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    actor = dict(ck["actor_state_dict"])
    w = actor["mlp.0.weight"]
    assert w.shape[1] == POLICY_DIM, f"expected {POLICY_DIM} actor inputs, found {w.shape[1]}"
    actor["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], SCAN_DIM, dtype=w.dtype)], dim=1)

    # Adam state: parameter order = actor parameters (distribution.std_param, mlp.0.weight, ...) then critic
    opt = ck["optimizer_state_dict"]
    names = list(ck["actor_state_dict"].keys())
    idx = names.index("mlp.0.weight")
    st = opt["state"].get(idx)
    if st is not None:
        assert st["exp_avg"].shape == w.shape, f"optimizer slot {idx} has shape {tuple(st['exp_avg'].shape)}"
        for k in ("exp_avg", "exp_avg_sq"):
            st[k] = torch.cat([st[k], torch.zeros(w.shape[0], SCAN_DIM, dtype=st[k].dtype)], dim=1)

    out = {
        "actor_state_dict": actor,
        "critic_state_dict": ck["critic_state_dict"],
        "optimizer_state_dict": opt,
        "iter": ck["iter"],
        "infos": {"teacher_init_from": os.path.abspath(args.src)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    print(f"[INFO] teacher init written: {os.path.abspath(args.dst)}")
    print(f"[INFO] actor first layer {tuple(w.shape)} -> {tuple(actor['mlp.0.weight'].shape)}, iteration {ck['iter']}")


if __name__ == "__main__":
    main()
