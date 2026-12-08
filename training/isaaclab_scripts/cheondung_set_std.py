"""Copy a PPO checkpoint with the actor's action noise (std) set to a new value and a fresh Adam state.

Used to resume a converged student RL policy with more exploration: with a small std the KL of each update is
large for small mean changes (KL ~ (d_mu / std)^2), the adaptive schedule then holds the learning rate at its
1e-5 floor and new reward terms barely change the gait.

Usage (from the IsaacLab folder, no simulator needed):
    uv run python scripts/cheondung_set_std.py --src <PPO checkpoint> [--std 0.4]
        [--dst logs/rsl_rl/cheondung_inits/<name>_std<std>.pt]
The file is written outside the experiment folders, so "--checkpoint latest" never picks it.
"""

import argparse
import os

import torch

LEARNING_RATE = 3.0e-4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="PPO checkpoint (actor_state_dict, critic_state_dict)")
    parser.add_argument("--std", type=float, default=0.4, help="new action noise for every joint")
    parser.add_argument("--dst", default=None)
    args = parser.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    actor = dict(ck["actor_state_dict"])
    critic = dict(ck["critic_state_dict"])
    old = actor["distribution.std_param"].clone()
    actor["distribution.std_param"] = torch.full_like(old, args.std)

    params = [torch.nn.Parameter(v.clone()) for v in list(actor.values()) + list(critic.values())]
    opt = torch.optim.Adam(params, lr=LEARNING_RATE).state_dict()
    out = {
        "actor_state_dict": actor,
        "critic_state_dict": critic,
        "optimizer_state_dict": opt,
        "iter": ck.get("iter", 0),
        "infos": {"from": os.path.abspath(args.src), "std": args.std},
    }
    dst = args.dst
    if dst is None:
        run = os.path.basename(os.path.dirname(os.path.abspath(args.src)))
        exp = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.src))))
        name = os.path.splitext(os.path.basename(args.src))[0]
        dst = os.path.join("logs", "rsl_rl", "cheondung_inits", f"{exp}_{run}_{name}_std{args.std:g}.pt")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(out, dst)
    print(f"[INFO] written: {os.path.abspath(dst)}")
    print(f"[INFO] std {[round(x, 3) for x in old.tolist()]} -> {args.std}, iteration {out['iter']}, Adam state reset")


if __name__ == "__main__":
    main()
