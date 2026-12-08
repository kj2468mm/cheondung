"""Build the starting checkpoint of a new-command policy (tilt: 4 command values, emote: 7) from a walking student.

actor  = the walking student actor (student RL / S2R checkpoint, actor_state_dict) with its input widened from
         50 x 45 to 50 x (42 + cmd_dim): Isaac Lab flattens the history per term (term-major, oldest step first);
         every proprioceptive term keeps its weights, the velocity command block (50 x 3) is replaced by a zero
         command block (50 x cmd_dim). At iteration 0 the new policy therefore acts exactly like the walking policy
         with a zero velocity command (standing), and learns its own command from there.
critic = taken from a tilt checkpoint with the right shapes (e.g. the 3-iteration smoke test of the tilt
         StudentRL task; its critic is freshly initialized: the tilt critic sees other inputs than the walking one)
Adam state starts empty (parameter order: actor parameters, then critic parameters, as in rsl_rl PPO).

Usage (from the IsaacLab folder, no simulator needed):
    uv run python scripts/cheondung_make_tilt_init.py --walk <walking checkpoint> --ref <tilt checkpoint>
        [--std 0.2] [--dst logs/rsl_rl/cheondung_inits/tilt_from_walk.pt]
The file is written outside the experiment folders, so "--checkpoint latest" never picks it.

--append_inputs N (perceptive tasks, 2026-12-03): keep every walking input as it is and append N zero input
columns (e.g. the fine height scan, which comes after the proprioceptive history in the actor input), and with
--critic walk take the critic of the walking checkpoint when its critic inputs are unchanged.
"""

import argparse
import os

import torch

H = 50
WALK_DIMS = (3, 3, 3, 12, 12, 12)  # base_ang_vel, projected_gravity, velocity_commands, joint_pos, joint_vel, actions
TILT_DIMS = (3, 3, 4, 12, 12, 12)  # same terms, new command in place of the velocity (cmd_dim set by --cmd_dim)
CMD_TERM = 2
LEARNING_RATE = 3.0e-4


def widen(w: torch.Tensor) -> torch.Tensor:
    """(out, H * 45) -> (out, H * 46): copy every term block except the command block (zeros)."""
    assert w.shape[1] == H * sum(WALK_DIMS), f"expected {H * sum(WALK_DIMS)} inputs, found {w.shape[1]}"
    out = torch.zeros(w.shape[0], H * sum(TILT_DIMS), dtype=w.dtype)
    a = b = 0
    for k, (dw, dt) in enumerate(zip(WALK_DIMS, TILT_DIMS)):
        if k != CMD_TERM:
            assert dw == dt
            out[:, b : b + H * dt] = w[:, a : a + H * dw]
        a += H * dw
        b += H * dt
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--walk", required=True, help="walking student checkpoint (actor_state_dict, 2250 inputs)")
    parser.add_argument("--ref", required=True, help="tilt StudentRL checkpoint (critic shapes), or a folder: newest .pt in it")
    parser.add_argument("--std", type=float, default=0.2, help="initial action noise of the actor")
    parser.add_argument("--cmd_dim", type=int, default=4, help="command values per step (tilt 4, emote 7)")
    parser.add_argument("--dst", default=os.path.join("logs", "rsl_rl", "cheondung_inits", "tilt_from_walk.pt"))
    parser.add_argument("--append_inputs", type=int, default=0, help="append N zero actor inputs (no command swap)")
    parser.add_argument("--critic", choices=("ref", "walk"), default="ref", help="critic source checkpoint")
    args = parser.parse_args()
    global TILT_DIMS
    TILT_DIMS = (3, 3, args.cmd_dim, 12, 12, 12)

    ref = args.ref
    if os.path.isdir(ref):  # newest checkpoint below this folder (e.g. the smoke-test experiment folder)
        pts = [os.path.join(d, f) for d, _, fs in os.walk(ref) for f in fs if f.endswith(".pt")]
        assert pts, f"no checkpoint below {ref}"
        ref = max(pts, key=os.path.getmtime)
        args.ref = ref
    w = torch.load(args.walk, map_location="cpu", weights_only=False)
    r = torch.load(ref, map_location="cpu", weights_only=False)
    actor = {k: v.clone() for k, v in w["actor_state_dict"].items()}
    if args.append_inputs > 0:
        w0 = actor["mlp.0.weight"]
        actor["mlp.0.weight"] = torch.cat((w0, torch.zeros(w0.shape[0], args.append_inputs, dtype=w0.dtype)), dim=1)
    else:
        actor["mlp.0.weight"] = widen(actor["mlp.0.weight"])
    ref_actor = r["actor_state_dict"]
    for k, v in actor.items():
        assert k in ref_actor and ref_actor[k].shape == v.shape, f"actor key {k}: {tuple(v.shape)} vs tilt layout"
    actor["distribution.std_param"] = torch.full_like(actor["distribution.std_param"], args.std)
    src = w if args.critic == "walk" else r
    critic = {k: v.clone() for k, v in src["critic_state_dict"].items()}
    for k, v in critic.items():
        assert k in r["critic_state_dict"] and r["critic_state_dict"][k].shape == v.shape, f"critic key {k}"

    params = [torch.nn.Parameter(v.clone()) for v in list(actor.values()) + list(critic.values())]
    opt = torch.optim.Adam(params, lr=LEARNING_RATE).state_dict()
    out = {
        "actor_state_dict": actor,
        "critic_state_dict": critic,
        "optimizer_state_dict": opt,
        "iter": 0,
        "infos": {"actor_from": os.path.abspath(args.walk), "critic_from": os.path.abspath(args.ref)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    print(f"[INFO] tilt init written: {os.path.abspath(args.dst)}")
    print(f"[INFO] actor from {args.walk} (input -> {actor['mlp.0.weight'].shape[1]}, std {args.std})")
    print(f"[INFO] critic from {args.walk if args.critic == 'walk' else args.ref}")


if __name__ == "__main__":
    main()
