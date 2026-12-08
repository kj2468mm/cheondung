"""Build the starting checkpoint for the student RL fine-tuning (Isaac-Velocity-Rough-StudentRL-Cheondung).

actor  = the distilled student (distillation checkpoint, student_state_dict), action noise set to --std
critic = the critic of a trained teacher (PPO checkpoint, critic_state_dict); the student RL task uses the
         same critic observations, so the value estimate is trained from the start (no warm-up phase)
Adam state starts empty (parameter order: actor parameters, then critic parameters, as in rsl_rl PPO).

Usage (from the IsaacLab folder, no simulator needed):
    uv run python scripts/cheondung_make_student_rl_init.py --student <distillation checkpoint>
        --teacher <teacher PPO checkpoint> [--std 0.3]
        [--dst logs/rsl_rl/cheondung_inits/student_rl_init.pt]
The file is written outside the experiment folders, so "--checkpoint latest" never picks it.
"""

import argparse
import os

import torch

STUDENT_INPUTS = 50 * 45  # 50-step history x 45 proprioceptive values
LEARNING_RATE = 3.0e-4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True, help="distillation checkpoint (student_state_dict)")
    parser.add_argument("--teacher", required=True, help="teacher PPO checkpoint (critic_state_dict)")
    parser.add_argument("--std", type=float, default=0.3, help="initial action noise of the actor")
    parser.add_argument("--dst", default=os.path.join("logs", "rsl_rl", "cheondung_inits", "student_rl_init.pt"))
    args = parser.parse_args()

    s = torch.load(args.student, map_location="cpu", weights_only=False)
    t = torch.load(args.teacher, map_location="cpu", weights_only=False)
    actor = dict(s["student_state_dict"])
    assert actor["mlp.0.weight"].shape[1] == STUDENT_INPUTS, f"student must see {STUDENT_INPUTS} inputs"
    actor["distribution.std_param"] = torch.full_like(actor["distribution.std_param"], args.std)
    critic = dict(t["critic_state_dict"])

    params = [torch.nn.Parameter(v.clone()) for v in list(actor.values()) + list(critic.values())]
    opt = torch.optim.Adam(params, lr=LEARNING_RATE).state_dict()
    out = {
        "actor_state_dict": actor,
        "critic_state_dict": critic,
        "optimizer_state_dict": opt,
        "iter": 0,
        "infos": {"actor_from": os.path.abspath(args.student), "critic_from": os.path.abspath(args.teacher)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    print(f"[INFO] student RL init written: {os.path.abspath(args.dst)}")
    print(f"[INFO] actor from {args.student} (std {args.std}), critic from {args.teacher}")


if __name__ == "__main__":
    main()
