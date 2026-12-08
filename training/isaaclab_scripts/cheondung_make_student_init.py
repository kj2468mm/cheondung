"""Build the student's starting checkpoint for distillation.

student = v10 actor with its input widened from a 5-step to a 50-step history: Isaac Lab flattens the history
per term (term-major, oldest step first), so the v10 weights of every term go to the 5 newest steps of that
term and the 45 older steps start at zero. At iteration 0 the student acts like v10.
teacher = the trained teacher actor.

With --student_ckpt (a distillation checkpoint) the student continues from that run instead (weights, Adam
state and iteration count kept) and only the teacher is replaced, e.g. to re-distill a trained student from a
newer teacher.

Usage (from the IsaacLab folder, no simulator needed):
    uv run python scripts/cheondung_make_student_init.py --teacher <teacher checkpoint>
        [--student_src logs/rsl_rl/cheondung_rough/2026-11-21_06-46-58/model_4448.pt]
        [--dst logs/rsl_rl/cheondung_inits/student_from_v10.pt]
    uv run python scripts/cheondung_make_student_init.py --teacher <teacher checkpoint>
        --student_ckpt <distillation checkpoint> --dst logs/rsl_rl/cheondung_inits/<name>.pt
The file is written outside the experiment folders, so "--checkpoint latest" never picks it.
"""

import argparse
import os

import torch

TERM_DIMS = (3, 3, 3, 12, 12, 12)  # base_ang_vel, projected_gravity, velocity_commands, joint_pos, joint_vel, actions
H_SRC = 5
H_DST = 50
STUDENT_STD = 0.1  # fixed rollout noise of the student (not trained in distillation)
LEARNING_RATE = 5.0e-4


def widen_history(w: torch.Tensor) -> torch.Tensor:
    """(out, H_SRC * 45) -> (out, H_DST * 45); each term's H_SRC steps go to its newest H_SRC slots."""
    assert w.shape[1] == H_SRC * sum(TERM_DIMS), f"expected {H_SRC * sum(TERM_DIMS)} inputs, found {w.shape[1]}"
    out = torch.zeros(w.shape[0], H_DST * sum(TERM_DIMS), dtype=w.dtype)
    a = b = 0
    for d in TERM_DIMS:
        for j in range(H_SRC):
            src = a + j * d
            dst = b + (H_DST - H_SRC + j) * d
            out[:, dst : dst + d] = w[:, src : src + d]
        a += H_SRC * d
        b += H_DST * d
    return out


def swap_teacher(args):
    """Keep the student (weights, Adam state, iteration) of a distillation checkpoint, replace the teacher."""
    ck = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)
    t_actor = teacher["actor_state_dict"]
    assert t_actor["mlp.0.weight"].shape[1] == 302, "teacher actor must see policy (225) + scan (77)"
    assert ck["student_state_dict"]["mlp.0.weight"].shape[1] == H_DST * sum(TERM_DIMS), "not a 50-step student"
    for k, v in t_actor.items():
        assert ck["teacher_state_dict"][k].shape == v.shape, f"teacher parameter {k} has another shape"
    out = {
        "student_state_dict": ck["student_state_dict"],
        "teacher_state_dict": t_actor,
        "optimizer_state_dict": ck["optimizer_state_dict"],
        "iter": ck["iter"],
        "infos": {"student_from": os.path.abspath(args.student_ckpt), "teacher": os.path.abspath(args.teacher)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    print(f"[INFO] student init written: {os.path.abspath(args.dst)}")
    print(f"[INFO] student from {args.student_ckpt} (iteration {ck['iter']}), new teacher {args.teacher}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True, help="trained teacher checkpoint (PPO, actor sees policy + scan)")
    parser.add_argument("--student_src", default=os.path.join("logs", "rsl_rl", "cheondung_rough", "2026-11-21_06-46-58", "model_4448.pt"))
    parser.add_argument("--student_ckpt", default=None, help="distillation checkpoint to continue the student from")
    parser.add_argument("--dst", default=os.path.join("logs", "rsl_rl", "cheondung_inits", "student_from_v10.pt"))
    args = parser.parse_args()

    if args.student_ckpt is not None:
        swap_teacher(args)
        return

    src = torch.load(args.student_src, map_location="cpu", weights_only=False)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)
    student = dict(src["actor_state_dict"])
    student["mlp.0.weight"] = widen_history(student["mlp.0.weight"])
    student["distribution.std_param"] = torch.full_like(student["distribution.std_param"], STUDENT_STD)
    t_actor = teacher["actor_state_dict"]
    assert t_actor["mlp.0.weight"].shape[1] == 302, "teacher actor must see policy (225) + scan (77)"

    # empty Adam state with the right parameter order (student parameters in state_dict order)
    params = [torch.nn.Parameter(v.clone()) for v in student.values()]
    opt = torch.optim.Adam(params, lr=LEARNING_RATE).state_dict()

    out = {
        "student_state_dict": student,
        "teacher_state_dict": t_actor,
        "optimizer_state_dict": opt,
        "iter": 0,
        "infos": {"student_init_from": os.path.abspath(args.student_src), "teacher": os.path.abspath(args.teacher)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    print(f"[INFO] student init written: {os.path.abspath(args.dst)}")
    print(f"[INFO] student first layer {tuple(src['actor_state_dict']['mlp.0.weight'].shape)} -> {tuple(student['mlp.0.weight'].shape)}")


if __name__ == "__main__":
    main()
