"""Training-curve trend of an rsl_rl console log (autoq log file).

Usage: python trend.py <log.txt> [window=10] [every=250] [--keys]

Prints window-means of the chosen values at every `every` iterations and at the end.
--keys lists every "name: value" key of the last iteration block instead.
"""
import re
import sys

KEYS = [
    "Mean reward:",
    "Mean episode length:",
    "Mean action std:",
    "Curriculum/terrain_levels/stairs_up:",
    "Curriculum/terrain_levels/stairs_down:",
    "Curriculum/terrain_levels/boxes:",
    "Curriculum/terrain_levels/flat:",
    "Curriculum/terrain_levels/rough:",
    "Curriculum/terrain_levels/mean:",
    "Curriculum/terrain_levels/stairs_up_climb_steps:",
    "Curriculum/terrain_levels/stairs_up_d40:",
    "Curriculum/terrain_levels/stairs_up_d40_climb_steps:",
    "Curriculum/terrain_levels/stairs_up_d50:",
    "Curriculum/terrain_levels/stairs_up_d50_climb_steps:",
    "Curriculum/terrain_levels/climb_up:",
    "Curriculum/terrain_levels/climb_up_climb_steps:",
    "Curriculum/terrain_levels/climb_down:",
    "Episode_Reward/climb_gain:",
    "Episode_Reward/foot_climb_gain:",
    "Episode_Reward/lead_raise_gain:",
    "Episode_Reward/base_touch:",
    "Episode_Reward/foot_reach_gain:",
    "Episode_Reward/landing_force:",
    "Episode_Reward/tip_over:",
    "Episode_Reward/pitch_over:",
    "Episode_Termination/base_contact:",
    "Episode_Termination/time_out:",
    "Episode_Reward/track_lin_vel_xy_exp:",
    "Episode_Reward/track_ang_vel_z_exp:",
    "Episode_Reward/undesired_contacts:",
    "Episode_Reward/dof_pos_limits:",
    "Episode_Reward/leg_body_keepout:",
    "Episode_Reward/feet_stumble:",
    "Episode_Reward/dof_torques_l2:",
    "Episode_Reward/base_height_l2:",
    "Episode_Reward/terrain_orientation:",
    "Episode_Reward/mechanical_power:",
    "Episode_Reward/foot_clearance_stairs:",
    "Episode_Reward/swing_apex_floor:",
    "Curriculum/push_force/scale:",
    "Curriculum/push_force/fall_rate:",
    "Curriculum/gait_metrics/apex_FL:",
    "Curriculum/gait_metrics/apex_RL:",
    "Metrics/success_rate:",
    "Metrics/base_velocity/error_vel_xy:",
    "Iteration time:",
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    txt = open(args[0], encoding="utf-8", errors="ignore").read().replace("\r", "\n")
    win = int(args[1]) if len(args) > 1 else 10
    every = int(args[2]) if len(args) > 2 else 250
    blocks = re.split(r"Learning iteration (\d+)/\d+", txt)
    if "--keys" in sys.argv:
        for line in blocks[-1].splitlines():
            m = re.match(r"\s*([\w/ ]+:)\s*(-?\d[\d.e+-]*)", line)
            if m:
                print(m.group(1).strip(), m.group(2))
        return
    rows = {}
    for i in range(1, len(blocks) - 1, 2):
        it = int(blocks[i])
        b = blocks[i + 1]
        r = {}
        for k in KEYS:
            m = re.search(r"(?m)^\s*" + re.escape(k) + r"\s*(-?\d[\d.e+-]*)", b)
            if m:
                r[k] = float(m.group(1))
        rows[it] = r
    its = sorted(rows)
    if not its:
        print("no iterations yet")
        return
    marks = [i for i in its if (i - its[0]) % every == 0 and i - its[0] >= win - 1 or i == its[0]]
    if its[-1] not in marks:
        marks.append(its[-1])
    print(f"window {win} it; first {its[0]}, last {its[-1]}")
    print(f"{'':48s}" + " ".join(f"{i:>8d}" for i in marks))
    for k in KEYS:
        vals = []
        for mk in marks:
            sel = [rows[i][k] for i in its if mk - win < i <= mk and k in rows[i]]
            vals.append(sum(sel) / len(sel) if sel else float("nan"))
        if all(v != v for v in vals):
            continue
        print(f"{k[:48]:48s}" + " ".join(f"{v:8.3f}" for v in vals))


if __name__ == "__main__":
    main()
