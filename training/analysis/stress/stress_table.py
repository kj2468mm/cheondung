"""Table of the stress evaluations (cheondung_stairs_check logs): ratio / fell % per condition and policy.
Usage: python stress_table.py [policy tags ...]   (default: fix3_36099 29600)
Reads <Isaac Lab>/scripts/terrain_eval_<cond>_<policy>[_p]_log.txt; cond "M5" = the matched model itself."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import os, re, sys
D = _cp.ISAACLAB + "/scripts"
POL = sys.argv[1:] or ["fix3_36099", "29600"]
CONDS = [("M5", "matched model"), ("SMuLo", "slippery floor 0.35"), ("SLoad", "base mass x1.4"), ("SComF", "CoM +8 cm front"),
         ("SComB", "CoM 8 cm back"), ("SDelay8", "delay 40 ms"), ("SVoltLo", "battery 18.9 V"), ("SAll", "all at the edge")]
PAT = re.compile(r"\[(\w+) (\w+)\s*\] all levels: fell (\d+) %, ratio ([\d.]+)")
QUAL = re.compile(r"\[(\w+) (\w+)\s*\] quality: foot slip ([\d.]+) m/s, power ([\d.]+) W, sway ([\d.]+)")
def read(tag):
    p = f"{D}/terrain_eval_{tag}_log.txt"
    if not os.path.exists(p): return None
    s = open(p, encoding="utf-8").read()
    r = {(a, b): (int(c), float(d)) for a, b, c, d in PAT.findall(s)}
    q = {(a, b): (float(c), float(d), float(e)) for a, b, c, d, e in QUAL.findall(s)}
    return r, q
COLS = [("flat", "fwd"), ("flat", "back"), ("flat", "side"), ("stairs_up", "fwd"), ("stairs_down", "fwd"), ("slope_up", "fwd")]
for pol in POL:
    print(f"\n=== {pol}: ratio / fell %   (no push: flat fwd, back, side, stairs up, stairs down, slope up | push 1.0 on flat: fwd, back, side | flat fwd slip m/s, power W, sway rad/s)")
    for c, lab in CONDS:
        a = read(f"{c}_{pol}"); b = read(f"{c}_{pol}_p")
        if a is None and b is None: continue
        row = f"{lab:22s}"
        for k in COLS:
            row += "  " + (f"{a[0][k][1]:.2f}/{a[0][k][0]:2d}" if a and k in a[0] else "   -   ")
        row += "  |"
        for dname in ("fwd", "back", "side"):
            k = ("flat", dname); row += "  " + (f"{b[0][k][1]:.2f}/{b[0][k][0]:2d}" if b and k in b[0] else "   -   ")
        if a and ("flat", "fwd") in a[1]:
            q = a[1][("flat", "fwd")]; row += f"  | {q[0]:.2f} {q[1]:5.1f} {q[2]:.2f}"
        print(row)
