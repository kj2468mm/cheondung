import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
sys.path.insert(0, _cp.LOGAN)
import varcmp as V
S = _cp.ISAACLAB + "/scripts/sim_log_%s_r.npz"
d = np.load(S % "s2r11r_last_M")
c = d["cmd"][:, :, 0]
u, n = np.unique(np.round(c, 1), return_counts=True)
print("cmd vx values:", dict(zip(u.tolist(), n.tolist())))
bins = [(0.2, 0.45), (0.45, 0.70), (0.70, 0.95), (0.95, 1.3)]
def show(name, s):
    print("%-12s n %s | ang %s | over %s | vz %s | apex %s" % (name, "/".join("%d" % s[l]["n"] for l in range(4)),
        "/".join("%3.0f" % s[l]["ang"] for l in range(4)), "/".join("%4.1f" % s[l]["over"] for l in range(4)),
        "/".join("%.2f" % s[l]["vz"] for l in range(4)), "/".join("%4.1f" % s[l]["apex"] for l in range(4))))
for b in bins:
    V.BIN = b; print("cmd", b)
    try: show("ROBOT", V.robot_ref())
    except Exception as e: print("ROBOT -", type(e).__name__)
    for name, tag in (("29600", "s2r9b29600_Id3K45Kd025D5OL1"), ("o", "s2r11o_last_M"), ("r", "s2r11r_last_M"), ("t", "s2r11t_last_M")):
        try: show(name, V.sim_metrics(S % tag))
        except Exception as e: print(name, "-", type(e).__name__, e)
