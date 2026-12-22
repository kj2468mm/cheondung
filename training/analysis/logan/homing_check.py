"""Is a leg homed wrong? Standing still on a flat floor the four feet (joint angles -> FK) must lie in the plane that the
IMU gravity gives. An error e of the hip zero turns the thigh by e and, as both motors sit on the body, the knee angle by -e.
Prints the foot heights [mm] along gravity and the best single hip error."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, glob, numpy as np
sys.path.insert(0, _cp.HERE + "/../../robot/pi"); import rl_odo as o
L = ("FL", "FR", "RL", "RR")
def load(p):
    f = sorted(glob.glob(p)); z = [np.load(x, allow_pickle=True) for x in f]
    return {k: np.concatenate([x[k] for x in z]) for k in ("t", "q", "g", "w", "cmd", "mode", "iq_t", "iq_node", "iq_meas")}
def heights(q, g, e=(0, 0, 0, 0)):
    q = np.array(q, float).copy()
    for i in range(4): q[3*i+1] += e[i]; q[3*i+2] -= e[i]
    p = np.array([o.foot_pos(list(q[3*i:3*i+3]) if FK3 else list(q), i) for i in range(4)]); return p, 1e3 * (p @ g)
FK3 = False
for name, p, a, b in (("051913", "rl_log_20261222_051913.npz", 300, 500), ("064519", "rl_log_20261222_064519.npz", 20, 95), ("064519 late", "rl_log_20261222_064519.npz", 1500, 2400),
                      ("074644 stand", "rl_log_20261222_074644.npz", 160, 300), ("075356 NOW", "start_jump_1222/rl_log*.npz", 4, 80)):
    d = load(p); still = np.linalg.norm(d["w"], axis=1) < 0.02
    k = (d["t"] > a) & (d["t"] < b) & (np.abs(d["cmd"]).max(1) == 0) & still & (d["mode"] == 0)
    if k.sum() < 50: print(name, "too little"); continue
    q, g = np.median(d["q"][k], 0), np.median(d["g"][k], 0); g = g / np.linalg.norm(g)
    P, h = heights(q, g)
    print("%-13s n %5d q" % (name, k.sum()), np.degrees(q).round(1), "roll %.1f pitch %.1f" % (np.degrees(np.arctan2(-g[1], -g[2])), np.degrees(np.arctan2(g[0], -g[2]))))
    print("   foot depth below body [mm]", dict(zip(L, h.round(0))), " twist (FL+RR-FR-RL) %.0f  spread %.0f" % (h[0]+h[3]-h[1]-h[2], np.ptp(h)))
    if "NOW" in name:
        for s7, s42 in ((0, 41.7), (0, -41.7), (7.2, 41.7), (-7.2, -41.7), (7.2, -41.7), (-7.2, 41.7)):
            P2, h2 = heights(q, g, np.radians([s7, s42, 0, 0])); print("   if FL hip %+5.1f, FR hip %+5.1f:" % (s7, s42), h2.round(0), "FR foot x %+.0f mm (now %+.0f)" % (1e3*P2[1, 0], 1e3*P[1, 0]))
    kk = (d["iq_t"] > a) & (d["iq_t"] < b)
    print("   mean current [A]", {L[n//3] + "_" + ("roll", "hip", "knee")[n % 3]: round(float(d["iq_meas"][kk & (d["iq_node"] == n)].mean()), 1) for n in range(12)})
