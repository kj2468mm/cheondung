"""Robot-only walking table: several robot logs side by side, same windows and metrics as s2r_cmp.py.
Usage: python robot_cmp.py <label>=<robot log base> [<label>=<base> ...]"""
import sys
import numpy as np
import s2r_cmp as S

def one(base):
    L = np.load(f"{S._cp.ROBOT_LOGS}/{base}.npz")
    T = len(L["t"]); cmd = L["cmd"].astype(float).copy(); mode = L["mode"]; cmd[mode != 0] = 0.0
    win = S.windows(cmd, mode)
    q, qd, tgt, g, w = (L[k].astype(float) for k in ("q", "qd", "tgt", "g", "w"))
    odo = S.leg_odo(q, w, g)
    iq_i = np.clip(np.searchsorted(L["t"], L["iq_t"]), 0, T - 1)
    iq_j = np.array([S.NODE2J.get(int(n), -1) for n in L["iq_node"]]); iq = L["iq_meas"].astype(float)
    out = {}
    for k in S.WINDOWS:
        m = win[k]; sel = m[iq_i]
        load = [np.sqrt(np.mean(iq[sel & np.isin(iq_j, ids)] ** 2)) if (sel & np.isin(iq_j, ids)).sum() > 10 else np.nan for ids in (S.ROLL, S.HIP, S.KNEE)]
        r = S.measure(q, qd, tgt, g, w, cmd, odo, m, load)
        if r is None:
            continue
        td = {x: [] for x in ("vz", "vz_tgt", "apex", "apex_tgt", "swing")}
        S.touch(q, qd, tgt, g, m, td)
        if len(td["vz"]) >= 6:
            r["touchdown descent m/s"] = np.median(td["vz"]); r["apex mm"] = np.median(td["apex"]); r["swing time s"] = np.median(td["swing"])
            r["steps per leg per s"] = len(td["vz"]) / 4 / r["time s"]
        if k == "stand":
            r["joint speed rms rad/s"] = np.sqrt(np.mean(qd[m] ** 2))
        out[k] = r
    dt = np.diff(L["t"]); out["_dt"] = (np.median(dt) * 1000, dt.max() * 1000, int((dt > 0.025).sum()))
    return out

names = [a.split("=") for a in sys.argv[1:]]
res = [(n, one(b)) for n, b in names]
for n, r in res:
    print("%-14s loop dt median %.1f ms, max %.1f ms, steps over 25 ms: %d" % ((n,) + r["_dt"]))
for k in S.WINDOWS:
    keys = []
    for _, r in res:
        for x in r.get(k, {}):
            if x not in keys: keys.append(x)
    if not keys: continue
    print(f"\n--- {k}\n" + " " * 34 + "".join("%14s" % n for n, _ in res))
    for x in keys:
        print("  %-32s" % x + "".join("%14.2f" % r[k][x] if k in r and x in r[k] else "%14s" % "-" for _, r in res))
