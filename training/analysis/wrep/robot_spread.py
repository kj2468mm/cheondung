# Robot-vs-robot spread of the same metrics (two disjoint log groups), as the floor for the sim distance
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.WREP}'); sys.path.insert(0, f'{_cp.LOGAN}')
import fullcmp as F
from anlib import load
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
def ref(logs):
    acc = V.new_acc(); ex = {k: [] for k in ('tcross', 'height', 'sag', 'ek')}
    for base in logs:
        L, _ = load(base); q, qd, g, cmd, mode = L['q'], L['qd'], L['g'], L['cmd'], L['mode']
        st = np.ones(len(q), bool); r = 0
        for i in range(1, len(q)):
            r = r + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.02 else 0; st[i] = r >= 50
        valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70)
        V.metrics_from(q, qd, g, valid, acc)
        F.extra(q, qd, g, np.asarray(L['tgt']), valid, ex)
    return F.summ(V.summary(acc), ex)
a = ref(['rl_log_20261130_190147']); b = ref(['rl_log_20261201_011449', 'rl_log_20261130_191318'])
print(F.line('robot A', a)); print(F.line('robot B', b, a)); r = F.robot(); print('A vs all', round(F.dist(a, r), 2), 'B vs all', round(F.dist(b, r), 2))
