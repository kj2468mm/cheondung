# E3 check 12-01 logs: frozen joints at the tail, Get_Iq answer gaps > 80 ms per node, IMU stream gaps > 80 ms.
import numpy as np
from anlib import load, NAMES, NODE
for b in ['rl_log_20261201_010147','rl_log_20261201_010249','rl_log_20261201_010433','rl_log_20261201_011449']:
    L,_=load(b); t=L['t']; q=L['q']; n=len(t)
    print(f'\n=== {b} end t {t[-1]:.2f}  mode tail {L["mode"][-5:]}  cmd tail {np.round(L["cmd"][-1],2)} g {np.round(L["g"][-1],2)} heat {np.round(L["heat"][-1],0) if L["heat"].ndim else L["heat"][-1]}')
    # per-step identical q counts at tail
    for i in range(12):
        same=0
        for k in range(n-1,0,-1):
            if q[k,i]==q[k-1,i]: same+=1
            else: break
        if same: print(f'   tail same {NAMES[i]} {same}')
    nodes=L['iq_node']; it=L['iq_t']
    print('  iq nodes logged', sorted(set(int(x) for x in np.unique(nodes))))
    for nd in np.unique(nodes):
        tt=it[nodes==nd]; d=np.diff(tt)
        big=np.nonzero(d>0.08)[0]
        print(f'   node {int(nd):#05x} last {tt[-1]:.2f} (log end {t[-1]:.2f})  gaps>80ms: {len(big)}', [(round(float(tt[k]),2), round(float(d[k])*1000)) for k in big[:10]])
    for nm in ('imu_acc_t','imu_gyr_t','imu_ang_t'):
        tt=L[nm]; d=np.diff(tt); big=np.nonzero(d>0.08)[0]
        print(f'   {nm} last {tt[-1]:.2f} gaps>80ms {len(big)}', [(round(float(tt[k]),2), round(float(d[k])*1000)) for k in big[:8]])
