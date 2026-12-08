# E3 near misses 12-01: knee MOTOR angle (q_knee + q_hip) frozen >= 4 ticks while moving, Iq gaps outside part saves / GC stall times.
import numpy as np
from anlib import load, NAMES, NODE
GC=[196.5,449.4,702.4,955.5,1208.7,1530.5,1943.8,2448.5]
for b in ['rl_log_20261201_010147','rl_log_20261201_010249','rl_log_20261201_010433','rl_log_20261201_011449']:
    L,_=load(b); t=L['t']; q=L['q'].copy(); n=len(t); dt=np.diff(t)
    m=q.copy()
    for g in range(4): m[:,3*g+2]=q[:,3*g+2]+q[:,3*g+1]   # knee motor (coupled)
    moving=np.abs(L['qd']).max(1)>0.5
    print(f'\n=== {b}')
    for i in range(12):
        same=np.r_[np.diff(m[:,i])==0, False]
        runs=[];s=None
        for k,v in enumerate(same):
            if v and s is None: s=k
            if not v and s is not None:
                L_=k-s
                # duration in seconds using timestamps
                dur=t[k]-t[s]
                if L_>=4 and moving[s:k+1].mean()>0.5 and dt[s:k].max()<0.05: runs.append((round(float(t[s]),2),L_,round(dur*1000)))
                s=None
        if runs: print(f'  {NAMES[i]:8s} {NODE[i]:#05x} motor frozen>=4 ticks while moving: {len(runs)}', runs[:15])
    # knee iq gaps not at part saves/GC
    for nd in np.unique(L['iq_node']):
        tt=L['iq_t'][L['iq_node']==nd]; d=np.diff(tt)
        k=np.nonzero(d>0.1)[0]
        odd=[(round(float(tt[j]),2),round(float(d[j])*1000)) for j in k if min(abs((tt[j]%20)-0), abs((tt[j]%20)-20))>0.3 and min(abs(tt[j]-g) for g in GC)>0.5]
        if odd: print(f'  iq {int(nd):#05x} gaps>100ms outside part-save/GC:', odd[:10])
