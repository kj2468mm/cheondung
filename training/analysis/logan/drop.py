# Per-motor missing-frame runs: motor angle AND motor velocity exactly repeated for >=2 consecutive steps,
# with fewer than 4 motors frozen at the same time (excludes whole-process stalls).
import numpy as np, collections
from anlib import load, NAMES, NODE
bases=['rl_log_20261201_054816','rl_log_20261201_064340','rl_log_20261201_064631','rl_log_20261201_065036','rl_log_20261201_144520','rl_log_20261201_160314']
tot=collections.Counter(); totmax=collections.defaultdict(int)
for b in bases:
    L,_=load(b); t=L['t']; q=L['q']; qd=L['qd']; n=len(t)
    m=q.copy(); md=qd.copy()
    for g in range(4):
        m[:,3*g+2]=q[:,3*g+2]+q[:,3*g+1]; md[:,3*g+2]=qd[:,3*g+2]+qd[:,3*g+1]
    rep=(np.diff(m,axis=0)==0)&(np.diff(md,axis=0)==0)      # step k+1 equals step k
    nfz=rep.sum(1)
    ev=[]
    for i in range(12):
        s=None
        for k in range(n):
            v = k < n-1 and rep[k,i] and nfz[k] < 4
            if v and s is None: s=k
            if not v and s is not None:
                ln=k-s
                if ln>=2:
                    moving=np.abs(md[max(0,s-3):s,i]).max()>0.05 if s>0 else False
                    ev.append((round(float(t[s]),2),NAMES[i],f'{NODE[i]:#05x}',ln,'end' if k>=n-1 else ''))
                    tot[NAMES[i]]+=1; totmax[NAMES[i]]=max(totmax[NAMES[i]],ln)
                s=None
    print(f'{b[7:]}  ({t[-1]/60:.1f} min):', ev if ev else 'none')
print('\ntotal runs >=2 steps per motor:', dict(tot)); print('longest [steps]:', dict(totmax))
