# E3 check 12-01 late-morning logs (4 fixed logs): per-joint freeze runs >= 3 steps while other joints move, frozen steps at log end.
import numpy as np
from anlib import load, NAMES, NODE
for b in ['rl_log_20261201_010147','rl_log_20261201_010249','rl_log_20261201_010433','rl_log_20261201_011449']:
    L,_=load(b); t=L['t']; q=L['q']; n=len(t)
    print(f'\n=== {b} n {n} dur {t[-1]-t[0]:.1f}s keys {sorted(L.keys())[:40]}')
    md=L.get('mode')
    if md is not None: print('  modes', np.unique(md, return_counts=True))
    gaps=[int(n-1-(np.nonzero(np.diff(q[:,i])!=0)[0][-1]+1)) if (np.diff(q[:,i])!=0).any() else n for i in range(12)]
    print('  end frozen steps:', dict(zip(NAMES,gaps)))
    # freeze runs per joint >=3 steps while others moving
    for i in range(12):
        same=np.diff(q[:,i])==0
        runs=[];s=None
        for k,v in enumerate(same):
            if v and s is None: s=k
            if not v and s is not None:
                if k-s>=3: runs.append((s,k-s))
                s=None
        if s is not None and n-1-s>=3: runs.append((s,n-1-s))
        # filter runs where other joints moved (exclude standing still)
        rr=[(t[s]-t[0],l) for s,l in runs if np.any(np.diff(q[s:s+l+1],axis=0)[:,[j for j in range(12) if j!=i]]!=0)]
        if rr: print(f'  {NAMES[i]} ({NODE[i]:#05x}) freeze runs>=3 while others move: {len(rr)}', [(round(a,1),l) for a,l in rr[:12]])
