# Overview of the 12-01 logs: .npz.tmp integrity, time per mode, walking time, command range, emote command tail.
import numpy as np, zipfile
from anlib import load, NAMES, D
for t in ['144520','160314']:
    f=D+f'rl_log_20261201_{t}.npz.tmp'
    try:
        z=zipfile.ZipFile(f); print(t,'tmp ok, members',len(z.namelist()))
    except Exception as e: print(t,'tmp bad:',e)
for b in ['054816','064340','064631','065036','144520','160314']:
    L,how=load('rl_log_20261201_'+b); t=L['t']; n=len(t)
    md=L['mode']; c=L['cmd']; e=L['ecmd']
    u,cnt=np.unique(md,return_counts=True)
    v=np.abs(c[:,0]); walk=(md==0)&((v>0.05)|(np.abs(c[:,2])>0.1))
    print(f'\n{b} ({how}) {t[-1]/60:.1f} min  modes {dict(zip(u.astype(int),np.round(cnt*0.02,1)))} s  walk {walk.sum()*0.02:.0f}s  |vx| max {v.max():.2f} p95 {np.percentile(v[walk],95) if walk.any() else 0:.2f}  ecmd uniq {np.unique(e[:,0]) if e.ndim>1 else np.unique(e)}  heat max {L["heat"].max():.0f}')
    print('   ecmd shape',e.shape, 'last', e[-1], 'mode tail', md[-3:], 'g end', np.round(L['g'][-1],2))
