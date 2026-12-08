# List emote episodes in the 12-01 logs: which emote, run time, phase reached, body roll / pitch range, whether the log ends there.
import numpy as np
from anlib import load, NAMES
NM=['wave','bow','sit']
for b in ['064340','065036','144520','160314']:
    L,how=load('rl_log_20261201_'+b); t=L['t']; md=L['mode']; e=L['ecmd']; g=L['g']
    roll=np.degrees(np.arctan2(g[:,1],-g[:,2])); pitch=np.degrees(np.arcsin(np.clip(g[:,0],-1,1)))
    idx=np.nonzero(md==2)[0]
    if not len(idx): continue
    segs=np.split(idx, np.nonzero(np.diff(idx)>1)[0]+1)
    print(f'\n=== {b} ({how}) end {t[-1]:.1f}s, emote episodes {len(segs)}')
    for s in segs:
        a,z=s[0],s[-1]; act=e[s,:3].max(0); k=int(np.argmax(act)) if act.max()>0 else -1
        run=s[e[s,:3].max(1)>0]
        ph=e[run,3] if len(run) else np.array([0])
        print(f'  {t[a]:7.2f}-{t[z]:7.2f}s ({t[z]-t[a]:.1f}s) {NM[k] if k>=0 else "?"}  run {len(run)*0.02:.1f}s phase max {ph.max():.2f}  '
              f'roll {roll[s].min():+.1f}..{roll[s].max():+.1f}  pitch {pitch[s].min():+.1f}..{pitch[s].max():+.1f}  ends log: {z==len(t)-1}')
