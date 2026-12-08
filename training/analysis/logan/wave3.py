# Wave emote timing: control stalls during the emote and lag of FR hip / FR roll (q and target) vs the reference, on the policy's own phase time.
import numpy as np, math
exec(open('wave.py').read().split('out=[]')[0])
for b in ['144520','160314']:
    L,_=load('rl_log_20261201_'+b); t=L['t']; q=L['q']; e=L['ecmd']; tg=L['tgt']; dt=np.diff(t)
    on=e[:,0]>0.5; starts=np.nonzero(on & ~np.r_[False,on[:-1]])[0]
    for s in starts:
        idx=np.arange(s,s+331); idx=idx[idx<len(t)]
        big=[(round(float(t[i]-t[s]),2),round(float(dt[i])*1000)) for i in idx if dt[i]>0.03]
        trp=e[idx,3]*6.6                       # policy's own timeline
        trw=t[idx]-t[s]
        R=np.array([qref(x) for x in trp])
        err=np.degrees(q[idx]-R)
        # lag of FR hip and FR roll vs ref (cross-correlation over the run), and tgt lag
        def lag(x,r):
            best=None
            for L_ in range(-5,26):
                a=x[max(0,L_):len(x)+min(0,L_)]; c=r[max(0,-L_):len(r)-max(0,L_)]
                v=np.mean((a-c)**2)
                if best is None or v<best[1]: best=(L_,v)
            return best[0]*20
        print(f'{b} @{t[s]:6.1f}s  stalls(tr,ms) {big}  RMS(phase time) {np.sqrt((err**2).mean()):.1f}  FR hip lag q {lag(q[idx,4],R[:,4])} ms tgt {lag(tg[idx,4],R[:,4])} ms | FR roll lag q {lag(q[idx,3],R[:,3])} ms tgt {lag(tg[idx,3],R[:,3])} ms | wall-phase drift end {trw[-1]-trp[-1]:.2f}s')
