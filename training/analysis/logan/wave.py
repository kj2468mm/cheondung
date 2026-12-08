# Wave emote on the robot (12-01 logs 144520, 160314) vs the reference keyframes: joint RMS error, FR roll swing range, body pitch, per-stage error. Other wave*.py / roll.py exec the top of this file.
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np, math, sys
sys.path.insert(0,f'{_cp.ISAAC_CFG}')
from anlib import load, NAMES
D2R=math.pi/180
def _q(fl,fr,rl,rr): return np.array([a*D2R for leg in (fl,fr,rl,rr) for a in leg])
ST=_q((0,0,0),(0,0,0),(0,0,0),(0,0,0))
PRE=_q((2,-8,2),(3,-8,7),(2,-8,2),(3,-8,7)); FLUP=_q((3,-10,26),(3,-8,7),(2,-8,2),(3,-8,7))
FLMID=_q((-18,8,42),(3,-8,7),(2,-8,2),(3,-8,7)); FLSET=_q((-23,4,11),(3,-8,7),(2,-8,2),(3,-8,7))
SHIFT=_q((-27,12,-14),(-4,4,-29),(-6,-4,18),(-5,-4,9)); UP=_q((-27,12,-14),(0,-109,-43),(-6,-4,18),(-5,-4,9))
OUT=_q((-27,12,-14),(23,-109,-43),(-6,-4,18),(-5,-4,9)); IN=_q((-27,12,-14),(-23,-109,-43),(-6,-4,18),(-5,-4,9))
TL=[(0,ST),(0.5,PRE),(0.75,FLUP),(1.0,FLMID),(1.25,FLSET),(1.75,SHIFT),(2.25,UP),(2.55,OUT),(2.85,IN),(3.15,OUT),(3.45,IN),(3.75,OUT),(4.05,IN),(4.35,UP),(4.85,SHIFT),(5.35,FLSET),(5.6,FLMID),(5.85,FLUP),(6.1,PRE),(6.6,ST)]
PB={0:0}; # body pitch ref (deg): 0 until 1.25 then -10 during shift..., back
def qref(t):
    for (t0,a),(t1,b) in zip(TL[:-1],TL[1:]):
        if t<=t1:
            s=(t-t0)/(t1-t0); s=0.5-0.5*math.cos(math.pi*min(max(s,0),1)); return a+(b-a)*s
    return TL[-1][1]
def pref(t):  # base pitch ref deg (W_SHIFT..W_SHIFT -10)
    keys=[(0,0),(1.25,0),(1.75,-10),(4.85,-10),(5.35,0),(6.6,0)]
    for (t0,a),(t1,b) in zip(keys[:-1],keys[1:]):
        if t<=t1:
            s=(t-t0)/(t1-t0); s=0.5-0.5*math.cos(math.pi*min(max(s,0),1)); return a+(b-a)*s
    return 0
out=[]
for b in ['144520','160314']:
    L,_=load('rl_log_20261201_'+b); t=L['t']; e=L['ecmd']; q=L['q']; g=L['g']; tg=L['tgt']
    roll=np.degrees(np.arctan2(g[:,1],-g[:,2])); pitch=np.degrees(np.arcsin(np.clip(g[:,0],-1,1)))
    on=e[:,0]>0.5
    starts=np.nonzero(on & ~np.r_[False,on[:-1]])[0]
    for s in starts:
        n=int(6.6/0.02)+1; idx=np.arange(s,min(s+n,len(t)))
        tr=np.array([t[i]-t[s] for i in idx]); R=np.array([qref(x) for x in tr])
        # standing offset: q just before the emote (pre stage) vs STAND
        q0=q[s-5:s].mean(0)
        err=np.degrees(q[idx]-R); terr=np.degrees(tg[idx]-R)
        sw=(tr>=2.25)&(tr<=4.35)
        print(f'\n{b} wave @ {t[s]:.1f}s  stand offset before (deg) {np.round(np.degrees(q0),1)}')
        print('  joint RMS err q-ref over 6.6 s (deg):', dict(zip(NAMES,np.round(np.sqrt((err**2).mean(0)),1))))
        print(f'  all-joint RMS {np.sqrt((err**2).mean()):.1f}  | FR joints in swing RMS {np.sqrt((err[sw][:,3:6]**2).mean()):.1f}  | tgt-ref RMS {np.sqrt((terr**2).mean()):.1f}')
        # FR roll waving amplitude achieved vs ref +-23
        frr=np.degrees(q[idx,3]); print(f'  FR roll in swing: min {frr[sw].min():.1f} max {frr[sw].max():.1f} (ref -23..+23); FR hip min {np.degrees(q[idx,4]).min():.1f} (ref -109); FR knee min {np.degrees(q[idx,5]).min():.1f} (ref -43)')
        pr=np.array([pref(x) for x in tr])
        print(f'  body pitch (log sign) mean in swing {pitch[idx][sw].mean():+.1f} (ref -10 URDF); roll range in swing {roll[idx][sw].min():+.1f}..{roll[idx][sw].max():+.1f}; pitch range all {pitch[idx].min():+.1f}..{pitch[idx].max():+.1f}')
        # FL (support during swing) and roll during the FL steps
        for nm,(a_,z_) in {'FL step1':(0.6,1.3),'shift':(1.25,2.25),'swing':(2.25,4.35),'return':(4.35,5.35),'FL step2':(5.3,5.95)}.items():
            m=(tr>=a_)&(tr<z_)
            print(f'    {nm:8s} err RMS FL {np.sqrt((err[m][:,0:3]**2).mean()):4.1f} FR {np.sqrt((err[m][:,3:6]**2).mean()):4.1f} RL {np.sqrt((err[m][:,6:9]**2).mean()):4.1f} RR {np.sqrt((err[m][:,9:12]**2).mean()):4.1f} | roll {roll[idx][m].min():+5.1f}..{roll[idx][m].max():+5.1f} pitch {pitch[idx][m].min():+5.1f}..{pitch[idx][m].max():+5.1f}')
