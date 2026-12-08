# Same wave metrics from the sim eval (<IsaacLab>/scripts/emote_eval_wave_e6_11324.npz) to compare with wave.py.
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np, math
exec(open('wave.py').read().split('out=[]')[0])
d=np.load(f'{_cp.ISAAC_SCRIPTS}/emote_eval_wave_e6_11324.npz')
md=d['wave_mode']; tt=d['wave_t']; dq=d['wave_dq']; ori=d['wave_ori']
act=(md==0)&(d['wave_phase']>0)
print('sim active samples',act.sum(), 't range',tt[act].min(),tt[act].max())
R=np.zeros(dq.shape)
for i in range(dq.shape[0]):
    for j in range(dq.shape[1]):
        if act[i,j]: R[i,j]=qref(tt[i,j])
q=R+dq
sw=act&(tt>=2.25)&(tt<=4.35)
frr=np.degrees(q[...,3]); 
# per env roll range in swing
rng=[(frr[:,j][sw[:,j]].min(),frr[:,j][sw[:,j]].max()) for j in range(dq.shape[1]) if sw[:,j].sum()>50]
rng=np.array(rng); print('sim FR roll swing min/max median', np.median(rng,0).round(1), ' FR hip min median', np.median([np.degrees(q[:,j,4][sw[:,j]]).min() for j in range(64) if sw[:,j].sum()>50]).round(1), ' FR knee min', np.median([np.degrees(q[:,j,5][sw[:,j]]).min() for j in range(64) if sw[:,j].sum()>50]).round(1))
e=np.degrees(dq[act]); print('sim joint RMS', np.sqrt((e**2).mean()).round(1), dict(zip(NAMES,np.sqrt((e**2).mean(0)).round(1))))
print('sim FR joints swing RMS', np.sqrt((np.degrees(dq[sw][:,3:6])**2).mean()).round(1), ' ori mean/max', np.degrees(ori[act]).mean().round(1), np.degrees(ori[act]).max().round(1))
for nm,(a_,z_) in {'FL step1':(0.6,1.3),'shift':(1.25,2.25),'swing':(2.25,4.35),'return':(4.35,5.35),'FL step2':(5.3,5.95)}.items():
    m=act&(tt>=a_)&(tt<z_); E=np.degrees(dq[m])
    print(f'  sim {nm:8s} FL {np.sqrt((E[:,0:3]**2).mean()):4.1f} FR {np.sqrt((E[:,3:6]**2).mean()):4.1f} RL {np.sqrt((E[:,6:9]**2).mean()):4.1f} RR {np.sqrt((E[:,9:12]**2).mean()):4.1f}')
