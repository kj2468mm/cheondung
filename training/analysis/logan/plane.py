# Wave emote: tilt of the FL-RL-RR stance-foot plane against gravity (FK + IMU), free run vs held runs. Uses the top of foot.py.
import numpy as np, math
exec(open('foot.py').read().split('res = {}')[0])
from anlib import load
def tri_tilt(P, up, legs):
    # plane through 3 feet: normal vs gravity up -> tilt [deg], and direction (pitch-like, roll-like components)
    a,b,c=P[:,legs[0]],P[:,legs[1]],P[:,legs[2]]
    n=np.cross(b-a,c-a); n/=np.linalg.norm(n,axis=1,keepdims=True)
    n*=np.sign((n*up).sum(1))[:,None]
    # components of normal in body frame relative to up: express tilt as angle between n and up
    ang=np.degrees(np.arccos(np.clip((n*up).sum(1),-1,1)))
    # decompose: project (n-up) on body x,y
    d=n-up
    return ang, np.degrees(d[:,0]), np.degrees(d[:,1])
for b,ts,tag in [('144520',71.0,'FREE'),('144520',62.2,'held'),('144520',88.3,'held'),('160314',162.6,'held')]:
    L,_=load('rl_log_20261201_'+b); t=L['t']; q=L['q']; g=L['g']; e=L['ecmd']
    s=np.searchsorted(t,ts); on=e[:,0]>0.5
    while not on[s]: s+=1
    while on[s-1]: s-=1
    P=feet(q); up=-g/np.linalg.norm(g,axis=1,keepdims=True)
    ang,dx,dy=tri_tilt(P,up,[0,2,3])   # FL, RL, RR stance triangle
    h=np.einsum('tlk,tk->tl',P,up)
    pitch=np.degrees(np.arcsin(np.clip(g[:,0],-1,1)))
    print(f'\n{tag} {b} @{t[s]:.1f}: stance plane (FL,RL,RR) tilt vs gravity [deg]  (0 = encoders + IMU agree with flat ground)')
    for k in range(int(1.5/0.02), int(2.75/0.02), 5):
        i=s+k; tr=e[i,3]*6.6
        hh=(h[i,[0,2,3]]-h[i,[0,2,3]].mean())*1000
        print(f'  {tr:4.2f}  tilt {ang[i]:4.1f}  (x {dx[i]:+5.1f}, y {dy[i]:+5.1f})  body pitch {pitch[i]:+5.1f}   foot h rel FL/RL/RR mm {hh.round(0)}   FR h {(h[i,1]-h[i,[0,2,3]].mean())*1000:+5.0f}')
