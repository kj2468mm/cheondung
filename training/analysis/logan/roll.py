# Wave free run (144520 @71 s): roll joint target / angle / error / speed for the four legs (shows FL roll saturating).
import numpy as np, math
exec(open('wave.py').read().split('out=[]')[0])
RI=[0,3,6,9]; LG=['FL','FR','RL','RR']
L,_=load('rl_log_20261201_144520'); t=L['t']; q=L['q']; tg=L['tgt']; e=L['ecmd']; qd=L['qd']
s=np.searchsorted(t,71.0); on=e[:,0]>0.5
while not on[s]: s+=1
while on[s-1]: s-=1
print('FREE wave: roll tgt / q / (tgt-q) [deg], qd [deg/s]')
print(' tr  |' + '|'.join(f'   {l} tgt     q   err   qd ' for l in LG))
for k in range(int(1.6/0.02), int(3.1/0.02), 3):
    i=s+k; tr=e[i,3]*6.6
    print(f'{tr:4.2f} |' + '|'.join(f' {np.degrees(tg[i,j]):+6.1f} {np.degrees(q[i,j]):+6.1f} {np.degrees(tg[i,j]-q[i,j]):+5.1f} {np.degrees(qd[i,j]):+5.0f}' for j in RI))
