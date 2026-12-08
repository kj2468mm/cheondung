# Wave emote time table (ref vs q, body roll / pitch, gyro) for the free run that fell (144520 @71 s) and two held runs.
import numpy as np, math
exec(open('wave.py').read().split('out=[]')[0])
for b,ts in [('144520',71.0),('160314',195.3),('160314',162.6)]:
    L,_=load('rl_log_20261201_'+b); t=L['t']; q=L['q']; g=L['g']; w=L['w']; e=L['ecmd']
    roll=np.degrees(np.arctan2(g[:,1],-g[:,2])); pitch=np.degrees(np.arcsin(np.clip(g[:,0],-1,1)))
    s=np.argmin(np.abs(t-ts)); on=e[:,0]>0.5
    while not on[s]: s+=1
    while on[s-1]: s-=1
    print(f'\n{b} wave start {t[s]:.2f}  (prev emote/cmd context: mode 2s before {L["mode"][s-100]:.0f}, cmd {np.round(L["cmd"][s-100],2)})')
    print('  tr   | FR roll ref/q | FR hip ref/q | FR knee ref/q | FL hip/knee q-ref | RL roll q-ref | body roll pitch | wx wy')
    for k in range(0,335,10):
        i=s+k; tr=t[i]-t[s]; R=np.degrees(qref(tr)); Q=np.degrees(q[i])
        print(f'  {tr:4.1f} | {R[3]:6.1f} {Q[3]:6.1f} | {R[4]:6.1f} {Q[4]:6.1f} | {R[5]:6.1f} {Q[5]:6.1f} | {Q[1]-R[1]:+5.1f} {Q[2]-R[2]:+5.1f} | {Q[6]-R[6]:+5.1f} | {roll[i]:+5.1f} {pitch[i]:+5.1f} | {np.degrees(w[i,0]):+5.0f} {np.degrees(w[i,1]):+5.0f}')
