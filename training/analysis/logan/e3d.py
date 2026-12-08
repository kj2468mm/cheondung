# E3 detail for 010249 (IMU stop) and 011449 (FL knee stop): control dt, IMU / Iq timestamps and joint angles just before the end.
import numpy as np
from anlib import load, NAMES, NODE
for b in ['rl_log_20261201_010249','rl_log_20261201_011449']:
    L,_=load(b); t=L['t']; q=L['q']; n=len(t); te=t[-1]
    print(f'\n=== {b} end {te:.3f}; ctrl dt tail(ms)', np.round(np.diff(t[-12:])*1000).astype(int))
    for nm in ('imu_acc_t','imu_gyr_t','imu_ang_t'):
        tt=L[nm]; s=tt[(tt>te-0.6)]
        print(f'  {nm} around end:', np.round(s[:40]-te,3))
    for nd in np.unique(L['iq_node']):
        m=L['iq_node']==nd; tt=L['iq_t'][m]
        print(f'  iq {int(nd):#05x} last times rel end', np.round(tt[-6:]-te,3))
    print('  FL hip/knee q tail (deg):')
    for k in range(n-12,n):
        print(f'   {t[k]-te:+.3f} ' + ' '.join(f'{np.degrees(q[k,i]):7.2f}' for i in range(12)))
