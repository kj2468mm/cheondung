"""Numpy runner for the exported Cheondung actor (cheondung_export_policy.py) with the 50-step observation history.

Observation per step (45 walk / 46 tilt, policy order FL, FR, RL, RR x roll, hip, knee):
    base_ang_vel (3, rad/s, clip +-20), projected_gravity (3), command (walk 3: vx, vy m/s, wz rad/s;
    tilt 4: roll, pitch, yaw rad, height m),
    joint_pos - default (12, rad), joint_vel (12, rad/s, clip +-30), last action (12, clipped raw action)
Network input = per term, its 50 steps oldest first, terms concatenated (2250).
At reset the history is filled with the first observation (Isaac Lab CircularBuffer behaviour).
Joint target = default + action_scale * clip(action, +-action_clip).
"""

import json

import numpy as np


class Policy:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d['meta']))
        n = sum(1 for k in d.files if k.startswith('W'))
        self.W = [np.ascontiguousarray(d[f'W{i}']) for i in range(n)]
        self.b = [np.ascontiguousarray(d[f'b{i}']) for i in range(n)]
        self.H = int(self.meta['history'])
        self.dims = [int(x) for x in self.meta['term_dims']]
        self.scale = float(self.meta['action_scale'])
        self.clip = float(self.meta['action_clip'])
        self.n_obs = sum(self.dims)
        assert self.W[0].shape[1] == self.H * self.n_obs
        # self-test against the torch output stored at export time
        y = np.stack([self.forward(x) for x in d['x_test']])
        err = float(np.abs(y - d['y_test']).max())
        if err > 1e-3:
            raise RuntimeError(f'policy self-test failed (max error {err:.2e})')
        self.selftest_err = err
        # history: one (H, dim) buffer per term, oldest row first
        self.hist = [np.zeros((self.H, k), np.float32) for k in self.dims]
        self.last_action = np.zeros(12, np.float32)
        self._started = False

    def forward(self, x):
        h = x
        for i in range(len(self.W) - 1):
            h = self.W[i] @ h + self.b[i]
            h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))     # ELU
        return self.W[-1] @ h + self.b[-1]

    def reset(self):
        self.last_action[:] = 0.0
        self._started = False

    def _push(self, ang_vel, grav, cmd, q, qd):
        terms = (
            np.clip(np.asarray(ang_vel, np.float32), -20.0, 20.0),
            np.asarray(grav, np.float32),
            np.asarray(cmd, np.float32),
            np.asarray(q, np.float32),
            np.clip(np.asarray(qd, np.float32), -30.0, 30.0),
            self.last_action.copy(),
        )
        for buf, v in zip(self.hist, terms):
            if not self._started:
                buf[:] = v
            else:
                buf[:-1] = buf[1:]
                buf[-1] = v
        self._started = True

    def observe(self, ang_vel, grav, cmd, q, qd, action):
        """History update without running the network (policy not in control this step). action = the action
        actually applied this step (from the policy in control); it enters the next observation, like in step()."""
        self._push(ang_vel, grav, cmd, q, qd)
        self.last_action[:] = action

    def step(self, ang_vel, grav, cmd, q, qd):
        """One policy step. Returns (joint targets [rad, policy order], clipped raw action)."""
        self._push(ang_vel, grav, cmd, q, qd)
        x = np.concatenate([buf.reshape(-1) for buf in self.hist])
        a = np.clip(self.forward(x), -self.clip, self.clip).astype(np.float32)
        self.last_action[:] = a
        return self.scale * a, a
