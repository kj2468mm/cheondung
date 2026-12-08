# Round 1 parameter sets (Id2 base) and autoq jobs for walking replay + chirp consistency
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import json, copy
BASE = {"gain": [1, 1, 1], "viscous": [0.14, 0.44, 0.18], "stiction": [0.3, 0.41, 0.17], "lcoef": [0.65, 0.15, 0.0],
        "backlash": [7.7, 0.7, 5.0], "delay": 1}
def mk(name, g=(1, 1, 1), kd=(1, 1, 1), visc=(1, 1, 1), stic=(1, 1, 1), bl=1.0, delay=1):
    s = copy.deepcopy(BASE); s["name"] = name
    s["gain"] = list(g); s["kd"] = list(kd)
    s["viscous"] = [round(v * gg * f, 4) for v, gg, f in zip(BASE["viscous"], g, visc)]
    s["stiction"] = [round(v * gg * f, 4) for v, gg, f in zip(BASE["stiction"], g, stic)]
    s["backlash"] = [b * bl for b in BASE["backlash"]]; s["delay"] = delay
    return s
SETS = [mk("id2"), mk("nobl", bl=0.0), mk("hk15", g=(1, 1.5, 1.5)), mk("hk2", g=(1, 2, 2)), mk("k2", g=(1, 1, 2)),
        mk("kd05", kd=(1, 0.5, 0.5)), mk("kd025", kd=(1, 0.25, 0.25)), mk("v05", visc=(1, 0.5, 0.5)),
        mk("v0", visc=(1, 0, 0)), mk("s05", stic=(1, 0.5, 0.5)), mk("d3", delay=3), mk("d6", delay=6),
        mk("d10", delay=10), mk("hk2d6", g=(1, 2, 2), delay=6), mk("kd05d6", kd=(1, 0.5, 0.5), delay=6),
        mk("hk15kd05", g=(1, 1.5, 1.5), kd=(1, 0.5, 0.5))]
json.dump(SETS, open(f'{_cp.ISAAC_SCRIPTS}/wrep_sets_r1.json', 'w'), indent=1)
TASK = "Isaac-Velocity-Rough-StudentS2R5-Cheondung"
jobs = []
for arm in ("0.5", "0.25", "0.1"):
    for lg in ("190147", "191318", "011449"):
        jobs.append((f"wrep_{lg}_a{arm}_r1", f"{_cp.ISAAC_SCRIPTS}/walkrep_{lg}.npz"))
    for lg in ("181326", "175736", "175932"):
        jobs.append((f"chirp_{lg}_a{arm}_r1", f"{_cp.ROBOT_LOGS}/rl_chirp_20261124_{lg}.npz"))
    for i, (tag, log) in enumerate(jobs[-6:]):
        pass
k = 0
for tag, log in jobs:
    arm = tag.split('_a')[1].split('_')[0]
    j = {"script": "scripts/cheondung_chirp_replay.py",
         "args": ["--task", TASK, "--num_envs", str(len(SETS)), "--viz", "none", "physics=isaacsim_physx", "--log", log,
                  "--sets", "scripts/wrep_sets_r1.json", "--armature_scale", arm, "--tag", tag], "timeout_min": 20}
    json.dump(j, open(f'{_cp.ISAAC_SCRIPTS}/20261207_0430_{k:02d}_{tag}.json', 'w'), indent=1); k += 1
print(k, 'jobs', len(SETS), 'sets')
