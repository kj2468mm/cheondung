# Round 2: higher armature (not identified by the chirp) with a few damping / delay sets
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import json, copy, sys
sys.path.insert(0, f'{_cp.WREP}')
BASE = {"gain": [1, 1, 1], "viscous": [0.14, 0.44, 0.18], "stiction": [0.3, 0.41, 0.17], "lcoef": [0.65, 0.15, 0.0],
        "backlash": [7.7, 0.7, 5.0], "delay": 1}
def mk(name, g=(1, 1, 1), kd=(1, 1, 1), visc=(1, 1, 1), stic=(1, 1, 1), bl=1.0, delay=1):
    s = copy.deepcopy(BASE); s["name"] = name; s["gain"] = list(g); s["kd"] = list(kd)
    s["viscous"] = [round(v * gg * f, 4) for v, gg, f in zip(BASE["viscous"], g, visc)]
    s["stiction"] = [round(v * gg * f, 4) for v, gg, f in zip(BASE["stiction"], g, stic)]
    s["backlash"] = [b * bl for b in BASE["backlash"]]; s["delay"] = delay
    return s
SETS = [mk("id2"), mk("d2", delay=2), mk("d3", delay=3), mk("d4", delay=4), mk("kd075", kd=(1, .75, .75)),
        mk("kd05", kd=(1, .5, .5)), mk("kd05d3", kd=(1, .5, .5), delay=3), mk("kd075d3", kd=(1, .75, .75), delay=3),
        mk("v15", visc=(1, 1.5, 1.5)), mk("v2", visc=(1, 2, 2)), mk("kd15", kd=(1, 1.5, 1.5)), mk("hk15", g=(1, 1.5, 1.5)),
        mk("bl15", bl=1.5), mk("v15d3", visc=(1, 1.5, 1.5), delay=3), mk("kd05v15", kd=(1, .5, .5), visc=(1, 1.5, 1.5)),
        mk("kd05d6", kd=(1, .5, .5), delay=6)]
json.dump(SETS, open(f'{_cp.ISAAC_SCRIPTS}/wrep_sets_r2.json', 'w'), indent=1)
TASK = "Isaac-Velocity-Rough-StudentS2R5-Cheondung"
k = 0
for arm in ("1.0", "1.5", "2.5"):
    for lg in ("190147", "191318", "011449"):
        tag, log = f"wrep_{lg}_a{arm}_r2", f"{_cp.ISAAC_SCRIPTS}/walkrep_{lg}.npz"
        j = {"script": "scripts/cheondung_chirp_replay.py", "args": ["--task", TASK, "--num_envs", str(len(SETS)), "--viz", "none",
             "physics=isaacsim_physx", "--log", log, "--sets", "scripts/wrep_sets_r2.json", "--armature_scale", arm, "--tag", tag], "timeout_min": 20}
        json.dump(j, open(f'{_cp.ISAAC_SCRIPTS}/20261207_0450_{k:02d}_{tag}.json', 'w'), indent=1); k += 1
for arm in ("1.0", "1.5", "2.5", "0.5"):
    for lg in ("181326", "175736", "175932"):
        tag, log = f"chirp_{lg}_a{arm}_r2", f"{_cp.ROBOT_LOGS}/rl_chirp_20261124_{lg}.npz"
        j = {"script": "scripts/cheondung_chirp_replay.py", "args": ["--task", TASK, "--num_envs", str(len(SETS)), "--viz", "none",
             "physics=isaacsim_physx", "--log", log, "--sets", "scripts/wrep_sets_r2.json", "--armature_scale", arm, "--tag", tag], "timeout_min": 20}
        json.dump(j, open(f'{_cp.ISAAC_SCRIPTS}/20261207_0451_{k:02d}_{tag}.json', 'w'), indent=1); k += 1
print(k)
