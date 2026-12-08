"""Where the analysis scripts find their data. Nothing machine-specific is written in the scripts themselves.

Each location is taken from, in this order:
  1. an environment variable (CHEONDUNG_ISAACLAB, CHEONDUNG_ROBOT_LOGS, CHEONDUNG_CACHE),
  2. the file paths_local.json next to this module (not in git; copy paths_local.example.json and edit it),
  3. a default relative to this folder / the home folder.

    ISAACLAB     Isaac Lab checkout (default: ~/IsaacLab)
    ROBOT_LOGS   robot logs rl_log_*.npz, rl_chirp_*.npz (default: <this folder>/../data/robot_logs)
    CACHE        scratch files written by the scripts (default: <this folder>/../cache)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
_local = {}
_f = os.path.join(HERE, "paths_local.json")
if os.path.exists(_f):
    with open(_f, encoding="utf-8") as _h:
        _local = json.load(_h)


def _get(env, key, default):
    return (os.environ.get(env) or _local.get(key) or default).replace("\\", "/").rstrip("/")


ISAACLAB = _get("CHEONDUNG_ISAACLAB", "isaaclab", os.path.join(os.path.expanduser("~"), "IsaacLab"))
ROBOT_LOGS = _get("CHEONDUNG_ROBOT_LOGS", "robot_logs", HERE + "/../data/robot_logs")
CACHE = _get("CHEONDUNG_CACHE", "cache", HERE + "/../cache")

ISAAC_SCRIPTS = ISAACLAB + "/scripts"
ISAAC_CFG = ISAACLAB + "/source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/cheondung"
AUTOQ = ISAAC_SCRIPTS + "/autoq"
LOGAN = HERE + "/logan"
WREP = HERE + "/wrep"
