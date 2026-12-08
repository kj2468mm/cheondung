"""Job queue runner for Cheondung sim tests (runs on the training PC, one job at a time).

Claude writes job files into scripts/autoq/pending/<id>.json; this runner executes them in name order from the
IsaacLab folder and writes the console output to scripts/autoq/logs/<id>.txt and a result record to
scripts/autoq/done/<id>.json (return code, start / end time). scripts/autoq/status.json is rewritten every poll
(heartbeat, current job, queue length) so the progress can be checked remotely.

Only whitelisted scripts can run, as an argument list (no shell):
    scripts/cheondung_sim_log.py, scripts/cheondung_chirp_replay.py, scripts/cheondung_terrain_check.py,
    scripts/cheondung_stairs_check.py, scripts/cheondung_hold_replay.py, scripts/cheondung_export_policy.py,
    scripts/cheondung_make_tilt_init.py, scripts/cheondung_tilt_eval.py,
    scripts/cheondung_keyboard.py (interactive viewer with --viz kit: the window opens on this PC; close it to end),
    scripts/cheondung_emote_eval.py
    scripts/reinforcement_learning/train.py  smoke test (--max_iterations <= 50), or a full training run when the
        job carries "full_train": true - Claude queues those only when KJ asks for the training in the chat
Each job: {"script": "<one of the above>", "args": ["--task", "...", ...], "timeout_min": 60 (optional, max 720)}
A job that reaches timeout_min is stopped with its whole process tree (also used as a planned stop time for a
training run: rsl_rl keeps the checkpoints saved every save_interval iterations).
The runner restarts itself between jobs when this file changes (updates need no manual restart).
Arguments may only contain letters, digits and _ - . = , : / \\ (paths, numbers, task names).

Start (separate PowerShell window, leave it open):
    cd C:\\IsaacLab
    uv run python scripts/cheondung_autoq.py
Stop: create the file scripts/autoq/STOP (or Ctrl+C); a running job is finished first when STOP is used.
Kill the running job: create the file scripts/autoq/KILL (the job is stopped with its process tree within ~5 s,
returncode "killed"; the runner then continues with the queue). Used when KJ asks to stop a running job.
A job interrupted by Ctrl+C is not restarted on the next start (moved to rejected/).
"""

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # IsaacLab folder
Q = os.path.join(ROOT, "scripts", "autoq")
DIRS = {k: os.path.join(Q, k) for k in ("pending", "running", "done", "logs", "rejected")}
WHITELIST = {
    "scripts/cheondung_sim_log.py",
    "scripts/cheondung_chirp_replay.py",
    "scripts/cheondung_terrain_check.py",
    "scripts/cheondung_stairs_check.py",
    "scripts/cheondung_hold_replay.py",
    "scripts/cheondung_export_policy.py",
    "scripts/cheondung_make_tilt_init.py",
    "scripts/cheondung_tilt_eval.py",
    "scripts/cheondung_keyboard.py",
    "scripts/cheondung_emote_eval.py",
    "scripts/reinforcement_learning/train.py",
}
TRAIN = "scripts/reinforcement_learning/train.py"
ARG_RE = re.compile(r"^[A-Za-z0-9_\-.=,:/\\]+$")
POLL_S = 10.0


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _status(state, job=None, extra=None):
    pend = sorted(f for f in os.listdir(DIRS["pending"]) if f.endswith(".json"))
    st = {"time": _now(), "state": state, "job": job, "pending": pend, "pid": os.getpid()}
    if extra:
        st.update(extra)
    tmp = os.path.join(Q, "status.tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, os.path.join(Q, "status.json"))


def _check(job):
    script = job.get("script")
    if script not in WHITELIST:
        return f"script not allowed: {script}"
    args = job.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) and ARG_RE.match(a) for a in args):
        return f"bad arguments: {args}"
    if script == TRAIN and not job.get("full_train", False):
        if "--max_iterations" not in args:
            return "train.py needs --max_iterations (smoke test only)"
        try:
            n = int(args[args.index("--max_iterations") + 1])
        except (ValueError, IndexError):
            return "bad --max_iterations"
        if n > 50:
            return "train.py smoke test limited to --max_iterations <= 50"
    return None


def _run(name):
    src = os.path.join(DIRS["pending"], name)
    run = os.path.join(DIRS["running"], name)
    os.replace(src, run)
    jid = name[:-5]
    try:
        with open(run) as f:
            job = json.load(f)
    except Exception as e:  # noqa: BLE001
        os.replace(run, os.path.join(DIRS["rejected"], name))
        print(f"[{_now()}] {jid}: unreadable job ({e})")
        return
    err = _check(job)
    if err:
        job["error"] = err
        with open(os.path.join(DIRS["rejected"], name), "w") as f:
            json.dump(job, f, indent=1)
        os.remove(run)
        print(f"[{_now()}] {jid}: rejected - {err}")
        return
    cmd = ["uv", "run", "--extra", "isaacsim", "python", job["script"]] + job.get("args", [])
    timeout = min(float(job.get("timeout_min", 60)), 720.0) * 60.0
    log_path = os.path.join(DIRS["logs"], jid + ".txt")
    t0 = time.time()
    rec = dict(job, id=jid, start=_now(), cmd=" ".join(cmd))
    print(f"[{_now()}] {jid}: start  {' '.join(cmd)}")
    _status("running", jid, {"started": rec["start"]})
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        # UTF-8 console: Isaac Lab prints box-drawing characters that the Windows cp949 codec cannot encode
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        p = None
        try:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            kill_file = os.path.join(Q, "KILL")
            if os.path.exists(kill_file):
                os.remove(kill_file)  # a stale request must not kill this new job
            rc = None
            while rc is None:
                try:
                    rc = p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    killed = os.path.exists(kill_file)
                    if killed or time.time() - t0 > timeout:
                        if killed:
                            os.remove(kill_file)
                        # kill the whole tree (uv -> python -> kit); killing uv alone leaves the python child running
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                        else:
                            p.kill()
                        p.wait()
                        rc = "killed" if killed else "timeout"
        except Exception as e:  # noqa: BLE001
            rc = f"error: {e}"
    rec.update(end=_now(), seconds=round(time.time() - t0, 1), returncode=rc)
    with open(os.path.join(DIRS["done"], name), "w") as f:
        json.dump(rec, f, indent=1)
    os.remove(run)
    print(f"[{_now()}] {jid}: end    rc={rc}  {rec['seconds']} s")


def main():
    me, my_mtime = os.path.abspath(__file__), os.path.getmtime(os.path.abspath(__file__))
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)
    # a job left in running/ was interrupted (Ctrl+C, crash, reboot): it is NOT restarted (an interrupted training
    # run would start again from its first checkpoint); it goes to rejected/ and can be queued again by hand
    for f in os.listdir(DIRS["running"]):
        os.replace(os.path.join(DIRS["running"], f), os.path.join(DIRS["rejected"], f))
        print(f"[{_now()}] {f[:-5]}: interrupted earlier, moved to rejected (not restarted)")
    print(f"[{_now()}] autoq runner in {ROOT}, queue {Q} (stop: create {os.path.join(Q, 'STOP')})")
    while True:
        if os.path.exists(os.path.join(Q, "STOP")):
            os.remove(os.path.join(Q, "STOP"))
            _status("stopped")
            print(f"[{_now()}] stopped")
            return
        if os.path.getmtime(me) != my_mtime:
            print(f"[{_now()}] runner file changed, restarting")
            _status("restarting")
            sys.stdout.flush()
            p = subprocess.run([sys.executable, me] + sys.argv[1:])
            sys.exit(p.returncode)
        pend = sorted(f for f in os.listdir(DIRS["pending"]) if f.endswith(".json")
                      and time.time() - os.path.getmtime(os.path.join(DIRS["pending"], f)) > 3.0)  # fully written
        if pend:
            _run(pend[0])
        else:
            _status("idle")
            time.sleep(POLL_S)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _status("stopped")
        sys.exit(0)
