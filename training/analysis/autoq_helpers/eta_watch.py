"""Show the autoq queue with an ETA for the running job and for the whole queue. Read-only.

Run: python autoq_helpers/eta_watch.py [resync seconds, default 20]
The screen is redrawn every second with the ETA counted down; every resync period (and at once when the job, the
runner state or the pending count changes) the ETA is corrected from the files.
Training jobs: ETA from the rsl_rl log ("Learning iteration a/b", "ETA: h:mm:ss").
Other jobs: ETA from the duration of the last finished job of the same kind (autoq/done/*.json "seconds").
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import datetime as dt
import glob
import json
import os
import re
import sys
import time

Q = f"{_cp.AUTOQ}"
KINDS = ("smoke", "train", "simlog", "terrainM", "pushM", "terrain8", "push8")
DEFAULT_S = {"smoke": 60, "train": 6300, "simlog": 210, "terrainM": 65, "pushM": 65, "terrain8": 65, "push8": 55}


def kind_of(name):
    for k in KINDS:
        if f"_{k}_" in name or name.endswith(f"_{k}"):
            return k
    return "other"


def known_durations():
    out = {}
    for p in sorted(glob.glob(f"{Q}/done/*.json"), key=os.path.getmtime):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("returncode") == 0 and "seconds" in d:
            k = kind_of(os.path.basename(p)[:-5])
            if k == "train" and d["seconds"] < 600:
                continue
            out[k] = d["seconds"]
    return out


def log_tail(job, n=30000):
    p = f"{Q}/logs/{job}.txt"
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n))
        return f.read().decode("utf-8", "replace")


def hms(s):
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def train_eta(job):
    t = log_tail(job)
    it = re.findall(r"Learning iteration (\d+)/(\d+)", t)
    eta = re.findall(r"ETA: (\d+):(\d+):(\d+)", t)
    if not it or not eta:
        return None, ""
    a, b = map(int, it[-1])
    h, m, s = map(int, eta[-1])
    return h * 3600 + m * 60 + s, f"iteration {a}/{b}"


def read_status():
    try:
        return json.load(open(f"{Q}/status.json"))
    except Exception:
        return None


def sync(st):
    """Full read (status + training log + done durations): the state the 1 s countdown starts from."""
    dur = dict(DEFAULT_S, **known_durations())
    snap = dict(t=time.monotonic(), state=st.get("state"), job=st.get("job"), started=st.get("started"), left=0.0, note="")
    job = snap["job"]
    if job:
        el = (dt.datetime.now() - dt.datetime.fromisoformat(snap["started"])).total_seconds()
        k = kind_of(job)
        left, note = train_eta(job) if k == "train" else (None, "")
        if left is None:
            left = max(0, dur.get(k, 120) - el)
            note = (note + " estimate from last run").strip()
        snap.update(left=float(left), note=note)
    pend = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{Q}/pending/*.json"))
    snap["pend"] = [(n, dur.get(kind_of(n), 120)) for n in pend]
    done = sorted(glob.glob(f"{Q}/done/*.json"), key=os.path.getmtime)
    snap["last"] = os.path.basename(done[-1])[:-5] if done else "-"
    return snap


def render(snap):
    now = dt.datetime.now()
    lines = [f"cheondung autoq   {now:%m-%d %H:%M:%S}   runner: {snap['state']}", ""]
    t_end = now
    job = snap["job"]
    if job:
        el = (now - dt.datetime.fromisoformat(snap["started"])).total_seconds()
        left = max(0.0, snap["left"] - (time.monotonic() - snap["t"]))
        t_end = now + dt.timedelta(seconds=left)
        lines.append(f"RUNNING  {job}")
        lines.append(f"         elapsed {hms(el)}   left {hms(left)}   ends {t_end:%H:%M}   {snap['note']}")
    else:
        lines.append("RUNNING  (nothing)")
    lines.append("")
    lines.append(f"PENDING  {len(snap['pend'])} job(s)")
    for name, s in snap["pend"]:
        t_end = t_end + dt.timedelta(seconds=s + 5)
        lines.append(f"         {name:<48} ~{hms(s)}   ends {t_end:%H:%M}")
    lines.append("")
    if job or snap["pend"]:
        lines.append(f"QUEUE DONE AT  {t_end:%m-%d %H:%M}   (in {hms((t_end - now).total_seconds())})")
    else:
        lines.append(f"QUEUE EMPTY   last finished: {snap['last']}")
    return lines


def main():
    """Redraw every second (countdown only); re-read the log every `period` s or at once when the job changes."""
    period = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    os.system("")  # enables ANSI escapes in the Windows console
    snap = None
    sys.stdout.write("\x1b[2J")
    while True:
        st = read_status()
        if st is not None:
            n_pend = len(glob.glob(f"{Q}/pending/*.json"))
            changed = snap is None or st.get("job") != snap["job"] or st.get("state") != snap["state"] or n_pend != len(snap["pend"])
            if changed or time.monotonic() - snap["t"] >= period:
                snap = sync(st)
        lines = render(snap) if snap else ["cannot read status.json"]
        sys.stdout.write("\x1b[H" + "".join(line + "\x1b[K\n" for line in lines) + "\x1b[J")
        sys.stdout.flush()
        if "--once" in sys.argv:
            return
        time.sleep(1.0)


if __name__ == "__main__":
    main()
