"""Side-by-side table of cheondung_stairs_check logs (scripts/terrain_eval_<tag>_log.txt).

Usage: python eval_table.py <terrain> <dir fwd|back|side> label=tag [label=tag ...]
Per level: step size, then for each tag fell %, climb in steps, ratio (achieved / commanded travel), leg hit %.
Last line: the script's own "all levels" summary of each tag.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import re
import sys

LOGS = _cp.ISAACLAB + "/scripts"
ROW = re.compile(r"^\s*(\d)\s+([\d.]+-\s*[\d.]+\s*\w*|-)\s+(fwd|back|side)\s+(\d+)\s+(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+|nan)\s+(-?[\d.]+)\s+"
                 r"(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)")


def load(tag):
    out, summ, cur = {}, {}, None
    for line in open(f"{LOGS}/terrain_eval_{tag}_log.txt", encoding="utf-8", errors="ignore"):
        m = re.match(r"^===== (\w+) =====", line)
        if m:
            cur = m.group(1)
            continue
        m = ROW.match(line)
        if m and cur:
            lv, size, d, n, fell, cm, steps, ratio, up, down, stumble, leg = m.groups()
            out[(cur, d, int(lv))] = dict(size=size, n=int(n), fell=float(fell), cm=float(cm),
                                          steps=float(steps), ratio=float(ratio), leg=float(leg))
            continue
        m = re.match(r"^\[(\w+) (\w+)\s*\] all levels: (.*)", line)
        if m:
            summ[(m.group(1), m.group(2))] = m.group(3).strip()
    return out, summ


def main():
    terrain, d = sys.argv[1], sys.argv[2]
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    data = [(lab, *load(tag)) for lab, tag in pairs]
    print(f"{terrain} {d}:  per tag = fell % / climb steps / ratio / leg hit %")
    print(f"{'lv':>2} {'size':>13} " + " ".join(f"{lab:>24s}" for lab, _, _ in data))
    for lv in range(10):
        cells, size = [], "-"
        for _, rows, _ in data:
            r = rows.get((terrain, d, lv))
            if r is None:
                cells.append(f"{'-':>24s}")
                continue
            size = r["size"]
            cells.append(f"{r['fell']:5.0f} {r['steps']:5.1f} {r['ratio']:5.2f} {r['leg']:5.1f}".rjust(24))
        print(f"{lv:2d} {size:>13} " + " ".join(cells))
    for lab, _, summ in data:
        print(f"  {lab}: {summ.get((terrain, d), '-')}")


if __name__ == "__main__":
    main()
