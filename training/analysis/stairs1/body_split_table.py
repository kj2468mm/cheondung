"""Side-by-side "body contact split" table of cheondung_stairs_check logs (rows starting with "B").

Usage: python body_split_table.py <terrain> <dir fwd|back|side> label=tag [label=tag ...]
Per level and tag: tip % (tipped over) / touch % (body touched while upright) / long % (unbroken body contact
> 1 s while upright) / fail % (tipped or long = StairsT3 rule) / mean body contact time of the upright robots [s],
then climb in steps and ratio from the main table. Needs logs written by the eval script of 2026-12-17 23:45 or later.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import re
import sys

LOGS = _cp.ISAACLAB + "/scripts"
BROW = re.compile(r"^B\s+(\d)\s+(.+?)\s+(fwd|back|side)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+|nan)\s*$")
ROW = re.compile(r"^\s*(\d)\s+([\d.]+-\s*[\d.]+\s*\w*|-)\s+(fwd|back|side)\s+(\d+)\s+(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+|nan)\s+(-?[\d.]+)\s+")


def load(tag):
    out, main, summ, cur = {}, {}, {}, None
    for line in open(f"{LOGS}/terrain_eval_{tag}_log.txt", encoding="utf-8", errors="ignore"):
        m = re.match(r"^===== (\w+) =====", line)
        if m:
            cur = m.group(1)
            continue
        m = BROW.match(line)
        if m and cur:
            lv, size, d, n, tip, touch, lng, fail, ts = m.groups()
            out[(cur, d, int(lv))] = dict(size=size.strip(), tip=int(tip), touch=int(touch), long=int(lng),
                                          fail=int(fail), ts=float(ts))
            continue
        m = ROW.match(line)
        if m and cur:
            lv, size, d, n, fell, cm, steps, ratio = m.groups()
            main[(cur, d, int(lv))] = dict(fell=float(fell), steps=float(steps), ratio=float(ratio))
            continue
        m = re.match(r"^\[(\w+) (\w+)\s*\] body split: (.*)", line)
        if m:
            summ[(m.group(1), m.group(2))] = m.group(3).strip()
    return out, main, summ


def main():
    terrain, d = sys.argv[1], sys.argv[2]
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    data = [(lab, *load(tag)) for lab, tag in pairs]
    print(f"{terrain} {d}:  per tag = tip % / touch % / long % / fail % / touch s | climb steps / ratio")
    print(f"{'lv':>2} {'size':>13} " + " ".join(f"{lab:>40s}" for lab, *_ in data))
    for lv in range(10):
        cells, size = [], "-"
        for _, rows, mrows, _ in data:
            r, m = rows.get((terrain, d, lv)), mrows.get((terrain, d, lv))
            if r is None or m is None:
                cells.append(f"{'-':>40s}")
                continue
            size = r["size"]
            cells.append(f"{r['tip']:4d} {r['touch']:4d} {r['long']:4d} {r['fail']:4d} {r['ts']:5.2f} | "
                         f"{m['steps']:4.1f} {m['ratio']:5.2f}".rjust(40))
        print(f"{lv:2d} {size:>13} " + " ".join(cells))
    for lab, _, _, summ in data:
        print(f"  {lab}: {summ.get((terrain, d), '-')}")


if __name__ == "__main__":
    main()
