"""Stairs-down falls per direction from terrain_eval_<tag>_log.txt (cheondung_stairs_check.py --terrain stairs_down).
Usage: python sd_table.py <tag> [...]     e.g. SD600_fix3_36099 SD600_fix6_38098
Per tag: falls % (robot-weighted) on levels 0-4, 5-6, 7-9 for fwd / back / side and the travel ratio on 7-9."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import cheondung_paths as cp
ROW = re.compile(r'^\s*(\d+)\s+[\d.]+-\s*[\d.]+cm\s+(fwd|back|side)\s+(\d+)\s+(\d+)\s+[\d.-]+\s+[\d.-]+\s+([\d.-]+)')
print('tag                      | fwd falls % L0-4 / L5-6 / L7-9 | back | side | travel ratio L7-9 fwd / back / side')
for tag in sys.argv[1:]:
    p = f'{cp.ISAACLAB}/scripts/terrain_eval_{tag}_log.txt'
    if not os.path.exists(p):
        print(f'{tag:24s} | missing'); continue
    acc = {}
    sect = None
    for line in open(p, encoding='utf-8', errors='replace'):
        if line.startswith('====='):
            sect = line.strip('= \n')
        m = ROW.match(line)
        if m and sect == 'stairs_down':
            L, d, n, fell, ratio = int(m[1]), m[2], int(m[3]), float(m[4]), float(m[5])
            band = 0 if L <= 4 else (1 if L <= 6 else 2)
            a = acc.setdefault((d, band), [0, 0.0, 0.0]); a[0] += n; a[1] += n * fell; a[2] += n * ratio
    def f(d, b):
        a = acc.get((d, b)); return f'{a[1] / a[0]:4.0f}' if a and a[0] else '   -'
    def r(d):
        a = acc.get((d, 2)); return f'{a[2] / a[0]:.2f}' if a and a[0] else '  - '
    print(f'{tag:24s} | {f("fwd", 0)} /{f("fwd", 1)} /{f("fwd", 2)} | {f("back", 0)} /{f("back", 1)} /{f("back", 2)} | {f("side", 0)} /{f("side", 1)} /{f("side", 2)} | {r("fwd")} / {r("back")} / {r("side")}')
