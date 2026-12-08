import glob
import os
import sys

from PIL import Image, ImageDraw

src, out, cols = sys.argv[1], sys.argv[2], int(sys.argv[3])
key = sys.argv[4] if len(sys.argv) > 4 else ""
fs = []
for f in sorted(glob.glob(os.path.join(src, "**", "*"), recursive=True)):
    g = f.replace(os.sep, "/")
    if g.lower().endswith((".png", ".jpg")) and key in g:
        fs.append(f)
W, H = 300, 230
rows = (len(fs) + cols - 1) // cols
sh = Image.new("RGB", (cols * W, rows * H), "white")
d = ImageDraw.Draw(sh)
for i, f in enumerate(fs):
    x, y = (i % cols) * W, (i // cols) * H
    try:
        im = Image.open(f).convert("RGB")
        im.thumbnail((W - 6, H - 22))
        sh.paste(im, (x + 3, y + 18))
    except Exception:
        pass
    d.text((x + 3, y + 3), os.path.basename(f)[:44], fill="black")
sh.save(out)
print(len(fs), sh.size)
