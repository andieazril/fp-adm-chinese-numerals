import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace") 
BASE = os.path.dirname(os.path.abspath(__file__)) 
rng = np.random.default_rng(7)
cov = json.load(open(os.path.join(BASE, "hwfonts", "cover.json"), encoding="utf-8"))
LAB = {c: i for i, c in enumerate("零一二三四五六七八九十百千万亿")}
LAB.update({"萬": 13, "億": 14, "〇": 0})

# family -> {char: file}; merge lxgw subsets per weight
fam = {}
for k, v in cov.items():
    if k.endswith(".woff2"):
        continue  # duplicate unicode-range bundles
    key = k.rsplit("-subset", 1)[0] if k.startswith("files-") else k
    for c, f in v:
        fam.setdefault(key, {})[c] = f
REPS = {"liu-jian-mao-cao-400": 70, "zhi-mang-xing-400": 50, "long-cang-400": 40, "ma-shan-zheng-400": 40}
X, y = [], []
for key, m in fam.items():
    if "sans-tc" in key or "serif-tc" in key:
        if not key.endswith(("-400", "-700", "-900", "-200")):
            continue
        m = {c: f for c, f in m.items() if c in "萬億"}; reps = 25
    elif "lxgw" in key:
        reps = 12
    else:
        reps = REPS.get(key, 20)
    for c, f in m.items():
        if c not in LAB:
            continue
        r = reps * (2 if c in "萬億" and reps < 25 else 1)
        for _ in range(r):
            ft = ImageFont.truetype(f, int(rng.integers(40, 64)))
            im = Image.new("L", (112, 112), 0); d = ImageDraw.Draw(im)
            d.text((56 + rng.integers(-5, 6), 56 + rng.integers(-5, 6)), c, font=ft, fill=255, anchor="mm",
                   stroke_width=int(rng.choice([0, 0, 1, 2, 3])), stroke_fill=255)
            a = rng.uniform(-12, 12); sh = rng.uniform(-0.25, 0.25); sx, sy = rng.uniform(0.75, 1.25, 2)
            im = im.transform(im.size, Image.AFFINE, (1 / sx, sh, -56 / sx - sh * 56 + 56, 0, 1 / sy, -56 / sy + 56),
                              resample=Image.BILINEAR).rotate(a, resample=Image.BILINEAR)
            im = im.resize((64, 64), Image.BILINEAR)
            X.append(np.asarray(im)); y.append(LAB[c])
X = np.stack(X); y = np.array(y)
print(X.shape, np.bincount(y, minlength=15))
np.savez_compressed(os.path.join(BASE, "synth_hw.npz"), X=X, y=y)
