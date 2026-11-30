import glob, os, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes, label
from fontTools.ttLib import TTFont
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace") 
from sysfonts import font_files, is_reference_font, n_faces
BASE = os.path.dirname(os.path.abspath(__file__)) 

rng = np.random.default_rng(11)
NEED = "石己巳已"
cands = font_files()  
cands += sorted(glob.glob(os.path.join(BASE, "fonts/node_modules/@fontsource/*/files/*chinese-simplified-400-normal.woff2")))
cands += sorted(glob.glob(os.path.join(BASE, "fonts/node_modules/lxgw-wenkai-webfont/files/lxgwwenkai-regular-subset-*.woff2")))
fonts = {c: [] for c in NEED}
os.makedirs(os.path.join(BASE, "hwfonts2"), exist_ok=True)
for f in cands:
    try:
        if f.lower().endswith((".ttc", ".otc")):
            faces = (0, 2) if is_reference_font(f) else range(n_faces(f)) 
            for idx in faces:
                fonts_cm = TTFont(f, fontNumber=idx).getBestCmap()
                for c in NEED:
                    if ord(c) in fonts_cm: fonts[c].append((f, idx))
        elif f.lower().endswith((".ttf", ".otf")):  
            fonts_cm = TTFont(f).getBestCmap()
            for c in NEED:
                if ord(c) in fonts_cm: fonts[c].append((f, 0))
        else: 
            t = TTFont(f); cm = t.getBestCmap()
            hit = [c for c in NEED if ord(c) in cm]
            if hit:
                dst = os.path.join(BASE, "hwfonts2", "") + os.path.basename(f).replace(".woff2", ".ttf")
                t.flavor = None; t.save(dst)
                for c in hit: fonts[c].append((dst, 0))
    except Exception as e:
        pass
print({c: len(v) for c, v in fonts.items()})


def render(ch, f, idx, size, stroke):
    ft = ImageFont.truetype(f, size, index=idx)
    im = Image.new("L", (128, 128), 0); d = ImageDraw.Draw(im)
    d.text((64, 64), ch, font=ft, fill=255, anchor="mm", stroke_width=stroke, stroke_fill=255)
    return im


def finish(im):
    a = rng.uniform(-12, 12); sh = rng.uniform(-0.25, 0.25); sx, sy = rng.uniform(0.8, 1.2, 2)
    im = im.transform(im.size, Image.AFFINE, (1 / sx, sh, -64 / sx - sh * 64 + 64, 0, 1 / sy, -64 / sy + 64),
                      resample=Image.BILINEAR).rotate(a, resample=Image.BILINEAR)
    return np.asarray(im.resize((64, 64), Image.BILINEAR))


X, y = [], []
n_bai = 0
for f, idx in fonts["石"]:
    for _ in range(40):
        stroke = int(rng.choice([0, 0, 1, 2]))
        im = render("石", f, idx, int(rng.integers(80, 110)), stroke)
        b = np.asarray(im) > 100
        holes = binary_fill_holes(b) & ~b
        lab, n = label(holes)
        if n == 0: continue
        sizes = np.bincount(lab.ravel())[1:]; k = sizes.argmax() + 1
        ys, xs = np.nonzero(lab == k)
        if len(ys) < 30: continue
        ym = int(rng.uniform(0.4, 0.6) * (ys.max() - ys.min()) + ys.min())
        lw = max(2, int(round((b.sum() / max(1, (b.shape[0] * 0.25))) / 10)))  # rough stroke width
        d = ImageDraw.Draw(im)
        d.line([(xs.min() - 2, ym), (xs.max() + 2, ym + rng.integers(-2, 3))], fill=255, width=int(rng.integers(3, 7)) + 2 * stroke)
        X.append(finish(im)); y.append(11); n_bai += 1
n_si = 0
for ch in "己巳已":
    for f, idx in fonts[ch]:
        for _ in range(14):
            stroke = int(rng.choice([0, 0, 1, 2]))
            g = render(ch, f, idx, int(rng.integers(70, 95)), stroke)
            gb = np.asarray(g) > 100
            ys, xs = np.nonzero(gb)
            if len(ys) == 0: continue
            im = Image.new("L", (128, 128), 0)
            shift = int(rng.integers(8, 16))
            im.paste(g.crop((0, 0, 128 - shift, 128)), (shift, 0))
            d = ImageDraw.Draw(im)
            x0 = xs.min() + shift - int(rng.integers(6, 14))
            d.line([(x0, ys.min() + rng.integers(-4, 8)), (x0 + rng.integers(-3, 4), ys.max() + rng.integers(-6, 4))],
                   fill=255, width=int(rng.integers(3, 7)) + 2 * stroke)
            X.append(finish(im)); y.append(4); n_si += 1
X = np.stack(X); y = np.array(y)
print("百 variants", n_bai, "四 variants", n_si)
np.savez_compressed(os.path.join(BASE, "synth_var.npz"), X=X, y=y)
