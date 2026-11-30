import glob, numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace") 
from sysfonts import font_files, is_reference_font, n_faces, cmap
BASE = os.path.dirname(os.path.abspath(__file__))  
rng = np.random.default_rng(0)
CH = list("零一二三四五六七八九十百千万亿")
extra = [("萬", 13), ("億", 14), ("〇", 0)]
fonts = []
covered = {}  # (file, face) -> set karakter yang ada (None = font referensi, dianggap lengkap)
for f in font_files():
    if is_reference_font(f):  # Noto CJK / WenQuanYi: pilih face SC/TC/HK/JP seperti submission asli
        for idx in range(0, 10):
            try:
                ft = ImageFont.truetype(f, 48, index=idx)
            except Exception:
                break
            fam = ft.getname()
            if any(k in fam[0] for k in ("SC", "TC", "HK", "JP", "Zen", "Micro")):
                fonts.append((f, idx)); covered[(f, idx)] = None
    else:  # font lain (mis. Windows): pakai setiap face yang punya ke-15 angka
        for idx in range(n_faces(f)):
            cm = cmap(f, idx)
            if all(ord(c) in cm for c in CH):
                fonts.append((f, idx)); covered[(f, idx)] = {chr(k) for k in cm}
print(len(fonts), "font faces")
X, y = [], []
items = [(c, i) for i, c in enumerate(CH)] + extra
for ch, lab in items:
    reps = 10 if ch in "萬億" else 4
    if ch == "〇": reps = 1
    for f, idx in fonts:
        if covered[(f, idx)] is not None and ch not in covered[(f, idx)]:
            continue  # font tidak punya karakter ini (mis. 萬/億 di font khusus SC)
        for _ in range(reps):
            ft = ImageFont.truetype(f, int(rng.integers(36, 56)), index=idx)
            im = Image.new("L", (96, 96), 0); d = ImageDraw.Draw(im)
            d.text((48 + rng.integers(-4, 5), 48 + rng.integers(-4, 5)), ch, font=ft, fill=255, anchor="mm")
            im = im.rotate(float(rng.uniform(-10, 10)), resample=Image.BILINEAR).crop((16, 16, 80, 80))
            X.append(np.asarray(im)); y.append(lab)
X = np.stack(X); y = np.array(y)
print(X.shape, np.bincount(y))
np.savez_compressed(os.path.join(BASE, "synth.npz"), X=X, y=y)
