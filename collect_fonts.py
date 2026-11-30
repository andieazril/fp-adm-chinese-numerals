import glob, os, re, collections, json
from fontTools.ttLib import TTFont
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")  
BASE = os.path.dirname(os.path.abspath(__file__)) 
CH = "零一二三四五六七八九十百千万亿萬億〇"
root = os.path.join(BASE, "fonts", "node_modules")
out = os.path.join(BASE, "hwfonts"); os.makedirs(out, exist_ok=True)
cover = collections.defaultdict(set)
files = glob.glob(root + "/@fontsource/*/files/*.woff2") + glob.glob(root + "/lxgw-wenkai-webfont/**/*.woff2", recursive=True)
for f in files:
    if "italic" in f: continue
    try:
        t = TTFont(f); cm = t.getBestCmap()
    except Exception:
        continue
    has = [c for c in CH if ord(c) in cm]
    if not has: continue
    fam = re.sub(r"-\d+-(\d+)-normal\.woff2$", r"-\1", os.path.basename(f)) if "fontsource" in f else os.path.basename(os.path.dirname(f)) + "-" + re.sub(r"\.\d+\.woff2|\.woff2", "", os.path.basename(f))
    dst = os.path.join(out, os.path.basename(f).replace(".woff2", ".ttf"))
    t.flavor = None; t.save(dst)
    for c in has: cover[fam].add((c, dst))
for k in sorted(cover): print(k, "".join(sorted({c for c, _ in cover[k]}, key=CH.index)))
json.dump({k: sorted(v) for k, v in cover.items()}, open(os.path.join(out, "cover.json"), "w", encoding="utf-8"), ensure_ascii=False)
