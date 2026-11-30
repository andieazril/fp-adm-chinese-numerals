"""Cari font CJK sistem secara lintas-OS (Windows / Linux / macOS).

Urutan prioritas:
  1. folder  <project>/sysfonts/   -> kalau berisi font, HANYA ini yang dipakai
     (taruh NotoSansCJK-*.ttc, NotoSerifCJK-*.ttc, wqy-zenhei.ttc di sini untuk hasil
      yang persis sama dengan submission asli)
  2. Linux  : /usr/share/fonts/opentype/noto/*CJK*.ttc + WenQuanYi Zen Hei
  3. Windows: C:\\Windows\\Fonts dan %LOCALAPPDATA%\\Microsoft\\Windows\\Fonts
  4. macOS  : /System/Library/Fonts, /Library/Fonts, ~/Library/Fonts
Pada (3) dan (4) hanya face yang memuat ke-15 karakter angka yang dipakai.
"""
import glob, os
from fontTools.ttLib import TTFont, TTCollection

BASE = os.path.dirname(os.path.abspath(__file__))
DIGITS = "零一二三四五六七八九十百千万亿"
EXT = (".ttf", ".ttc", ".otf", ".otc")


def _list(d):
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def is_reference_font(path):
    """Noto CJK / WenQuanYi: font yang dipakai waktu membuat submission asli."""
    n = os.path.basename(path).lower()
    return ("cjk" in n and n.startswith("noto")) or n.startswith("wqy")


def n_faces(path):
    if path.lower().endswith((".ttc", ".otc")):
        try:
            return len(TTCollection(path, lazy=True).fonts)
        except Exception:
            return 0
    return 1


def cmap(path, idx=0):
    try:
        return TTFont(path, fontNumber=idx, lazy=True).getBestCmap() or {}
    except Exception:
        return {}


def has_chars(path, idx, chars):
    cm = cmap(path, idx)
    return all(ord(c) in cm for c in chars)


def font_files():
    own = _list(os.path.join(BASE, "sysfonts"))
    if own:
        return own
    linux = sorted(glob.glob("/usr/share/fonts/opentype/noto/*CJK*.ttc")) + sorted(glob.glob("/usr/share/fonts/truetype/wqy/*.ttc"))
    if linux:
        return linux
    files = []
    if os.name == "nt":
        win = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        user = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts")
        files = _list(win) + _list(user)
    return [f for f in files if any(has_chars(f, i, DIGITS) for i in range(n_faces(f)))]


if __name__ == "__main__":
    fs = font_files()
    print(len(fs), "file font CJK ditemukan:")
    for f in fs:
        print("  ", f)
