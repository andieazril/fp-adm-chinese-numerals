import numpy as np
from PIL import Image
from skimage.morphology import skeletonize, dilation, disk
from skimage.filters import threshold_otsu

S = 64     
BOX = 52   

def crop_scale(a, box=BOX, size=S):
    """a: uint8 HxW white-on-black. -> float32 size x size, char fit into box, centered."""
    a = a.astype(np.float32)
    mx = a.max()
    if mx <= 0:
        return np.zeros((size, size), np.float32)
    a = a / mx
    ink = a > 0.25
    ys, xs = np.nonzero(ink)
    if len(ys) < 3:
        return np.zeros((size, size), np.float32)
    y0, y1 = np.percentile(ys, [0.5, 99.5]).astype(int)
    x0, x1 = np.percentile(xs, [0.5, 99.5]).astype(int)
    c = a[y0:y1 + 1, x0:x1 + 1]
    h, w = c.shape
    sc = box / max(h, w)
    nh, nw = max(1, round(h * sc)), max(1, round(w * sc))
    c = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR), np.float32) / 255
    out = np.zeros((size, size), np.float32)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = c
    return out


def thin_thick(a, width=2):
    """Skeletonize then dilate to fixed stroke width -> removes pen-thickness differences."""
    if a.max() <= 0:
        return a
    try:
        t = threshold_otsu(a)
    except ValueError:
        t = 0.5
    b = a > max(t, 0.2)
    sk = skeletonize(b)
    d = dilation(sk, disk(width)).astype(np.float32)
    img = Image.fromarray((d * 255).astype(np.uint8)).filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(0.8))
    return np.asarray(img, np.float32) / 255


def normalize_all(X, skel=False):
    out = []
    for a in X:
        b = crop_scale(a)
        if skel:
            b = thin_thick(b)
        out.append(b)
    return np.stack(out).astype(np.float32)
