import argparse, time, math, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from norm import normalize_all

ap = argparse.ArgumentParser()
ap.add_argument("--skel", type=int, default=1)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--holdout", type=int, default=0, help="#writers held out for internal check")
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--pseudo", default="", help="npz with test pseudo labels (idx, label)")
ap.add_argument("--out", default="m0")
ap.add_argument("--synth", type=float, default=0)
ap.add_argument("--synth2", type=float, default=0)
ap.add_argument("--synth3", type=float, default=0)
args = ap.parse_args()
log = open(f"log_{args.out}.txt", "w", encoding="utf-8")
torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.set_num_threads(max(1, min(8, os.cpu_count() or 2))) 

d = np.load("data.npz")
cache = f"norm_s{args.skel}.npz"
try:
    c = np.load(cache); Xn, Xtn = c["Xn"], c["Xtn"]
except FileNotFoundError:
    Xn = normalize_all(d["X"], bool(args.skel)); Xtn = normalize_all(d["Xt"], bool(args.skel))
    np.savez_compressed(cache, Xn=Xn, Xtn=Xtn)
y, w = d["y"], d["w"]

tr = np.ones(len(y), bool)
if args.holdout:
    hv = np.random.default_rng(123).choice(np.unique(w), args.holdout, replace=False)
    tr = ~np.isin(w, hv)
Xtr, ytr = Xn[tr], y[tr]
for fn, frac, sd_seed in (("synth.npz", args.synth, 1), ("synth_hw.npz", args.synth2, 2), ("synth_var.npz", args.synth3, 3)):
    if frac:
        sd = np.load(fn); keep = np.random.default_rng(sd_seed).random(len(sd["y"])) < frac
        Xs = normalize_all(sd["X"][keep], bool(args.skel))
        Xtr = np.concatenate([Xtr, Xs]); ytr = np.concatenate([ytr, sd["y"][keep]])
        print(fn, "added", keep.sum(), flush=True)
if args.pseudo:
    p = np.load(args.pseudo)
    Xtr = np.concatenate([Xtr] + [Xtn[p["idx"]]] * 2); ytr = np.concatenate([ytr] + [p["label"]] * 2)
    print("pseudo added", len(p["idx"]))
Xtr = torch.tensor(Xtr)[:, None]; ytr = torch.tensor(ytr).long()


def augment(x):
    B = x.shape[0]
    # thickness: random dilate / erode / none
    r = torch.rand(B)
    dil = F.max_pool2d(x, 3, 1, 1); ero = -F.max_pool2d(-x, 3, 1, 1)
    dil2 = F.max_pool2d(x, 5, 1, 2)
    m = lambda cond: cond.float().view(B, 1, 1, 1)
    x = x * m(r < .4) + dil * m((r >= .4) & (r < .7)) + dil2 * m((r >= .7) & (r < .85)) + ero * m(r >= .85)
    # affine
    ang = (torch.rand(B) * 2 - 1) * math.radians(15)
    sh = (torch.rand(B) * 2 - 1) * 0.3
    sx = 0.8 + torch.rand(B) * 0.35; sy = 0.8 + torch.rand(B) * 0.35
    tx = (torch.rand(B) * 2 - 1) * 0.1; ty = (torch.rand(B) * 2 - 1) * 0.1
    cos, sin = torch.cos(ang), torch.sin(ang)
    A = torch.zeros(B, 2, 3)
    A[:, 0, 0] = cos / sx; A[:, 0, 1] = (-sin + sh) / sx; A[:, 0, 2] = tx
    A[:, 1, 0] = sin / sy; A[:, 1, 1] = cos / sy; A[:, 1, 2] = ty
    grid = F.affine_grid(A, x.shape, align_corners=False)
    # elastic
    disp = torch.randn(B, 2, 8, 8) * 0.04 * (torch.rand(B, 1, 1, 1) < 0.7)
    disp = F.interpolate(disp, size=x.shape[-2:], mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    x = F.grid_sample(x, grid + disp, align_corners=False, padding_mode="zeros")
    # blur
    rb = (torch.rand(B) < 0.3).float().view(B, 1, 1, 1)
    k = torch.tensor([1., 4., 6., 4., 1.]); k = (k[:, None] * k[None]) / 256
    xb = F.conv2d(x, k.view(1, 1, 5, 5), padding=2)
    x = x * (1 - rb) + xb * rb
    # contrast + noise
    x = x * (0.7 + 0.3 * torch.rand(B, 1, 1, 1))
    x = x + torch.randn_like(x) * 0.05 * torch.rand(B, 1, 1, 1)
    # random erasing (small)
    for i in torch.nonzero(torch.rand(B) < 0.2).flatten().tolist():
        h, ww = np.random.randint(6, 16, 2); y0, x0 = np.random.randint(0, 64 - 16, 2)
        x[i, :, y0:y0 + h, x0:x0 + ww] = 0
    return x.clamp(0, 1)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(s, c=32):
        super().__init__()
        s.f = nn.Sequential(block(1, c), nn.MaxPool2d(2), block(c, 2 * c), nn.MaxPool2d(2),
                            block(2 * c, 4 * c), nn.MaxPool2d(2), block(4 * c, 8 * c),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(8 * c, 15))

    def forward(s, x):
        return s.f(x)


net = Net(args.width)
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=5e-4)
bs = 128
steps = args.epochs * math.ceil(len(ytr) / bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.15)


@torch.no_grad()
def predict(X, tta=True):
    net.eval(); out = []
    for i in range(0, len(X), 512):
        xb = torch.tensor(X[i:i + 512])[:, None]
        p = F.softmax(net(xb), 1)
        if tta:
            p = p + F.softmax(net(F.max_pool2d(xb, 3, 1, 1)), 1)
            p = p + F.softmax(net(-F.max_pool2d(-xb, 3, 1, 1)), 1)
            p = p / 3
        out.append(p)
    net.train(); return torch.cat(out).numpy()


t0 = time.time()
for ep in range(args.epochs):
    perm = torch.randperm(len(ytr)); tl = 0; n = 0
    for i in range(0, len(perm), bs):
        idx = perm[i:i + bs]
        xb = augment(Xtr[idx]); yb = ytr[idx]
        loss = F.cross_entropy(net(xb), yb, label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tl += loss.item() * len(idx); n += len(idx)
    msg = f"ep {ep} loss {tl / n:.4f} t {time.time() - t0:.0f}s"
    if args.holdout and (ep % 5 == 4 or ep == args.epochs - 1):
        msg += f" hold acc {(predict(Xn[~tr], False).argmax(1) == y[~tr]).mean():.4f}"
    print(msg, flush=True); log.write(msg + "\n"); log.flush()

pt = predict(Xtn)
np.save(f"probs_{args.out}.npy", pt)
torch.save(net.state_dict(), f"{args.out}.pt")
print("test pred dist", np.bincount(pt.argmax(1), minlength=15))