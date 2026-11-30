import csv, os
import numpy as np
from PIL import Image
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace") 
BASE = os.path.dirname(os.path.abspath(__file__))  

LAT = os.path.join(BASE, "data", "latih")
VAL = os.path.join(BASE, "data", "val")
TEST = os.path.join(BASE, "data", "test")
OUT = BASE


def load(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def read_ids(d):
    return [r["id"] for r in csv.DictReader(open(os.path.join(d, "sample_submission.csv"), encoding="utf-8"))]


rows = list(csv.DictReader(open(os.path.join(LAT, "train_labels.csv"), encoding="utf-8")))
X = np.stack([load(os.path.join(LAT, "train", r["id"] + ".png")) for r in rows])
y = np.array([int(r["label"]) for r in rows]); w = np.array([int(r["writer_id"]) for r in rows])
print("train", X.shape, np.bincount(y), len(set(w)))

ids = []; Xt = []
for d in (VAL, TEST):
    for i in read_ids(d):
        Xt.append(load(os.path.join(d, "test", i + ".png"))); ids.append(i)
Xt = np.stack(Xt)
print("val+test", Xt.shape, "val", sum(i.startswith("val_") for i in ids), "test", sum(i.startswith("test_") for i in ids))
np.savez_compressed(os.path.join(OUT, "data.npz"), X=X, y=y, w=w, Xt=Xt, ids=np.array(ids))
