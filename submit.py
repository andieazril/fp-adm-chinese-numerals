import sys, csv, zipfile
import numpy as np
out, prefix = sys.argv[1], sys.argv[2]
probs = 0
for a in sys.argv[3:]:
    wgt, f = (float(a.split(":")[0]), a.split(":")[1]) if ":" in a else (1.0, a)
    probs = probs + wgt * np.load(f)
ids = np.load("data.npz")["ids"]
m = np.char.startswith(ids.astype(str), prefix)
pred = probs.argmax(1)[m]; ids = ids[m]
with open("predictions.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "label"]); w.writerows(zip(ids.tolist(), pred.tolist()))
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write("predictions.csv", arcname="predictions.csv")
print("written", out, len(pred), np.bincount(pred, minlength=15))
