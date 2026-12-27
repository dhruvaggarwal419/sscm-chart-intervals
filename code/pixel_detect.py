"""A group detector that is NOT a vision-language model.

Every detector in the paper so far is either the same VLM that produced the
reading, or a bag-of-words model over the question text.  A reviewer is right to
ask whether the behaviour we report is a property of the construction or of that
particular detector.  This one shares nothing with the reader: it is a logistic
regression on four scalars read directly off the rendered pixels of the left
spine, where a logarithmic axis leaves a signature that a linear axis does not
(minor ticks, unevenly spaced, clustering towards each decade).

Features, all computed from the image alone:
  f1  number of tick marks detected on the left spine
  f2  coefficient of variation of the gaps between consecutive ticks
  f3  ratio of the largest gap to the median gap
  f4  fraction of ticks in the lower half of the axis

Trained by gradient descent on a disjoint split of the benchmark, so
Assumption 2 (frozen detector) holds for the calibration and test halves.
Outputs the same JSONL schema as stratum_detect.py: {"id", "p_log", "p_many"}.
"""
import os, json, math, random, argparse
from PIL import Image


def spine_ticks(path):
    im = Image.open(path).convert("L")
    w, h = im.size
    px = im.load()
    # locate the left spine: the column in the left third with the most dark pixels
    best_c, best_n = None, -1
    for c in range(int(w * 0.04), int(w * 0.34)):
        n = sum(1 for r in range(int(h * 0.05), int(h * 0.88)) if px[c, r] < 128)
        if n > best_n: best_c, best_n = c, n
    if best_c is None or best_n < h * 0.2:
        return []
    # tick marks stick out to the LEFT of the spine
    probe = max(best_c - 3, 0)
    rows, run = [], []
    for r in range(int(h * 0.03), int(h * 0.93)):
        if px[probe, r] < 128:
            run.append(r)
        elif run:
            rows.append(sum(run) / len(run)); run = []
    if run: rows.append(sum(run) / len(run))
    return rows


def feats(path):
    t = spine_ticks(path)
    if len(t) < 3:
        return [0.0, 0.0, 0.0, 0.0]
    t = sorted(t)
    gaps = [b - a for a, b in zip(t, t[1:])]
    g = sorted(gaps); med = g[len(g) // 2] or 1e-9
    mu = sum(gaps) / len(gaps)
    sd = (sum((x - mu) ** 2 for x in gaps) / len(gaps)) ** .5
    lo = min(t); hi = max(t); span = (hi - lo) or 1e-9
    return [len(t) / 20.0, sd / (mu or 1e-9), max(gaps) / med,
            sum(1 for x in t if x > lo + span / 2) / len(t)]


def fit(X, y, epochs=400, lr=0.4, l2=1e-3, seed=0):
    d = len(X[0]); w = [0.0] * d; b = 0.0
    n = len(X)
    for _ in range(epochs):
        gw = [0.0] * d; gb = 0.0
        for xi, yi in zip(X, y):
            z = b + sum(wj * xj for wj, xj in zip(w, xi))
            p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
            e = p - yi
            for j in range(d): gw[j] += e * xi[j]
            gb += e
        for j in range(d): w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * gb / n
    return w, b


def predict(w, b, x):
    z = b + sum(wj * xj for wj, xj in zip(w, x))
    return 1 / (1 + math.exp(-max(min(z, 30), -30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.bench)]
    print(f"{len(recs)} items; extracting pixel features", flush=True)
    F = {}
    for i, r in enumerate(recs):
        F[r["id"]] = feats(r["image"])
        if (i + 1) % 200 == 0: print(f"  {i+1}/{len(recs)}", flush=True)
    rng = random.Random(a.seed)
    idx = list(range(len(recs))); rng.shuffle(idx)
    ntr = int(len(idx) * a.train_frac)
    tr = [recs[i] for i in idx[:ntr]]
    print(f"training on {len(tr)} held-out items, scoring all {len(recs)}", flush=True)
    for key, target, name in [("scale", "log", "p_log"), ("n_marks", 20, "p_many")]:
        X = [F[r["id"]] for r in tr]; y = [1.0 if r[key] == target else 0.0 for r in tr]
        if len(set(y)) < 2:
            for r in recs: F[r["id"]] = F[r["id"]]
            continue
        w, b = fit(X, y)
        acc_tr = sum(1 for xi, yi in zip(X, y) if (predict(w, b, xi) > .5) == (yi > .5)) / len(y)
        ev = [r for r in recs if r["id"] not in {t["id"] for t in tr}]
        acc_ev = sum(1 for r in ev
                     if (predict(w, b, F[r["id"]]) > .5) == ((r[key] == target))) / len(ev)
        print(f"  {name}: train acc {acc_tr:.4f}  held-out acc {acc_ev:.4f}  w={['%.3f'%v for v in w]}", flush=True)
        for r in recs:
            r.setdefault("_p", {})[name] = predict(w, b, F[r["id"]])
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps({"id": r["id"], "p_log": r["_p"].get("p_log", 0.5),
                                "p_many": r["_p"].get("p_many", 0.5)}) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
