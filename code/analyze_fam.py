"""Factorial attribution on the four-family benchmark."""
import json, sys, math
from statistics import median
from collections import defaultdict

def load(p):
    return [json.loads(l) for l in open(p)]

def med(v): return median(v) if v else float("nan")

def main(path):
    R = load(path)
    R = [r for r in R if r.get("err") is not None and math.isfinite(r["err"])]
    print(f"{path}: {len(R)} items\n")
    print("median relative error by factor")
    for k in ["family", "scale", "gridlines", "origin", "unit_prefixed", "n_marks"]:
        if k not in R[0]: continue
        g = defaultdict(list)
        for r in R: g[str(r[k])].append(r["err"])
        cells = "  ".join(f"{v}={med(g[v]):.4f} (n={len(g[v])})" for v in sorted(g))
        print(f"  {k:14s} {cells}")
    print("\nscale effect WITHIN each family (this is the paper's main claim)")
    print(f"  {'family':10s} {'linear':>9s} {'log':>9s} {'ratio':>7s}  {'n_lin':>6s} {'n_log':>6s}")
    fam = defaultdict(lambda: defaultdict(list))
    for r in R: fam[r.get("family", "line")][r["scale"]].append(r["err"])
    for f in sorted(fam):
        a, b = med(fam[f]["linear"]), med(fam[f]["log"])
        print(f"  {f:10s} {a:9.4f} {b:9.4f} {b/a if a else float('nan'):7.2f}  "
              f"{len(fam[f]['linear']):6d} {len(fam[f]['log']):6d}")
    print("\nerror tail, all items")
    e = sorted(r["err"] for r in R)
    n = len(e)
    for q in (.5, .75, .9, .95, .99):
        print(f"  p{int(q*100):02d} {e[int(q*n)-1]:.4f}")
    print(f"  max {e[-1]:.4f}")
    print("\nwithin-5% accuracy by family")
    for f in sorted(fam):
        allv = fam[f]["linear"] + fam[f]["log"]
        print(f"  {f:10s} {sum(1 for x in allv if x <= 0.05)/len(allv):.4f}  (n={len(allv)})")

if __name__ == "__main__":
    main(sys.argv[1])
