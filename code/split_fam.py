"""Join the chart family back onto the measurement records and split by family.

The measurement pass stores the design factors it was given but not the family,
so the family is recovered here by joining on id against the benchmark file.
Writes one measurement file per family plus a merged file carrying the field,
so that the factorial attribution can include family as a sixth factor and the
conformal study can be repeated inside each family separately.
"""
import json, sys, os
from collections import Counter

bench, meas, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
fam = {json.loads(l)["id"]: json.loads(l)["family"] for l in open(bench)}
os.makedirs(outdir, exist_ok=True)
recs, miss = [], 0
for l in open(meas):
    r = json.loads(l)
    f = fam.get(r["id"])
    if f is None:
        miss += 1
        continue
    r["family"] = f
    recs.append(r)
base = os.path.basename(meas).replace(".jsonl", "")
with open(f"{outdir}/{base}_fam.jsonl", "w") as fh:
    for r in recs: fh.write(json.dumps(r) + "\n")
for f in sorted({r["family"] for r in recs}):
    with open(f"{outdir}/{base}_{f}.jsonl", "w") as fh:
        for r in recs:
            if r["family"] == f: fh.write(json.dumps(r) + "\n")
print(f"{len(recs)} joined, {miss} unmatched; "
      f"{dict(Counter(r['family'] for r in recs))}")
