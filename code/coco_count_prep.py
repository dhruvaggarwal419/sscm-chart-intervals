"""A second visual-measurement domain: counting objects in natural photographs.

The point of this set is not counting itself.  It is to check that the method
is about latent structural strata in general, not about charts.  The structure
here is nothing like an axis scale: it is how large the objects are in the
frame.  Small objects are much harder to count, the ground truth comes from
COCO's instance masks rather than from anything we rendered, and a model asked
whether the objects are small is right only some of the time -- which is the
regime the method is for.

Emitted schema matches the chart items, so the same measurement and conformal
code runs unchanged:  id, image, query, value, g.
"""
import os, json, argparse, random, collections, statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default="/workspace/rehan1/cfmc/data/coco")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ann = json.load(open(os.path.join(a.coco, "annotations", "instances_val2017.json")))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    imgs = {im["id"]: im for im in ann["images"]}

    # count per (image, category), ignoring crowd regions: a crowd annotation
    # covers an unknown number of objects, so its images have no exact count.
    per = collections.defaultdict(int)
    areas = collections.defaultdict(list)
    crowd = set()
    for o in ann["annotations"]:
        if o.get("iscrowd", 0):
            crowd.add((o["image_id"], o["category_id"]))
            continue
        per[(o["image_id"], o["category_id"])] += 1
        areas[(o["image_id"], o["category_id"])].append(o["area"])

    rng = random.Random(a.seed)
    cand = []
    for (iid, cid), n in per.items():
        if (iid, cid) in crowd or not (1 <= n <= 20):
            continue
        im = imgs[iid]
        frac = statistics.median(areas[(iid, cid)]) / (im["width"] * im["height"])
        cand.append(dict(image_id=iid, cat=cats[cid], value=float(n), frac=frac,
                         file=im["file_name"]))

    # split on the median relative object size, so the two strata are equal by
    # construction rather than by whatever COCO happens to contain
    med = statistics.median(c["frac"] for c in cand)
    for c in cand:
        c["g"] = "small" if c["frac"] < med else "large"

    # Balance the answer distribution as well as the strata.  COCO is dominated
    # by images holding exactly one instance: taken raw, 62% of the answers are
    # "1" and a model that always says 1 scores well without looking.  Cap each
    # count value at an equal share within each stratum, so neither the count
    # nor the stratum is guessable from the marginal.
    rng.shuffle(cand)
    half = a.n // 2
    COUNTS = list(range(1, 11))
    per_cell = max(1, half // len(COUNTS))
    sel = []
    for g in ("small", "large"):
        taken = collections.Counter()
        pool = [c for c in cand if c["g"] == g and int(c["value"]) in COUNTS]
        for c in pool:
            k = int(c["value"])
            if taken[k] < per_cell:
                taken[k] += 1
                sel.append(c)
    rng.shuffle(sel)

    out = []
    for i, c in enumerate(sel):
        out.append(dict(id=f"coco{c['image_id']}_{c['cat'].replace(' ','_')}",
                        image=os.path.join(a.coco, "val2017", c["file"]),
                        query=f"How many {c['cat']} are in this image?",
                        value=c["value"], g=c["g"], frac=c["frac"]))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "coco_count_items.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")

    print(f"candidates {len(cand)}  selected {len(out)}  median size fraction {med:.5f}")
    print("stratum    ", collections.Counter(r["g"] for r in out))
    for g in ("small", "large"):
        v = [r["value"] for r in out if r["g"] == g]
        fr = [r["frac"] for r in out if r["g"] == g]
        print(f"  {g:6s} n={len(v):4d}  median count {statistics.median(v):.1f}  "
              f"median size fraction {statistics.median(fr):.5f}")
    print("counts     ", collections.Counter(int(r["value"]) for r in out).most_common(8))
    missing = sum(1 for r in out if not os.path.exists(r["image"]))
    print("missing image files:", missing)
    print("DONE")


if __name__ == "__main__":
    main()
