"""ChartQA -> one numeric-answer item per distinct chart image.

One item per image, not per question: ChartQA ships several questions for the
same chart, and putting two questions about one chart on opposite sides of a
calibration split leaks the chart's difficulty across the split.  Conformal
validity needs exchangeable units, so the unit here is the chart.

Groups emitted per item:
  prov   human | machine   -- who wrote the question (exact ground truth)
  ctype  bar | line | ''   -- only where every question about that image names
                             exactly one chart word, otherwise left blank
"""
import os, json, glob, hashlib, random, argparse, collections, io


def parse_num(s):
    s = s.strip().replace("%", "").replace(",", "").replace("$", "")
    try:
        return float(s)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default="/workspace/rehan1/hf_cache/hub/datasets--HuggingFaceM4--ChartQA/snapshots/*/")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from PIL import Image

    f = glob.glob(os.path.join(a.snap, "data", "test-*.parquet"))[0]
    rows = pq.read_table(f).to_pylist()

    by_img = collections.defaultdict(list)
    for r in rows:
        by_img[hashlib.md5(r["image"]["bytes"]).hexdigest()].append(r)

    img_dir = os.path.join(a.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    rng = random.Random(a.seed)
    out, n_noname, ctypes = [], 0, collections.Counter()

    for h, rs in sorted(by_img.items()):
        cand = [r for r in rs if len(r["label"]) == 1 and parse_num(r["label"][0]) is not None]
        if not cand:
            continue
        pick = cand[rng.randrange(len(cand))]

        words = " ".join(r["query"].lower() for r in rs)
        hits = [k for k in ("bar", "line", "pie") if k in words]
        ctype = hits[0] if len(hits) == 1 else ""
        if not ctype:
            n_noname += 1
        ctypes[ctype] += 1

        path = os.path.join(img_dir, f"{h}.png")
        if not os.path.exists(path):
            Image.open(io.BytesIO(pick["image"]["bytes"])).convert("RGB").save(path)

        out.append(dict(id=h, image=path, query=pick["query"],
                        value=parse_num(pick["label"][0]),
                        prov="machine" if pick["human_or_machine"] else "human",
                        ctype=ctype, n_q=len(rs)))

    rng.shuffle(out)
    with open(os.path.join(a.out_dir, "chartqa_items.jsonl"), "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    print(f"images {len(by_img)}  items {len(out)}  no chart word {n_noname}")
    print("prov  ", collections.Counter(r["prov"] for r in out))
    print("ctype ", dict(ctypes))
    vals = sorted(r["value"] for r in out)
    print(f"value range {vals[0]:.3f} .. {vals[-1]:.3f}  median {vals[len(vals)//2]:.3f}")
    print(f"|value|<1 : {sum(1 for v in vals if abs(v) < 1)}")
    print("DONE")


if __name__ == "__main__":
    main()
