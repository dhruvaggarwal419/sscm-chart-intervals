"""A detector that is informative but wrong often enough to matter.

Every detector tried so far landed in one of two useless corners.  On generated
figures the model reads the stratum off the tick labels and is never wrong, so
no group-conditional method can differ from any other.  On ChartQA the model
asked to judge question provenance scores below its own majority baseline, so
the candidate set saturates and the method collapses onto the union baseline.
Neither tests the claim.

ChartQA's provenance stratum does carry a real coverage gap -- the plug-in
estimator sits 6.6 points under nominal on human-written questions -- so what is
missing is only a detector with some signal.  Question phrasing has that signal,
so we fit a bag-of-words logistic regression on the ChartQA TRAIN split and
apply it to our evaluation items.  Training on disjoint images matters for more
than hygiene: Mondrian validity needs the group map to be fixed independently of
the calibration data, and a map fitted on another split is.
"""
import os, json, glob, re, math, argparse, random, collections

TOK = re.compile(r"[a-z]+")


def feats(q):
    w = TOK.findall(q.lower())
    f = collections.Counter(w)
    f["__len"] = len(w) / 10.0
    f["__bias"] = 1.0
    return f


def train(data, dim_min=3, epochs=12, lr=0.3, l2=1e-4, seed=0):
    df = collections.Counter()
    for q, _ in data:
        for k in feats(q):
            df[k] += 1
    vocab = {k for k, c in df.items() if c >= dim_min}
    w = collections.defaultdict(float)
    rng = random.Random(seed)
    idx = list(range(len(data)))
    for ep in range(epochs):
        rng.shuffle(idx)
        for i in idx:
            q, y = data[i]
            f = {k: v for k, v in feats(q).items() if k in vocab}
            z = sum(w[k] * v for k, v in f.items())
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            g = p - y
            for k, v in f.items():
                w[k] -= lr * (g * v + l2 * w[k])
    return w, vocab


def predict(w, vocab, q):
    f = {k: v for k, v in feats(q).items() if k in vocab}
    z = sum(w[k] * v for k, v in f.items())
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default="/workspace/rehan1/hf_cache/hub/datasets--HuggingFaceM4--ChartQA/snapshots/*/")
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/chartqa/chartqa_items.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq

    tr = []
    for f in sorted(glob.glob(os.path.join(a.snap, "data", "train-*.parquet"))):
        for r in pq.read_table(f, columns=["query", "human_or_machine"]).to_pylist():
            tr.append((r["query"], 0 if r["human_or_machine"] else 1))  # 1 = human
    print(f"train questions {len(tr)}  human {sum(y for _, y in tr)}")
    w, vocab = train(tr)
    print(f"vocabulary {len(vocab)}")

    items = [json.loads(l) for l in open(a.bench)]
    recs = [dict(id=it["id"], prov=it["prov"], p_pos=predict(w, vocab, it["query"]))
            for it in items]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    acc = sum((r["p_pos"] > .5) == (r["prov"] == "human") for r in recs) / len(recs)
    base = max(sum(r["prov"] == g for r in recs) for g in ("human", "machine")) / len(recs)
    print(f"\ntext detector accuracy {acc:.4f}   majority baseline {base:.4f}")
    for g in ("human", "machine"):
        s = [r for r in recs if r["prov"] == g]
        print(f"  recall on {g:8s} {sum(1 for r in s if (r['p_pos']>.5)==(g=='human'))/len(s):.4f}  n={len(s)}")
    print("DONE")


if __name__ == "__main__":
    main()
