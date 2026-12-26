"""
Lane B method: turn a VLM's point reading of a chart into an interval with a
distribution-free coverage guarantee.

A measurement without an uncertainty is not a measurement.  A VLM emits a bare
number, so we build the interval around it by split conformal prediction:

  heuristic spread  u(x)  = IQR of k sampled readings (the model's own disagreement)
  nonconformity     s(x)  = |y_hat(x) - y(x)| / (u(x) + eps)
  interval          y_hat(x) +- q_{1-alpha} * (u(x) + eps)

with q the (1-alpha) empirical quantile of s on a held-out calibration split.
Marginal coverage then holds by exchangeability alone - no distributional
assumption about the model.

Marginal coverage is not enough here.  Chart-reading error depends strongly on
the plot's own properties (log vs linear axis, clutter), so a single global
quantile over-covers easy charts and under-covers hard ones.  We therefore also
run Mondrian (stratified) conformal, calibrating a separate quantile inside each
stratum, and report coverage per stratum for both.  The strata are chosen to be
things a model can read off the image itself, so they are usable at test time.
"""
import os, json, argparse, math, random, collections, statistics, time
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")
import torch
from PIL import Image

PROMPT = ("Read the circled point on the chart.\n"
          "Reply with only the value and its unit, like: 12.3 mm")
import re
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class QwenVL:
    def __init__(self, path):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
        self.model.eval()

    @torch.no_grad()
    def read(self, image, k, temp):
        img = Image.open(image).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"},
               {"type": "text", "text": PROMPT}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to("cuda:0")
        greedy = self.model.generate(**inp, max_new_tokens=24, do_sample=False)
        g = self.proc.batch_decode(greedy[:, inp["input_ids"].shape[1]:],
                                   skip_special_tokens=True)[0]
        samp = []
        if k > 0:
            out = self.model.generate(**inp, max_new_tokens=24, do_sample=True,
                                      temperature=temp, top_p=0.95,
                                      num_return_sequences=k)
            samp = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                          skip_special_tokens=True)
        return g, samp


def num(t):
    m = NUM.findall(t)
    return float(m[0]) if m else None


def quantile(v, q):
    if not v: return float("nan")
    v = sorted(v)
    n = len(v)
    # conformal quantile: ceil((n+1)(1-alpha))/n order statistic
    idx = min(n - 1, max(0, math.ceil((n + 1) * q) - 1))
    return v[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/metro/metro_pilot.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.bench)]
    if a.limit: items = items[:a.limit]
    M = QwenVL(a.model)
    recs, t0 = [], time.time()
    for i, it in enumerate(items):
        g, samp = M.read(it["image"], a.k, a.temp)
        yg = num(g)
        ys = [v for v in (num(s) for s in samp) if v is not None]
        if yg is None:
            continue
        # work in the axis' own geometry: log axes are read in decades
        def tf(v):
            return math.log10(max(v, 1e-9)) if it["scale"] == "log" else v
        span = (abs(tf(it["axis_hi"]) - tf(it["axis_lo"])) if it["scale"] == "linear"
                else abs(tf(it["y_max"]) - tf(it["y_min"])))
        span = max(span, 1e-9)
        tvals = [tf(v) for v in ys]
        spread = (statistics.pstdev(tvals) if len(tvals) > 1 else 0.0) / span
        err = abs(tf(yg) - tf(it["value"])) / span
        recs.append(dict(id=it["id"], scale=it["scale"], gridlines=it["gridlines"],
                         origin=it["origin"], n_marks=it["n_marks"],
                         unit_prefixed=it["unit_prefixed"],
                         err=err, spread=spread, n_samples=len(tvals)))
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(items)} {(time.time()-t0)/(i+1):.2f}s/item", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")

    rng = random.Random(0); rng.shuffle(recs)
    half = len(recs) // 2
    cal, test = recs[:half], recs[half:]
    eps = 1e-3
    q = 1 - a.alpha

    def cover(pool, qhat):
        return sum(r["err"] <= qhat * (r["spread"] + eps) for r in pool) / max(1, len(pool))

    def width(pool, qhat):
        w = sorted(qhat * (r["spread"] + eps) for r in pool)
        return w[len(w)//2] if w else float("nan")

    qg = quantile([r["err"] / (r["spread"] + eps) for r in cal], q)
    print(f"\nn={len(recs)} cal={len(cal)} test={len(test)} alpha={a.alpha}")
    print(f"GLOBAL  conformal: coverage {cover(test, qg):.3f} (target {q:.2f}), "
          f"median half-width {width(test, qg):.4f} axis-spans")

    for key in ["scale", "n_marks", "gridlines"]:
        print(f"\n--- strata by {key} ---")
        groups = sorted({r[key] for r in recs}, key=str)
        for gkey in groups:
            tc = [r for r in test if r[key] == gkey]
            cc = [r for r in cal if r[key] == gkey]
            qm = quantile([r["err"] / (r["spread"] + eps) for r in cc], q)
            print(f"  {key}={str(gkey):8s} n_test={len(tc):4d}  "
                  f"global-q coverage {cover(tc, qg):.3f} width {width(tc, qg):.4f} | "
                  f"mondrian-q coverage {cover(tc, qm):.3f} width {width(tc, qm):.4f}")
    print("\nmedian |err| by scale:",
          {s: round(statistics.median([r['err'] for r in recs if r['scale'] == s]), 4)
           for s in sorted({r['scale'] for r in recs})})
    print("DONE")


if __name__ == "__main__":
    main()
