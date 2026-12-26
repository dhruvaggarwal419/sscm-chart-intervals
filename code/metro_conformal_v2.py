"""
Conformal measurement, round 2: three uncertainty heuristics x two models x
three risk levels, on the full factorial set.

Round 1 showed split conformal reaches marginal coverage, but with a median
half-width of 0.14 axis-spans while the median error is 0.018 - the interval is
dominated by a heavy right tail, not by typical error.  The width is therefore
the thing to attack, and the width is set entirely by the heuristic u(x) that
scores how uncertain a reading is.  Three candidates:

  sample   spread of k stochastic decodes            (model's own disagreement)
  prompt   spread of greedy decodes under k prompts  (sensitivity to wording)
  stated   half of the interval the model is asked to give  (model's own claim)

For each, split conformal gives y_hat +- q*(u+eps) and we report marginal
coverage, median half-width, and - the point of the paper - coverage inside
strata that a reader can identify from the figure itself.
"""
import os, json, argparse, math, random, statistics, time, re
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")
import torch
from PIL import Image

P_PLAIN = ("Read the circled point on the chart.\n"
           "Reply with only the value and its unit, like: 12.3 mm")
P_ALT = ["Read the circled point on the chart.\nReply with only the value and its unit, like: 12.3 mm",
         "What is the y-value of the red circled marker? Answer with the number and unit only.",
         "Report the measurement at the highlighted point. Number and unit only.",
         "Give the value on the vertical axis for the circled data point. Number and unit only."]
P_INTERVAL = ("Read the circled point on the chart and give a range you are confident about.\n"
              "Reply on one line exactly as: LOW <number> HIGH <number> UNIT <unit>")

NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class VLM:
    def __init__(self, path, arch):
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(path)
        if arch == "qwenvl":
            from transformers import Qwen2_5_VLForConditionalGeneration as C
            kw = dict(attn_implementation="sdpa")
        else:
            # LLaVA-OneVision's any-res processor returns patch grids that do
            # not stack, so it is not usable through this path; AutoModel covers
            # the other families (Qwen2.5-VL at other sizes, SmolVLM2, ...).
            from transformers import AutoModelForImageTextToText as C
            kw = {}
        self.model = C.from_pretrained(path, dtype=torch.bfloat16,
                                       device_map="cuda:0", **kw)
        self.model.eval()

    def _inp(self, image, prompt, n=1):
        img = Image.open(image).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"},
               {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[text] * n, images=[img] * n,
                         return_tensors="pt", padding=True).to("cuda:0")

    @torch.no_grad()
    def gen(self, image, prompt, n=1, sample=False, temp=0.8, max_new=32):
        inp = self._inp(image, prompt)
        kw = dict(max_new_tokens=max_new)
        if sample:
            kw.update(do_sample=True, temperature=temp, top_p=.95, num_return_sequences=n)
        else:
            kw.update(do_sample=False)
        out = self.model.generate(**inp, **kw)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                      skip_special_tokens=True)


def num(t):
    m = NUM.findall(t)
    return float(m[0]) if m else None


def conf_quantile(v, q):
    if not v: return float("nan")
    v = sorted(v); n = len(v)
    return v[min(n - 1, max(0, math.ceil((n + 1) * q) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/metro_v2/metro_pilot.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", default="qwenvl", choices=["qwenvl", "auto"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.bench)]
    if a.limit: items = items[:a.limit]
    M = VLM(a.model, a.arch)
    print(f"{a.tag}: {len(items)} items, free "
          f"{torch.cuda.mem_get_info()[0]/1e9:.1f} GB", flush=True)

    recs, t0 = [], time.time()
    for i, it in enumerate(items):
        def tf(v): return math.log10(max(v, 1e-9)) if it["scale"] == "log" else v
        span = (abs(tf(it["axis_hi"]) - tf(it["axis_lo"])) if it["scale"] == "linear"
                else abs(tf(it["y_max"]) - tf(it["y_min"])))
        span = max(span, 1e-9)

        yg = num(M.gen(it["image"], P_PLAIN)[0])
        if yg is None: continue

        # Store the decodes UNTRANSFORMED.  The normalisation T and the axis
        # extent S both depend on the axis scale, which is exactly the thing
        # that is unknown at test time; a score computed under the true T
        # silently leaks the group it is meant to infer.  Saving raw readings
        # lets the conformal stage recompute the score under each *candidate*
        # scale and build the interval in value space, where groups can be
        # combined without a unit mismatch.
        raw_sample = [num(t) for t in M.gen(it["image"], P_PLAIN, n=a.k, sample=True)]
        raw_sample = [v for v in raw_sample if v is not None]
        s_sample = [tf(v) for v in raw_sample]
        u_sample = (statistics.pstdev(s_sample) if len(s_sample) > 1 else 0.) / span

        raw_prompt = [num(M.gen(it["image"], p)[0]) for p in P_ALT]
        raw_prompt = [v for v in raw_prompt if v is not None]
        s_prompt = [tf(v) for v in raw_prompt]
        u_prompt = (statistics.pstdev(s_prompt) if len(s_prompt) > 1 else 0.) / span

        txt = M.gen(it["image"], P_INTERVAL, max_new=40)[0]
        lo = hi = None
        ml, mh = re.search(r"LOW\s*([-+]?\d*\.?\d+)", txt), re.search(r"HIGH\s*([-+]?\d*\.?\d+)", txt)
        if ml and mh:
            lo, hi = float(ml.group(1)), float(mh.group(1))
        u_stated = (abs(tf(hi) - tf(lo)) / 2 / span) if (lo is not None and hi is not None and hi > lo) else 0.

        recs.append(dict(id=it["id"], scale=it["scale"], gridlines=it["gridlines"],
                         origin=it["origin"], n_marks=it["n_marks"],
                         unit_prefixed=it["unit_prefixed"],
                         err=abs(tf(yg) - tf(it["value"])) / span,
                         u_sample=u_sample, u_prompt=u_prompt, u_stated=u_stated,
                         # everything below is group-free and lets the conformal
                         # stage work without being told the scale
                         y_hat=yg, value=it["value"],
                         axis_lo=it["axis_lo"], axis_hi=it["axis_hi"],
                         y_min=it["y_min"], y_max=it["y_max"],
                         raw_sample=raw_sample, raw_prompt=raw_prompt,
                         stated_lo=lo, stated_hi=hi))
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(items)} {(time.time()-t0)/(i+1):.2f}s/item", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"{a.tag}_raw.jsonl"), "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")

    rng = random.Random(0); rng.shuffle(recs)
    cal, test = recs[:len(recs)//2], recs[len(recs)//2:]
    eps = 1e-3
    errs = sorted(r["err"] for r in recs)
    print(f"\n{a.tag}: n={len(recs)}  median err {errs[len(errs)//2]:.4f}  "
          f"p90 {errs[int(.9*len(errs))]:.4f}  p99 {errs[int(.99*len(errs))]:.4f}")

    print(f"\n{'heuristic':9s} {'alpha':>5s} {'cov':>6s} {'width':>7s} "
          f"{'cov|linear':>10s} {'cov|log':>8s} {'cov|5':>7s} {'cov|20':>7s}  (Mondrian by scale)")
    for h in ["u_sample", "u_prompt", "u_stated"]:
        for alpha in [0.2, 0.1, 0.05]:
            q = 1 - alpha
            qg = conf_quantile([r["err"] / (r[h] + eps) for r in cal], q)
            cov = sum(r["err"] <= qg * (r[h] + eps) for r in test) / len(test)
            w = sorted(qg * (r[h] + eps) for r in test)
            med = w[len(w)//2]
            cells = {}
            for key, val in [("scale", "linear"), ("scale", "log"),
                             ("n_marks", 5), ("n_marks", 20)]:
                cc = [r for r in cal if r[key] == val]
                tc = [r for r in test if r[key] == val]
                qm = conf_quantile([r["err"] / (r[h] + eps) for r in cc], q)
                cells[(key, val)] = (sum(r["err"] <= qm * (r[h] + eps) for r in tc) / max(1, len(tc)))
            print(f"{h:9s} {alpha:5.2f} {cov:6.3f} {med:7.4f} "
                  f"{cells[('scale','linear')]:10.3f} {cells[('scale','log')]:8.3f} "
                  f"{cells[('n_marks',5)]:7.3f} {cells[('n_marks',20)]:7.3f}")
    print("DONE")


if __name__ == "__main__":
    main()

