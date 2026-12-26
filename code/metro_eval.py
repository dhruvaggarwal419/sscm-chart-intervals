"""Lane B evaluator: read the circled value, with its unit, off the figure.

Two prompts are compared:
  direct  - ask for the number straight away
  com     - 'chain of measurement': axis range first, then the value
The point is to test whether making the scale explicit is what helps, rather
than generic step-by-step prompting.
"""
import os, json, argparse, re, math, collections, time
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")
import torch
from PIL import Image

P_DIRECT = ("Read the circled point on the chart.\n"
            "Reply with only the value and its unit, like: 12.3 mm")
P_COM = ("Read the circled point on the chart. Work in this order and keep it short.\n"
         "1. y-axis range (lowest to highest tick) and whether the scale is linear or logarithmic\n"
         "2. where the circled point sits in that range\n"
         "3. final line exactly as: ANSWER: <value> <unit>")

NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class QwenVL:
    def __init__(self, path):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
        self.model.eval()

    @torch.no_grad()
    def ask(self, image, prompt, max_new=160):
        img = Image.open(image).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"},
               {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to("cuda:0")
        out = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0].strip()


def parse(ans):
    tail = ans.split("ANSWER:")[-1]
    m = NUM.findall(tail)
    if not m:
        m = NUM.findall(ans)
    if not m:
        return None, None
    val = float(m[-1])
    unit = None
    mu = re.search(r"([-+]?\d*\.?\d+)\s*([a-zA-Z]{1,3})\b", tail) or \
         re.search(r"([-+]?\d*\.?\d+)\s*([a-zA-Z]{1,3})\b", ans)
    if mu:
        val, unit = float(mu.group(1)), mu.group(2)
    return val, unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/metro/metro_pilot.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="direct", choices=["direct", "com"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.bench)]
    if a.limit: items = items[:a.limit]
    M = QwenVL(a.model)
    prompt = P_DIRECT if a.mode == "direct" else P_COM
    recs, t0 = [], time.time()
    for k, it in enumerate(items):
        ans = M.ask(it["image"], prompt)
        val, unit = parse(ans)
        span = max(1e-9, it["axis_hi"] - it["axis_lo"]) if it["scale"] == "linear" \
            else max(1e-9, math.log10(max(it["y_max"], 1e-9)) - math.log10(max(it["y_min"], 1e-9)))
        if val is None:
            err = None
        elif it["scale"] == "linear":
            err = abs(val - it["value"]) / span                 # error in axis spans
        else:
            err = abs(math.log10(max(val, 1e-9)) - math.log10(it["value"])) / span
        recs.append(dict(id=it["id"], cell=it["cell"], scale=it["scale"],
                         gridlines=it["gridlines"], origin=it["origin"],
                         unit_prefixed=it["unit_prefixed"], n_marks=it["n_marks"],
                         gt=it["value"], gt_unit=it["unit"], pred=val, pred_unit=unit,
                         norm_err=err, raw=ans[-200:]))
        if (k + 1) % 50 == 0:
            print(f"{k+1}/{len(items)} {(time.time()-t0)/(k+1):.2f}s/item", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")

    ok = [r for r in recs if r["norm_err"] is not None]
    def med(v): 
        v = sorted(v); return v[len(v)//2] if v else float("nan")
    print(f"\nmode={a.mode}  parsed {len(ok)}/{len(recs)}")
    print(f"median normalised error {med([r['norm_err'] for r in ok]):.4f}")
    print(f"within 5% of axis span  {sum(r['norm_err']<=.05 for r in ok)/max(1,len(ok)):.3f}")
    print(f"unit exact match        {sum(r['pred_unit']==r['gt_unit'] for r in ok)/max(1,len(ok)):.3f}")
    for f_name in ["scale", "gridlines", "origin", "unit_prefixed", "n_marks"]:
        g = collections.defaultdict(list)
        for r in ok: g[r[f_name]].append(r["norm_err"])
        s = "  ".join(f"{k}={med(v):.3f}(n={len(v)})" for k, v in sorted(g.items(), key=str))
        print(f"  by {f_name:14s} median err  {s}")
    print("DONE")


if __name__ == "__main__":
    main()
