"""Measurement + uncertainty on real ChartQA charts.

Normalisation.  Synthetic figures gave an axis span to divide by; a ChartQA
chart does not, and the answers run from 0.01 to 8e7, so a raw absolute error
is meaningless across the set.  Everything is divided instead by

    s(x) = max(|y_hat|, 1)

which uses only the model's own reading, never the ground truth, so the
interval  y_hat +- q*(spread + eps*s)  is computable at test time.  The floor of
1 stops the scale collapsing on the 48 items whose answer is below 1.
"""
import os, json, argparse, math, random, statistics, time, re
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")
import torch
from PIL import Image

NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def P_ALT(q):
    return [f"{q}\nAnswer with the number only.",
            f"Look at the chart and answer: {q}\nReply with just the numeric value.",
            f"Based on the chart, {q}\nGive only the number.",
            f"Question: {q}\nRespond with a single number and nothing else."]

def P_INT(q):
    return (f"{q}\nGive a range you are confident the answer lies in.\n"
            "Reply on one line exactly as: LOW <number> HIGH <number>")


class VLM:
    def __init__(self, path, arch):
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(path)
        if arch == "qwenvl":
            from transformers import Qwen2_5_VLForConditionalGeneration as C
            kw = dict(attn_implementation="sdpa")
        else:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/chartqa/chartqa_items.jsonl")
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

    recs, t0, n_skip = [], time.time(), 0
    for i, it in enumerate(items):
        q = it["query"]
        yg = num(M.gen(it["image"], f"{q}\nAnswer with the number only.")[0])
        if yg is None:
            n_skip += 1
            continue
        s = max(abs(yg), 1.0)

        ss = [num(t) for t in M.gen(it["image"], f"{q}\nAnswer with the number only.",
                                    n=a.k, sample=True)]
        ss = [v for v in ss if v is not None]
        u_sample = (statistics.pstdev(ss) if len(ss) > 1 else 0.) / s

        sp = [num(M.gen(it["image"], p)[0]) for p in P_ALT(q)]
        sp = [v for v in sp if v is not None]
        u_prompt = (statistics.pstdev(sp) if len(sp) > 1 else 0.) / s

        txt = M.gen(it["image"], P_INT(q), max_new=40)[0]
        ml = re.search(r"LOW\s*([-+]?\d*\.?\d+)", txt)
        mh = re.search(r"HIGH\s*([-+]?\d*\.?\d+)", txt)
        u_stated = (abs(float(mh.group(1)) - float(ml.group(1))) / 2 / s
                    if ml and mh and float(mh.group(1)) > float(ml.group(1)) else 0.)

        recs.append(dict(id=it["id"], g=it.get("prov") or it["g"],
                         ctype=it.get("ctype", ""),
                         y=it["value"], y_hat=yg, scale_s=s,
                         err=abs(yg - it["value"]) / s,
                         u_sample=u_sample, u_prompt=u_prompt, u_stated=u_stated))
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(items)} {(time.time()-t0)/(i+1):.2f}s/item", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"{a.tag}_raw.jsonl"), "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")

    print(f"\n{a.tag}: n={len(recs)}  unparseable answers skipped {n_skip}")
    for g in sorted({r["g"] for r in recs}) + [None]:
        sub = [r for r in recs if g is None or r["g"] == g]
        e = sorted(r["err"] for r in sub)
        if not e: continue
        rel5 = sum(1 for r in sub if abs(r["y_hat"] - r["y"]) <= 0.05 * max(abs(r["y"]), 1e-9))
        print(f"  {str(g):8s} n={len(sub):5d} median err {e[len(e)//2]:.4f}  "
              f"p90 {e[int(.9*len(e))]:.4f}  relaxed-acc@5% {rel5/len(sub):.3f}")
    for h in ["u_sample", "u_prompt", "u_stated"]:
        z = sum(1 for r in recs if r[h] == 0) / max(1, len(recs))
        per = {g: statistics.median([r[h] for r in recs if r["g"] == g])
               for g in sorted({r["g"] for r in recs})}
        print(f"  {h:9s} zero-spread {z:.3f}  " +
              "  ".join(f"median u|{g} {v:.4f}" for g, v in per.items()))
    print("DONE")


if __name__ == "__main__":
    main()
