"""
Collect a stratum detector's score for every figure.

Mondrian conformal needs a group map that can be evaluated at test time.  For
chart measurement the group that matters is the axis scale, and at test time
nobody tells you whether the axis is logarithmic - the system has to decide.
So the detector is the model itself, asked a single yes/no question, and we
record its probability rather than its answer, because the method below turns
that probability into a *set* of candidate strata.
"""
import os, json, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")
import torch
from PIL import Image

Q_LOG = ("Answer with exactly one word, Yes or No.\n"
         "Is the vertical axis of this chart on a logarithmic scale?")
Q_MANY = ("Answer with exactly one word, Yes or No.\n"
          "Does this chart show more than ten data markers?")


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
        tok = self.proc.tokenizer
        self.yes = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")]
        self.no = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")]

    @torch.no_grad()
    def p_yes(self, image, question):
        img = Image.open(image).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"},
               {"type": "text", "text": question}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to("cuda:0")
        lp = torch.log_softmax(self.model(**inp).logits[0, -1].float(), -1)
        y = torch.logsumexp(lp[self.yes], 0)
        n = torch.logsumexp(lp[self.no], 0)
        return float(torch.softmax(torch.stack([y, n]), 0)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/metro_v2/metro_pilot.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", default="qwenvl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.bench)]
    if a.limit: items = items[:a.limit]
    M = VLM(a.model, a.arch)
    recs, t0 = [], time.time()
    for i, it in enumerate(items):
        recs.append(dict(id=it["id"], scale=it["scale"], n_marks=it["n_marks"],
                         p_log=M.p_yes(it["image"], Q_LOG),
                         p_many=M.p_yes(it["image"], Q_MANY)))
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(items)} {(time.time()-t0)/(i+1):.2f}s/item", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
    acc = sum((r["p_log"] > .5) == (r["scale"] == "log") for r in recs) / len(recs)
    accm = sum((r["p_many"] > .5) == (r["n_marks"] == 20) for r in recs) / len(recs)
    print(f"\nscale detector accuracy   {acc:.4f}")
    print(f"clutter detector accuracy {accm:.4f}")
    print("DONE")


if __name__ == "__main__":
    main()
