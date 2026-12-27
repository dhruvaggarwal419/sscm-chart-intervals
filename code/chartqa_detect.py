"""Provenance detector for real ChartQA charts.

The synthetic benchmark turned out to be too easy: the model reads "is this
axis logarithmic" off the tick labels with 100% accuracy, so the detected group
and the true group never disagree and every group-conditional method collapses
onto the oracle.  A real detector has to be genuinely fallible for the question
this paper asks to have any content.

ChartQA supplies one: each question is either written by a person looking at
the chart or generated automatically from the chart's underlying data table.
The two kinds differ sharply in difficulty, the label is exact, and nothing in
the image says which kind a question is - the model has to infer it from the
phrasing.  That is precisely the regime the method targets.
"""
import os, json, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")
import torch
from PIL import Image


QUESTIONS = {
    # chart provenance: the ChartQA stratum
    "prov": lambda it: ("Answer with exactly one word, Yes or No.\n"
                        "Some questions about this chart were written by a person looking "
                        "at it, and others were generated automatically from the chart's "
                        "data table.\n"
                        f"Question: {it['query']}\n"
                        "Was this question written by a person?"),
    # object scale: the COCO counting stratum
    "size": lambda it: ("Answer with exactly one word, Yes or No.\n"
                        f"{it['query']}\n"
                        "Are those objects small in the frame, taking up only a tiny "
                        "part of the image?"),
}
POSITIVE = {"prov": "human", "size": "small"}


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
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/chartqa/chartqa_items.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", default="qwenvl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--question", default="prov", choices=list(QUESTIONS))
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.bench)]
    if a.limit: items = items[:a.limit]
    M = VLM(a.model, a.arch)
    recs, t0 = [], time.time()
    for i, it in enumerate(items):
        recs.append(dict(id=it["id"], prov=it.get("prov") or it["g"],
                         p_pos=M.p_yes(it["image"], QUESTIONS[a.question](it))))
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(items)} {(time.time()-t0)/(i+1):.2f}s/item", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")

    pos = POSITIVE[a.question]
    labels = sorted({r["prov"] for r in recs}, key=lambda g: g != pos)
    acc = sum((r["p_pos"] > .5) == (r["prov"] == pos) for r in recs) / len(recs)
    base = max(sum(r["prov"] == g for r in recs) for g in labels) / len(recs)
    print(f"\n{a.question} detector accuracy {acc:.4f}   majority baseline {base:.4f}")
    for g in labels:
        sub = [r for r in recs if r["prov"] == g]
        tp = sum(1 for r in sub if (r["p_pos"] > .5) == (g == pos))
        print(f"  recall on {g:8s} {tp/len(sub):.4f}   n={len(sub)}")
    print("DONE")


if __name__ == "__main__":
    main()
