"""Aggregate the laneV parts that parse_all.py does not cover.

Three questions, one pass over the files:
  (a) set-construction ablation  -- is the conformal set calibration doing the
      work, or would a fixed top-k / fixed-threshold rule serve as well?
  (b) CQR as a second base family -- does the wrapper keep its guarantee when
      the per-candidate interval comes from quantile regression instead of a
      scaled heuristic spread?
  (c) the detector-quality sweep and the 3B model.
Every block is keyed by (measurement file, group, heuristic, alpha, delta,
detector) so that modes are compared only where they were run on the same cell.
"""
import re, sys, glob, os
from collections import defaultdict
from statistics import median

HDR = re.compile(r"(\S+\.jsonl): (\d+) items, group=(\w+), heuristic=(\w+), "
                 r"setcal=(\S+)(.*)")
BLK = re.compile(r"=== alpha=([\d.]+)\s+delta=([\d.]+)\s+detector (.+?) ===")
SET = re.compile(r"set\[(\w+)\]\s+marg hit ([\d.]+)\s+(.*)")
ROW = re.compile(r"(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
METHODS = {"global","plugin","union","sscm","sscm_global","oracle",
           "cqr_global","cqr_plugin","cqr_union","cqr_sscm","cqr_oracle"}


def parse(path):
    hdr, cur, out = None, None, []
    for ln in open(path):
        m = HDR.match(ln)
        if m:
            mode = m.group(5)
            extra = m.group(6).strip()
            if extra: mode += extra.replace(" ", "")
            hdr = dict(meas=m.group(1), group=m.group(3), h=m.group(4), mode=mode)
            continue
        m = BLK.match(ln)
        if m and hdr:
            cur = dict(hdr, alpha=float(m.group(1)), delta=float(m.group(2)),
                       det=m.group(3).strip(), sets={}, rows={})
            out.append(cur); continue
        if cur is None: continue
        m = SET.match(ln)
        if m:
            d = {"marg": float(m.group(2))}
            d.update({k: float(v) for k, v in
                      re.findall(r"P\(in\|(\w+)\)=([\d.]+)", ln)})
            sz = re.search(r"size ([\d.]+)", ln)
            if sz: d["size"] = float(sz.group(1))
            cur["sets"][m.group(1)] = d; continue
        m = ROW.match(ln.rstrip())
        if m and m.group(1) in METHODS:
            cur["rows"][m.group(1)] = dict(marg=float(m.group(2)),
                                           g1=float(m.group(3)),
                                           g2=float(m.group(4)),
                                           w=float(m.group(5)))
    return out


def key(b):
    return (b["meas"], b["group"], b["h"], b["alpha"], b["delta"], b["det"])


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main(d):
    blocks = defaultdict(dict)        # key -> mode -> block
    for p in sorted(glob.glob(os.path.join(d, "*.txt"))):
        tag = os.path.basename(p).split("_")[0]
        for b in parse(p):
            mode = b["mode"] if tag != "gridA" else "mondrian"
            blocks[key(b)].setdefault(mode, b)
            blocks[key(b)]["_tag_" + tag] = True

    # ---- (a) set-construction ablation -------------------------------------
    modes = ["mondrian", "global", "topk(k=1)", "topk(k=2)",
             "thresh(tau=0.1)", "thresh(tau=0.3)"]
    print("=== (a) set construction ===")
    print(f"{'mode':22s} {'n':>4s} {'sethit worst':>12s} {'size':>6s} "
          f"{'cov worst':>10s} {'floor viol':>11s} {'med width':>10s}")
    def row(label, cells, m):
        sh_, sz, cw, fv, wd = [], [], [], 0, []
        for k in cells:
            b = blocks[k][m]
            s = b["sets"].get(m.split("(")[0], {})
            hits = [v for kk, v in s.items() if kk not in ("marg", "size")]
            if hits: sh_.append(min(hits))
            if "size" in s: sz.append(s["size"])
            r = b["rows"].get("sscm")
            if not r: continue
            c = min(r["g1"], r["g2"]); cw.append(c); wd.append(r["w"])
            if c < 1 - b["alpha"] - b["delta"] - 1e-9: fv += 1
        if not cw: return
        print(f"{label:22s} {len(cells):4d} {mean(sh_):12.3f} {mean(sz):6.3f} "
              f"{mean(cw):10.3f} {str(fv)+'/'+str(len(cw)):>11s} "
              f"{median(wd):10.3f}")

    for m in modes[1:]:
        cells = [k for k, v in blocks.items() if m in v and "mondrian" in v]
        if not cells: continue
        row("Mondrian (matched)", cells, "mondrian")
        row("  vs " + m, cells, m)

    # ---- (b) CQR ------------------------------------------------------------
    cq = [v["mondrian"] for v in blocks.values()
          if "mondrian" in v and "cqr_sscm" in v["mondrian"]["rows"]]
    print(f"\n=== (b) CQR base family: {len(cq)} configurations ===")
    print(f"{'method':12s} {'worst cov':>10s} {'med width':>10s} "
          f"{'floor viol':>11s}")
    for fam in ("global", "plugin", "union", "sscm", "oracle"):
        for pre in ("", "cqr_"):
            nm = pre + fam
            cw, wd, fv = [], [], 0
            for b in cq:
                r = b["rows"].get(nm)
                if not r: continue
                c = min(r["g1"], r["g2"]); cw.append(c); wd.append(r["w"])
                if c < 1 - b["alpha"] - b["delta"] - 1e-9: fv += 1
            if cw:
                print(f"{nm:12s} {mean(cw):10.3f} {median(wd):10.3f} "
                      f"{str(fv)+'/'+str(len(cw)):>11s}")
    pair = [(b["rows"]["cqr_sscm"], b["rows"]["cqr_plugin"],
             b["rows"]["cqr_union"], b) for b in cq
            if {"cqr_sscm","cqr_plugin","cqr_union"} <= set(b["rows"])]
    deg = [t for t in pair if "clean" not in t[3]["det"]]
    strict = sum(1 for s, p, u, _ in deg
                 if min(s["g1"], s["g2"]) > min(p["g1"], p["g2"]) + 1e-9
                 and s["w"] < u["w"] - 1e-6)
    print(f"  CQR-SSCM strictly beats both CQR baselines in {strict} of "
          f"{len(deg)} degraded configurations")

    # ---- (c) sweep and 3B ---------------------------------------------------
    for tag, lab in (("sweep", "(c) detector-quality sweep"),
                     ("model3b", "(c) Qwen2.5-VL-3B")):
        bs = [v["mondrian"] for k, v in blocks.items()
              if v.get("_tag_" + tag) and "mondrian" in v]
        if not bs: continue
        fv = sum(1 for b in bs
                 if min(b["rows"]["sscm"]["g1"], b["rows"]["sscm"]["g2"])
                 < 1 - b["alpha"] - b["delta"] - 1e-9)
        ge = sum(1 for b in bs
                 if min(b["rows"]["sscm"]["g1"], b["rows"]["sscm"]["g2"])
                 >= min(b["rows"]["plugin"]["g1"], b["rows"]["plugin"]["g2"]) - 1e-9)
        le = sum(1 for b in bs if b["rows"]["sscm"]["w"] <= b["rows"]["union"]["w"] + 1e-6)
        print(f"\n=== {lab}: {len(bs)} configurations ===")
        print(f"  floor violations {fv}/{len(bs)}   "
              f"SSCM >= plug-in on worst group {ge}/{len(bs)}   "
              f"SSCM <= union width {le}/{len(bs)}")


if __name__ == "__main__":
    main(sys.argv[1])
