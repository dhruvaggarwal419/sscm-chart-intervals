"""Parse sscm3/sscm5 part files into the paper's tables."""
import re, os, sys, glob
from collections import defaultdict

METHODS = ["global","plugin","union","sscm","sscm_global","oracle",
           "cqr_global","cqr_plugin","cqr_union","cqr_sscm","cqr_oracle"]

def parse_file(path):
    cfg = {}; out = []; cur = None
    for ln in open(path):
        m = re.match(r"(\S+\.jsonl): (\d+) items, group=(\w+), heuristic=(\w+), setcal=(\w+)", ln)
        if m:
            cfg = dict(meas=m.group(1), n=int(m.group(2)), group=m.group(3),
                       h=m.group(4), setcal=m.group(5)); continue
        m = re.match(r"=== alpha=([\d.]+)\s+delta=([\d.]+)\s+detector (.+?) ===", ln)
        if m:
            cur = dict(cfg, alpha=float(m.group(1)), delta=float(m.group(2)),
                       det=m.group(3).strip(), set={}, rows={})
            out.append(cur); continue
        if cur is None: continue
        m = re.match(r"set\[(\w+)\]\s+marg hit ([\d.]+)\s+(.*)", ln)
        if m:
            d = {"marg": float(m.group(2))}
            d.update({k: float(v) for k, v in
                      re.findall(r"P\(in\|(\w+)\)=([\d.]+)", m.group(3))})
            sz = re.search(r"size ([\d.]+)", ln)
            if sz: d["size"] = float(sz.group(1))
            cur["set"][m.group(1)] = d; continue
        m = re.match(r"(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", ln)
        if m and m.group(1) in METHODS:
            cur["rows"][m.group(1)] = dict(marg=float(m.group(2)),
                g1=float(m.group(3)), g2=float(m.group(4)), w=float(m.group(5)))
    return out

def detclass(d):
    if d.startswith("asym"): return "asymmetric"
    r = float(d.split("=")[1])
    return "clean" if r == 0.0 else "symmetric"

def load(pattern):
    recs = []
    for f in sorted(glob.glob(pattern)):
        recs += parse_file(f)
    return recs

def worst_under(r, m):
    """(1-alpha) - min_j cov|j  for method m."""
    if m not in r["rows"]: return None
    R = r["rows"][m]
    return (1 - r["alpha"]) - min(R["g1"], R["g2"])

def grid_table(recs, methods=("global","plugin","union","sscm","oracle"),
               setcal="mondrian"):
    recs = [r for r in recs if r["setcal"] == setcal]
    agg = defaultdict(lambda: defaultdict(list))
    for r in recs:
        k = (r["h"], detclass(r["det"]))
        for m in methods:
            v = worst_under(r, m)
            if v is not None: agg[k][m].append(v)
        if "plugin" in r["rows"] and "sscm" in r["rows"]:
            agg[k]["w"].append(r["rows"]["sscm"]["w"] / max(r["rows"]["plugin"]["w"], 1e-9))
            agg[k]["wu"].append(r["rows"]["sscm"]["w"] / max(r["rows"]["union"]["w"], 1e-9))
        agg[k]["n"].append(1)
    return agg, recs

def counts(recs):
    """Floor violations, win counts, equality on clean."""
    out = dict(total=0, degraded=0, floor_viol=0, sscm_ge_plugin=0,
               sscm_le_union=0, strict_both=0, clean_eq=0, clean=0,
               setmiss_mond=0, setmiss_glob=0)
    for r in recs:
        R = r["rows"]
        if not {"sscm","plugin","union","oracle"} <= set(R): continue
        out["total"] += 1
        floor = 1 - r["alpha"] - r["delta"]
        if min(R["sscm"]["g1"], R["sscm"]["g2"]) < floor - 1e-9: out["floor_viol"] += 1
        tgt = 1 - r["delta"]
        for key, name in (("mondrian","setmiss_mond"), ("global","setmiss_glob")):
            s = r["set"].get(key)
            if s:
                per = [v for k, v in s.items() if k not in ("marg","size")]
                if per and min(per) < tgt - 0.01: out[name] += 1
        ws, wp, wu = R["sscm"]["w"], R["plugin"]["w"], R["union"]["w"]
        cs = min(R["sscm"]["g1"], R["sscm"]["g2"])
        cp = min(R["plugin"]["g1"], R["plugin"]["g2"])
        if detclass(r["det"]) == "clean":
            out["clean"] += 1
            if abs(ws - wp) < 1e-6 and abs(cs - cp) < 1e-9: out["clean_eq"] += 1
        else:
            out["degraded"] += 1
            if cs >= cp - 1e-9: out["sscm_ge_plugin"] += 1
            if ws <= wu + 1e-6: out["sscm_le_union"] += 1
            if cs > cp + 1e-9 and ws < wu - 1e-6: out["strict_both"] += 1
    return out

if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "parts"
    recs = load(os.path.join(base, "gridA_*.txt"))
    print(f"grid configs parsed: {len(recs)}")
    if not recs: sys.exit(0)
    agg, _ = grid_table(recs)
    mean = lambda a: sum(a)/len(a) if a else float("nan")
    print("\n=== Table: worst-true-group undercoverage (Mondrian set cal) ===")
    print(f"{'score':16s} {'detector':11s} {'global':>8s} {'plugin':>8s} {'union':>8s} {'sscm':>8s} {'oracle':>8s} {'w/plug':>7s} {'w/union':>8s} {'n':>4s}")
    for h in ["u_sample","u_prompt","u_stated"]:
        for dc in ["clean","symmetric","asymmetric"]:
            k=(h,dc)
            if k not in agg: continue
            a=agg[k]
            print(f"{h:16s} {dc:11s} {mean(a['global']):8.4f} {mean(a['plugin']):8.4f} "
                  f"{mean(a['union']):8.4f} {mean(a['sscm']):8.4f} {mean(a['oracle']):8.4f} "
                  f"{mean(a['w']):7.2f} {mean(a['wu']):8.2f} {len(a['n']):4d}")
    c = counts(recs)
    print("\n=== counts ===")
    for k,v in c.items(): print(f"  {k:16s} {v}")
