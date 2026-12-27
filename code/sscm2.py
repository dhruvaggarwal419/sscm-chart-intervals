"""SSCM, corrected: candidate groups are combined as INTERVALS, not quantiles.

The first version scored a reading as |T(y_hat)-T(y)|/S(x) and took, over the
candidate groups, the largest calibrated quantile.  Both halves of that are
wrong for the setting the paper claims.  T and S are fixed by the axis scale,
which is the very thing assumed unknown at test time, so the score leaked the
group it was supposed to infer; and a quantile under a linear geometry and one
under a logarithmic geometry are not in the same units, so taking their maximum
does not denote anything.

This version keeps every group's own geometry and combines in value space:

    for each candidate g:  I_g = T_g^-1( T_g(y_hat) +- q_g (u_g + eps) S_g )
    output              :  conv( union_g I_g )

Each I_g is a set of values, so the union is well defined whatever the
geometries are, and if the true group lies in the candidate set the output
contains that group's oracle interval by construction - which is exactly what
Theorem 2's proof needs and what the maximum-of-quantiles form did not give.

Calibration still sees true group labels: the asymmetry between calibration
(labelled) and test (unlabelled) is the premise, not a leak.
"""
import os, json, math, random, argparse
from statistics import pstdev, median

EPS = 1e-3


def conf_quantile(v, q):
    if not v: return float("inf")
    v = sorted(v); n = len(v); k = math.ceil((n + 1) * q)
    return v[k - 1] if k <= n else float("inf")


# ---- per-group geometry -----------------------------------------------------
def T(g, v):
    return math.log10(max(v, 1e-12)) if g == "log" else v


def Tinv(g, z):
    return 10.0 ** z if g == "log" else z


def span(g, r):
    if g == "log":
        return max(abs(T(g, r["y_max"]) - T(g, r["y_min"])), 1e-9)
    return max(abs(r["axis_hi"] - r["axis_lo"]), 1e-9)


def u_of(g, r, h):
    """Uncertainty under candidate geometry g, recomputed from raw decodes."""
    S = span(g, r)
    if h == "u_sample" or h == "u_prompt":
        raw = r["raw_sample"] if h == "u_sample" else r["raw_prompt"]
        z = [T(g, v) for v in raw if v is not None and (g != "log" or v > 0)]
        return (pstdev(z) if len(z) > 1 else 0.0) / S
    lo, hi = r.get("stated_lo"), r.get("stated_hi")
    if lo is None or hi is None or hi <= lo or (g == "log" and lo <= 0):
        return 0.0
    return abs(T(g, hi) - T(g, lo)) / 2 / S


def err_of(g, r):
    return abs(T(g, r["y_hat"]) - T(g, r["value"])) / span(g, r)


def interval(g, r, q, h):
    """Value-space interval implied by quantile q under geometry g."""
    S = span(g, r)
    half = q * (u_of(g, r, h) + EPS) * S
    z = T(g, r["y_hat"])
    lo, hi = Tinv(g, z - half), Tinv(g, z + half)
    return (min(lo, hi), max(lo, hi))


# ---- group-free baseline ----------------------------------------------------
def rel_scale(r):
    return max(abs(r["y_hat"]), 1e-9)


def rel_err(r):
    return abs(r["y_hat"] - r["value"]) / rel_scale(r)


def rel_u(r, h):
    raw = r["raw_sample"] if h == "u_sample" else (
        r["raw_prompt"] if h == "u_prompt" else None)
    if raw is None:
        lo, hi = r.get("stated_lo"), r.get("stated_hi")
        if lo is None or hi is None or hi <= lo: return 0.0
        return abs(hi - lo) / 2 / rel_scale(r)
    z = [v for v in raw if v is not None]
    return (pstdev(z) if len(z) > 1 else 0.0) / rel_scale(r)


def load(meas, det, group_key):
    D = {json.loads(l)["id"]: json.loads(l) for l in open(det)}
    out = []
    for l in open(meas):
        r = json.loads(l)
        d = D.get(r["id"])
        if d is None or "raw_sample" not in r: continue
        if group_key == "scale":
            g, p = r["scale"], {"log": d["p_log"], "linear": 1 - d["p_log"]}
        else:
            g, p = str(r["n_marks"]), {"20": d["p_many"], "5": 1 - d["p_many"]}
        out.append(dict(r, g=g, p=p))
    return out


def evaluate(recs, h, alpha, delta, splits, flip=0.0, asym=None, seed=0):
    groups = sorted({r["g"] for r in recs})
    rng = random.Random(seed)
    acc = {m: {"marg": [], "w": [], **{f"cov|{g}": [] for g in groups}}
           for m in ["global", "plugin", "union", "sscm", "oracle"]}
    acc["set"] = {"size": [], "hit": []}

    for _ in range(splits):
        idx = list(range(len(recs))); rng.shuffle(idx)
        n = len(idx); cal = [recs[i] for i in idx[:n // 2]]
        test = [recs[i] for i in idx[n // 2:]]
        dcal = cal[:len(cal) // 2]; ccal = cal[len(cal) // 2:]

        def pof(x):
            p = dict(x["p"]); rate = flip
            if asym is not None:
                src, rr = asym
                rate = rr if x["g"] == src else 0.0
            if rate and rng.random() < rate:
                k = list(p); p = {k[0]: p[k[1]], k[1]: p[k[0]]}
            return p
        pm = {id(x): pof(x) for x in recs}
        P = lambda x: pm[id(x)]
        ghat = lambda x: max(P(x), key=P(x).get)

        t = conf_quantile([1 - P(x)[x["g"]] for x in dcal], 1 - delta)
        qg = {g: conf_quantile([err_of(g, x) / (u_of(g, x, h) + EPS)
                                for x in ccal if x["g"] == g], 1 - alpha)
              for g in groups}
        qhat = {g: conf_quantile([err_of(g, x) / (u_of(g, x, h) + EPS)
                                  for x in ccal if ghat(x) == g], 1 - alpha)
                for g in groups}
        qrel = conf_quantile([rel_err(x) / (rel_u(x, h) + EPS) for x in ccal], 1 - alpha)

        def rec(m, x, iv):
            cov = iv[0] <= x["value"] <= iv[1]
            acc[m]["marg"].append(cov); acc[m][f"cov|{x['g']}"].append(cov)
            acc[m]["w"].append(iv[1] - iv[0])

        def hull(ivs):
            return (min(a for a, _ in ivs), max(b for _, b in ivs))

        for x in test:
            s = rel_scale(x); hw = qrel * (rel_u(x, h) + EPS) * s
            rec("global", x, (x["y_hat"] - hw, x["y_hat"] + hw))
            rec("oracle", x, interval(x["g"], x, qg[x["g"]], h))
            rec("plugin", x, interval(ghat(x), x, qhat[ghat(x)], h))
            rec("union", x, hull([interval(g, x, qg[g], h) for g in groups]))
            G = [k for k, v in P(x).items() if (1 - v) <= t] or [ghat(x)]
            rec("sscm", x, hull([interval(g, x, qg[g], h) for g in G]))
            acc["set"]["size"].append(len(G)); acc["set"]["hit"].append(x["g"] in G)
    return acc, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", required=True); ap.add_argument("--det", required=True)
    ap.add_argument("--group", default="scale", choices=["scale", "n_marks"])
    ap.add_argument("--heuristic", default="u_sample")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--deltas", default="0.05")
    ap.add_argument("--flips", default="0.0")
    ap.add_argument("--asym", default="")
    a = ap.parse_args()
    recs = load(a.meas, a.det, a.group)
    print(f"{os.path.basename(a.meas)}: {len(recs)} items, group={a.group}, "
          f"heuristic={a.heuristic}  [value-space interval union]")
    jobs = ([(0.0, (a.asym.split(":")[0], float(a.asym.split(":")[1])))] if a.asym
            else [(f, None) for f in map(float, a.flips.split(","))])
    for flip, asym in jobs:
        for delta in map(float, a.deltas.split(",")):
            acc, groups = evaluate(recs, a.heuristic, a.alpha, delta, a.splits, flip, asym)
            mean = lambda v: sum(v) / len(v)
            tag = f"asym {asym[0]}:{asym[1]}" if asym else f"flip={flip}"
            print(f"\n=== alpha={a.alpha}  delta={delta}  detector {tag} ===")
            print(f"group-set hit {mean(acc['set']['hit']):.3f} "
                  f"(target >= {1-delta:.2f}), mean size {mean(acc['set']['size']):.3f}")
            cells = " ".join(f"{'cov|'+g:>12s}" for g in groups)
            print(f"{'method':8s} {'marginal':>9s} {cells} {'med width':>11s}")
            for m in ["global", "plugin", "union", "sscm", "oracle"]:
                c = " ".join(f"{mean(acc[m]['cov|'+g]):12.3f}" for g in groups)
                print(f"{m:8s} {mean(acc[m]['marg']):9.3f} {c} {median(acc[m]['w']):11.4f}")
            print(f"  Thm2 floor for sscm: {1-a.alpha-delta:.3f}")
    print("\nDONE")


if __name__ == "__main__":
    main()
