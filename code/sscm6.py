"""[fallback: candidate set always contains the detector argmax]

SSCM with per-split paired statistics (built on sscm3.py).

Every number in the grid is a mean over 200 random calibration/test splits.
That average hides how much the split itself matters, and it gives a reviewer
no way to tell a 0.012 coverage gain from noise.  This version keeps each
split's own worst-group coverage and median width per method, and reports the
PAIRED difference across splits (same split, both methods) with a Monte-Carlo
standard error and the fraction of splits in which each inequality holds.

The interval reported is over splits of a fixed dataset, so it quantifies the
variability of the PROCEDURE, not sampling error of the data distribution.  It
is labelled that way in the paper.

Original docstring follows.

SSCM with GROUP-CONDITIONAL (Mondrian) calibration of the candidate set.

sscm2.py calibrated the candidate set with a single global threshold on the
non-conformity score s(x) = 1 - phat_{g(x)}(x).  That buys only

    P( g(X) in G(X) ) >= 1 - delta                                   (marginal)

and so Theorem 2 could only be stated marginally.  Here the inclusion score is
calibrated SEPARATELY for every true calibration group:

    s_j(x) = 1 - phat_j(x)
    t_j    = conformal (1-delta) quantile of { s_j(x) : x in D_cal, g(x) = j }
    G(x)   = { j : s_j(x) <= t_j }          (empty -> all groups, conservative)

Within-group exchangeability of {x in D_cal : g(x)=j} and the test point given
g(X)=j gives the GROUP-CONDITIONAL set guarantee

    P( j in G(X) | g(X) = j ) >= 1 - delta                           (Mondrian)

and the value-space hull argument then upgrades Theorem 2 to

    P( Y in C_SSCM(X) | g(X) = j ) >= 1 - alpha - delta.

Set-construction ablations (--setcal): global | mondrian | topk | thresh.
Timing of the extra work SSCM does per test point is reported as overhead.
"""
import os, json, math, random, argparse, time
from statistics import pstdev, median

EPS = 1e-3


def conf_quantile(v, q):
    if not v: return float("inf")
    v = sorted(v); n = len(v); k = math.ceil((n + 1) * q)
    return v[k - 1] if k <= n else float("inf")


def T(g, v):
    return math.log10(max(v, 1e-12)) if g == "log" else v


def Tinv(g, z):
    if g != "log":
        return z
    # A badly wrong group can make the half-width on the log axis hundreds of
    # decades.  Mapping that back with 10**z overflows the float range; the
    # interval is then unbounded above (or has zero as its lower end), which is
    # what we return, so that the run reports an honest infinite width instead
    # of crashing.
    if z > 300.0:
        return float("inf")
    if z < -300.0:
        return 0.0
    return 10.0 ** z


def span(g, r):
    if g == "log":
        return max(abs(T(g, r["y_max"]) - T(g, r["y_min"])), 1e-9)
    return max(abs(r["axis_hi"] - r["axis_lo"]), 1e-9)


def u_of(g, r, h):
    S = span(g, r)
    if h in ("u_sample", "u_prompt"):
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
    S = span(g, r)
    half = q * (u_of(g, r, h) + EPS) * S
    z = T(g, r["y_hat"])
    lo, hi = Tinv(g, z - half), Tinv(g, z + half)
    return (min(lo, hi), max(lo, hi))


def rel_scale(r): return max(abs(r["y_hat"]), 1e-9)
def rel_err(r):   return abs(r["y_hat"] - r["value"]) / rel_scale(r)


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


METHODS = ["global", "plugin", "union", "sscm", "sscm_global", "oracle"]


def evaluate(recs, h, alpha, delta, splits, flip=0.0, asym=None, seed=0,
             setcal="mondrian", topk=1, tau=0.1):
    groups = sorted({r["g"] for r in recs})
    rng = random.Random(seed)
    acc = {m: {"marg": [], "w": [], **{f"cov|{g}": [] for g in groups}}
           for m in METHODS}
    acc["set"] = {"size": [], "hit": [], "empty": [],
                  **{f"hit|{g}": [] for g in groups}}
    acc["setG"] = {"size": [], "hit": [], **{f"hit|{g}": [] for g in groups}}
    tm = {"base": 0.0, "sscm": 0.0, "n": 0}
    per = {m: {"wc": [], "w": []} for m in METHODS}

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

        # --- candidate-set calibration -----------------------------------
        t_glob = conf_quantile([1 - P(x)[x["g"]] for x in dcal], 1 - delta)
        t_mond = {g: conf_quantile([1 - P(x)[g] for x in dcal if x["g"] == g],
                                   1 - delta) for g in groups}

        def G_global(x):
            return [g for g in groups if (1 - P(x)[g]) <= t_glob] or [ghat(x)]

        def G_mond(x):
            # Always keep the detector's own answer.  Any superset of
            # {j : s_j(x) <= t_j} inherits the Proposition-1 guarantee, so this
            # is free; it makes G non-empty by construction and collapses to a
            # singleton exactly when the detector is right and confident, which
            # is what lets SSCM switch itself off on a clean detector.
            S = [g for g in groups if (1 - P(x)[g]) <= t_mond[g]]
            k = ghat(x)
            return S if k in S else ([k] + S)

        def G_topk(x):
            return sorted(groups, key=lambda g: P(x)[g], reverse=True)[:topk]

        def G_thresh(x):
            return [g for g in groups if P(x)[g] >= tau] or [ghat(x)]

        Gfun = {"global": G_global, "mondrian": G_mond,
                "topk": G_topk, "thresh": G_thresh}[setcal]

        qg = {g: conf_quantile([err_of(g, x) / (u_of(g, x, h) + EPS)
                                for x in ccal if x["g"] == g], 1 - alpha)
              for g in groups}
        qhat = {g: conf_quantile([err_of(g, x) / (u_of(g, x, h) + EPS)
                                  for x in ccal if ghat(x) == g], 1 - alpha)
                for g in groups}
        qrel = conf_quantile([rel_err(x) / (rel_u(x, h) + EPS) for x in ccal],
                             1 - alpha)

        split_acc = {m: {"w": [], **{g: [] for g in groups}} for m in METHODS}

        def rec(m, x, iv):
            cov = iv[0] <= x["value"] <= iv[1]
            acc[m]["marg"].append(cov); acc[m][f"cov|{x['g']}"].append(cov)
            acc[m]["w"].append(iv[1] - iv[0])
            split_acc[m][x["g"]].append(cov); split_acc[m]["w"].append(iv[1] - iv[0])

        def hull(ivs):
            return (min(a for a, _ in ivs), max(b for _, b in ivs))

        t0 = time.perf_counter()
        for x in test:
            rec("plugin", x, interval(ghat(x), x, qhat[ghat(x)], h))
        tm["base"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        sets = [Gfun(x) for x in test]
        for x, G in zip(test, sets):
            rec("sscm", x, hull([interval(g, x, qg[g], h) for g in G]))
        tm["sscm"] += time.perf_counter() - t0
        tm["n"] += len(test)

        for x, G in zip(test, sets):
            s = rel_scale(x); hw = qrel * (rel_u(x, h) + EPS) * s
            rec("global", x, (x["y_hat"] - hw, x["y_hat"] + hw))
            rec("oracle", x, interval(x["g"], x, qg[x["g"]], h))
            rec("union", x, hull([interval(g, x, qg[g], h) for g in groups]))
            Gg = G_global(x)
            rec("sscm_global", x, hull([interval(g, x, qg[g], h) for g in Gg]))
            acc["set"]["size"].append(len(G))
            hit = x["g"] in G
            acc["set"]["hit"].append(hit); acc["set"][f"hit|{x['g']}"].append(hit)
            acc["set"]["empty"].append(
                not [g for g in groups if (1 - P(x)[g]) <= t_mond[g]])
            acc["setG"]["size"].append(len(Gg))
            hg = x["g"] in Gg
            acc["setG"]["hit"].append(hg); acc["setG"][f"hit|{x['g']}"].append(hg)
        for m in METHODS:
            sa = split_acc[m]
            if not sa["w"]: continue
            cs = [sum(sa[g]) / len(sa[g]) for g in groups if sa[g]]
            per[m]["wc"].append(min(cs) if cs else float("nan"))
            per[m]["w"].append(median(sa["w"]))
    return acc, groups, tm, per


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
    ap.add_argument("--setcal", default="mondrian",
                    choices=["global", "mondrian", "topk", "thresh"])
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--tau", type=float, default=0.1)
    a = ap.parse_args()
    recs = load(a.meas, a.det, a.group)
    print(f"{os.path.basename(a.meas)}: {len(recs)} items, group={a.group}, "
          f"heuristic={a.heuristic}, setcal={a.setcal}"
          + (f" (k={a.topk})" if a.setcal == "topk" else "")
          + (f" (tau={a.tau})" if a.setcal == "thresh" else ""))
    jobs = ([(0.0, (a.asym.split(":")[0], float(a.asym.split(":")[1])))] if a.asym
            else [(f, None) for f in map(float, a.flips.split(","))])
    for flip, asym in jobs:
        for delta in map(float, a.deltas.split(",")):
            acc, groups, tm, per = evaluate(recs, a.heuristic, a.alpha, delta,
                                       a.splits, flip, asym, setcal=a.setcal,
                                       topk=a.topk, tau=a.tau)
            mean = lambda v: sum(v) / len(v) if v else float("nan")
            tag = f"asym {asym[0]}:{asym[1]}" if asym else f"flip={flip}"
            print(f"\n=== alpha={a.alpha}  delta={delta}  detector {tag} ===")
            ph = " ".join(f"P(in|{g})={mean(acc['set']['hit|'+g]):.3f}"
                          for g in groups)
            print(f"set[{a.setcal}]  marg hit {mean(acc['set']['hit']):.3f}  "
                  f"{ph}  (target >= {1-delta:.2f})  size "
                  f"{mean(acc['set']['size']):.3f}  empty "
                  f"{mean(acc['set']['empty']):.3f}")
            phg = " ".join(f"P(in|{g})={mean(acc['setG']['hit|'+g]):.3f}"
                           for g in groups)
            print(f"set[global]   marg hit {mean(acc['setG']['hit']):.3f}  "
                  f"{phg}  size {mean(acc['setG']['size']):.3f}")
            cells = " ".join(f"{'cov|'+g:>12s}" for g in groups)
            print(f"{'method':12s} {'marginal':>9s} {cells} {'med width':>11s}")
            for m in METHODS:
                c = " ".join(f"{mean(acc[m]['cov|'+g]):12.3f}" for g in groups)
                print(f"{m:12s} {mean(acc[m]['marg']):9.3f} {c} "
                      f"{median(acc[m]['w']):11.4f}")
            print(f"  Thm2 floor (group-conditional): {1-a.alpha-delta:.3f}")
            def pstat(ma, mb, key, better="gt"):
                xa, xb = per[ma][key], per[mb][key]
                n = min(len(xa), len(xb))
                if n < 2: return None
                d = [xa[i] - xb[i] for i in range(n)]
                mu = sum(d) / n
                sd = (sum((x - mu) ** 2 for x in d) / (n - 1)) ** .5
                se = sd / n ** .5
                frac = (sum(1 for x in d if x > 1e-12) if better == "gt"
                        else sum(1 for x in d if x < -1e-12)) / n
                return mu, se, frac, n
            print("  paired over splits (mean diff, MC s.e., frac of splits):")
            for _m1, _m2, _key, _bet, lab in [
                    ("sscm", "plugin", "wc", "gt", "worst-group coverage, SSCM - plug-in"),
                    ("sscm", "oracle", "wc", "gt", "worst-group coverage, SSCM - oracle"),
                    ("sscm", "union", "w", "lt", "median width, SSCM - union"),
                    ("sscm", "plugin", "w", "lt", "median width, SSCM - plug-in")]:
                r = pstat(_m1, _m2, _key, _bet)
                if r:
                    mu, se, frac, n = r
                    star = "*" if abs(mu) > 2 * se else " "
                    print(f"    {lab:42s} {mu:+9.4f} +- {se:.4f}{star}  "
                          f"{frac*100:5.1f}%  (n={n})")
            ov = (tm['sscm'] - tm['base']) / max(tm['n'], 1) * 1e6
            print(f"  overhead vs plug-in: {ov:+.1f} us/item "
                  f"(plug-in {tm['base']/max(tm['n'],1)*1e6:.1f} us/item)")
    print("\nDONE")


if __name__ == "__main__":
    main()
