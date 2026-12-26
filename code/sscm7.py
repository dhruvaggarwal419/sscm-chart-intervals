"""SSCM for a SINGLE-GEOMETRY domain (real charts, object counting).

On the generated figures the groups carry different axis transforms, so the
candidates have to be combined as value intervals (sscm3.py).  On ChartQA and on
COCO counting there is no axis transform to recover: the score is
|y_hat - y| / max(|y_hat|, 1) for every group, one geometry throughout.  The
hull of {y_hat +- q_k u s : k in G} is then exactly y_hat +- (max_k q_k) u s, so
the two constructions coincide and this file implements the cheaper form.

What does NOT coincide is the calibration of the candidate set, and that is why
these domains are re-run here: the set is calibrated per true group
(Eq. 9 of the paper) and always retains the detector's own answer.

Records are pre-normalised: {id, g, y, y_hat, scale_s, err, u_sample, u_prompt,
u_stated}.  Detector file: {id, <key>, p_pos} giving P(group = positive).
"""
import os, json, math, random, argparse
from statistics import median

EPS = 1e-3
METHODS = ["global", "plugin", "union", "sscm", "sscm_global", "oracle"]


def conf_quantile(v, q):
    if not v: return float("inf")
    v = sorted(v); n = len(v); k = math.ceil((n + 1) * q)
    return v[k - 1] if k <= n else float("inf")


def load(meas, det, pos, neg, detkey):
    D = {}
    for l in open(det):
        d = json.loads(l); D[d["id"]] = d
    out = []
    for l in open(meas):
        r = json.loads(l)
        d = D.get(r["id"])
        if d is None: continue
        if r.get("g") not in (pos, neg): continue
        p = float(d["p_pos"])
        out.append(dict(r, p={pos: p, neg: 1.0 - p}))
    return out


def evaluate(recs, h, alpha, delta, splits, setcal="mondrian", seed=0, flip=0.0,
             asym=None):
    groups = sorted({r["g"] for r in recs})
    rng = random.Random(seed)
    acc = {m: {"marg": [], "w": [], **{f"cov|{g}": [] for g in groups}}
           for m in METHODS}
    acc["set"] = {"size": [], "hit": [], **{f"hit|{g}": [] for g in groups}}
    acc["setG"] = {"size": [], "hit": [], **{f"hit|{g}": [] for g in groups}}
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

        t_glob = conf_quantile([1 - P(x)[x["g"]] for x in dcal], 1 - delta)
        t_mond = {g: conf_quantile([1 - P(x)[g] for x in dcal if x["g"] == g],
                                   1 - delta) for g in groups}

        def G_global(x):
            return [g for g in groups if (1 - P(x)[g]) <= t_glob] or [ghat(x)]

        def G_mond(x):
            S = [g for g in groups if (1 - P(x)[g]) <= t_mond[g]]
            k = ghat(x)
            return S if k in S else ([k] + S)

        Gfun = G_mond if setcal == "mondrian" else G_global
        sc = lambda x: x["err"] / (x[h] + EPS)
        qg = {g: conf_quantile([sc(x) for x in ccal if x["g"] == g], 1 - alpha)
              for g in groups}
        qhat = {g: conf_quantile([sc(x) for x in ccal if ghat(x) == g], 1 - alpha)
                for g in groups}
        qrel = conf_quantile([sc(x) for x in ccal], 1 - alpha)

        split_acc = {m: {"w": [], **{g: [] for g in groups}} for m in METHODS}

        def rec(m, x, q):
            hw = q * (x[h] + EPS) * x["scale_s"]
            cov = abs(x["y_hat"] - x["y"]) <= hw
            acc[m]["marg"].append(cov); acc[m][f"cov|{x['g']}"].append(cov)
            acc[m]["w"].append(2 * hw)
            split_acc[m][x["g"]].append(cov); split_acc[m]["w"].append(2 * hw)

        for x in test:
            G = Gfun(x); Gg = G_global(x)
            rec("global", x, qrel)
            rec("oracle", x, qg[x["g"]])
            rec("plugin", x, qhat[ghat(x)])
            rec("union", x, max(qg[g] for g in groups))
            rec("sscm", x, max(qg[g] for g in G))
            rec("sscm_global", x, max(qg[g] for g in Gg))
            acc["set"]["size"].append(len(G))
            hit = x["g"] in G
            acc["set"]["hit"].append(hit); acc["set"][f"hit|{x['g']}"].append(hit)
            acc["setG"]["size"].append(len(Gg))
            hg = x["g"] in Gg
            acc["setG"]["hit"].append(hg); acc["setG"][f"hit|{x['g']}"].append(hg)
        for m in METHODS:
            sa = split_acc[m]
            if not sa["w"]: continue
            cs = [sum(sa[g]) / len(sa[g]) for g in groups if sa[g]]
            per[m]["wc"].append(min(cs) if cs else float("nan"))
            per[m]["w"].append(median(sa["w"]))
    return acc, groups, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", required=True); ap.add_argument("--det", required=True)
    ap.add_argument("--pos", required=True); ap.add_argument("--neg", required=True)
    ap.add_argument("--heuristic", default="u_sample")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--deltas", default="0.05")
    ap.add_argument("--setcal", default="mondrian", choices=["mondrian", "global"])
    ap.add_argument("--flips", default="0.0")
    a = ap.parse_args()
    recs = load(a.meas, a.det, a.pos, a.neg, "g")
    ng = {}
    for r in recs: ng[r["g"]] = ng.get(r["g"], 0) + 1
    print(f"{os.path.basename(a.meas)}: {len(recs)} items  groups {ng}  "
          f"heuristic={a.heuristic}  setcal={a.setcal}")
    for flip in map(float, a.flips.split(",")):
        for delta in map(float, a.deltas.split(",")):
            acc, groups, per = evaluate(recs, a.heuristic, a.alpha, delta,
                                        a.splits, a.setcal, flip=flip)
            mean = lambda v: sum(v) / len(v) if v else float("nan")
            print(f"\n=== alpha={a.alpha}  delta={delta}  detector flip={flip} ===")
            for key in ("set", "setG"):
                s = acc[key]
                ph = " ".join(f"P(in|{g})={mean(s['hit|'+g]):.3f}" for g in groups)
                lbl = a.setcal if key == "set" else "global"
                print(f"set[{lbl:8s}] marg hit {mean(s['hit']):.3f}  {ph}  "
                      f"size {mean(s['size']):.3f}  (target >= {1-delta:.2f})")
            cells = " ".join(f"{'cov|'+g:>12s}" for g in groups)
            print(f"{'method':12s} {'marginal':>9s} {cells} {'med width':>11s}")
            for m in METHODS:
                c = " ".join(f"{mean(acc[m]['cov|'+g]):12.3f}" for g in groups)
                print(f"{m:12s} {mean(acc[m]['marg']):9.3f} {c} "
                      f"{median(acc[m]['w']):11.4f}")
            print(f"  Thm2 floor (group-conditional): {1-a.alpha-delta:.3f}")
            def pstat(ma, mb, key, want_neg):
                xa, xb = per[ma][key], per[mb][key]
                n = min(len(xa), len(xb))
                if n < 2: return
                d = [xa[i] - xb[i] for i in range(n)]
                mu = sum(d) / n
                sd = (sum((x - mu) ** 2 for x in d) / (n - 1)) ** .5
                se = sd / n ** .5
                good = (mu < 0) if want_neg else (mu > 0)
                star = "*" if abs(mu) > 2 * se else " "
                return f"{mu:+9.4f} +- {se:.4f}{star}"
            print("  paired over splits:")
            for ma, mb, key, wn, lab in [
                    ("sscm", "plugin", "wc", False, "worst-group cov, SSCM - plug-in"),
                    ("sscm", "oracle", "wc", False, "worst-group cov, SSCM - oracle"),
                    ("sscm", "union", "wc", False, "worst-group cov, SSCM - union"),
                    ("sscm", "global", "wc", False, "worst-group cov, SSCM - global"),
                    ("sscm", "union", "w", True, "median width, SSCM - union"),
                    ("sscm", "plugin", "w", True, "median width, SSCM - plug-in")]:
                s = pstat(ma, mb, key, wn)
                if s: print(f"    {lab:36s} {s}")
    print("\nDONE")


if __name__ == "__main__":
    main()
