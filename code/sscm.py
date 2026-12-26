"""
Stratum-Set Conformal Measurement (SSCM).

Setting.  A model reads a value off a figure; we want an interval around that
reading with a coverage guarantee *conditional on the kind of figure it is* -
log axes are far harder than linear ones, so one global interval over-covers
the easy figures and under-covers the hard ones.  Mondrian conformal solves
this when the group is known.  Here it is not: at test time nobody labels the
axis as logarithmic, the system has to infer it.

What is actually true about Mondrian with an inferred group (this corrects the
usual informal claim that detector errors "break the guarantee"):

  The group map may be ANY deterministic function of x, a noisy classifier
  included, so Mondrian calibrated on the PREDICTED group g_hat stays valid
  conditional on g_hat.  What is lost is coverage conditional on the TRUE
  group g, which is the thing anyone actually wants.

Theorem 1 (plug-in Mondrian, true-group coverage).  Let p_j be the detector's
precision on group j and r_j its recall.  Then
        P(Y in C(X) | g(X)=j)  >=  r_j * (1 - alpha / p_j)_+ .
The bound is vacuous as soon as precision drops to alpha, and no amount of
calibration data repairs it: the quantile is simply calibrated on the wrong
population.

Theorem 2 (SSCM).  Calibrate q_k on calibration points whose TRUE group is k.
At test time emit a conformal group SET G(x) with P(g(X) in G(X)) >= 1 - delta,
and use the widest candidate quantile:
        C(x) = y_hat(x)  +-  max_{k in G(x)} q_k * (u(x) + eps).
Then for every group j
        P(Y in C(X) | g(X)=j)  >=  1 - alpha - delta_j ,   delta_j = P(j not in G | g=j).
Proof.  On the event {j in G(X)} we have max_{k in G} q_k >= q_j, so C(x)
contains the oracle-group interval C_j(x), whose coverage conditional on g=j is
at least 1-alpha by exchangeability within group j.  Subtracting the failure
event gives the claim.  []

So SSCM converts a multiplicative loss that precision can destroy into an
additive one that the group-set level controls, and delta is itself chosen by
the user rather than inherited from whatever the detector happens to do.
"""
import json, math, random, argparse, statistics, collections, os

EPS = 1e-3


def conf_quantile(v, q):
    if not v: return float("inf")
    v = sorted(v); n = len(v)
    k = math.ceil((n + 1) * q)
    return v[k - 1] if k <= n else float("inf")


def load(meas_path, det_path, group_key):
    det = {json.loads(l)["id"]: json.loads(l) for l in open(det_path)}
    out = []
    for l in open(meas_path):
        r = json.loads(l)
        d = det.get(r["id"])
        if d is None: continue
        if group_key == "scale":
            g = r["scale"]
            p = {"log": d["p_log"], "linear": 1 - d["p_log"]}
        elif group_key == "n_marks":
            g = str(r["n_marks"])
            p = {"20": d["p_many"], "5": 1 - d["p_many"]}
        else:
            # generic: the measurement record carries its own group label in
            # "g" and the detector reports p_pos for the positive class.
            g = r["g"]
            pos, neg = group_key.split(":")[1:]
            p = {pos: d["p_pos"], neg: 1 - d["p_pos"]}
        out.append(dict(r, g=g, p=p))
    return out


def group_set(x, t):
    """Conformal group set: keep every candidate whose nonconformity 1-p is
    within the calibrated threshold.  Never empty - fall back to the argmax."""
    s = [k for k, v in x["p"].items() if (1 - v) <= t]
    return s or [max(x["p"], key=x["p"].get)]


def evaluate(recs, h, alpha, delta, n_splits, seed=0, flip=0.0, asym=None):
    rng = random.Random(seed)
    groups = sorted({r["g"] for r in recs})
    acc = collections.defaultdict(lambda: collections.defaultdict(list))

    for _ in range(n_splits):
        r = list(recs); rng.shuffle(r)
        n = len(r) // 3
        det_cal, cal, test = r[:n], r[n:2 * n], r[2 * n:]

        # Detector degradation.  Symmetric noise largely cancels between the
        # two buckets, so it is a weak test; the damaging case is ASYMMETRIC -
        # a hard group leaking into an easy bucket, which contaminates that
        # bucket's quantile downwards and under-covers the hard group.
        def pof(x):
            p = dict(x["p"])
            rate = flip
            if asym is not None:
                src, rate = asym
                if x["g"] != src:
                    rate = 0.0
            if rate and rng.random() < rate:
                ks = list(p); p = {ks[0]: p[ks[1]], ks[1]: p[ks[0]]}
            return p

        pmap = {id(x): pof(x) for x in recs}
        def P(x): return pmap[id(x)]
        def ghat(x): return max(P(x), key=P(x).get)

        # ---- conformal group set threshold at level delta ----
        t = conf_quantile([1 - P(x)[x["g"]] for x in det_cal], 1 - delta)

        # ---- quantiles ----
        q_glob = conf_quantile([x["err"] / (x[h] + EPS) for x in cal], 1 - alpha)
        q_true = {g: conf_quantile([x["err"] / (x[h] + EPS) for x in cal if x["g"] == g],
                                   1 - alpha) for g in groups}
        q_hat = {g: conf_quantile([x["err"] / (x[h] + EPS) for x in cal if ghat(x) == g],
                                  1 - alpha) for g in groups}

        def record(name, x, qv):
            cov = x["err"] <= qv * (x[h] + EPS)
            acc[name]["marg"].append(cov)
            acc[name][f"cov|{x['g']}"].append(cov)
            acc[name][f"w|{x['g']}"].append(qv * (x[h] + EPS))
            acc[name]["w"].append(qv * (x[h] + EPS))

        for x in test:
            record("global", x, q_glob)
            record("oracle", x, q_true[x["g"]])            # not implementable
            record("plugin", x, q_hat[ghat(x)])            # standard practice
            # the simplest conservative alternative: ignore the detector
            # entirely and always take the widest stratum quantile.  This needs
            # no detector, so if SSCM does not beat it the detector-set
            # machinery is buying nothing.
            record("union", x, max(q_true[k] for k in groups))
            G = [k for k, v in P(x).items() if (1 - v) <= t] or [ghat(x)]
            record("sscm", x, max(q_true[k] for k in G))   # ours
            acc["sscm"]["setsize"].append(len(G))
            acc["sscm"]["hit"].append(x["g"] in G)

        # detector precision / recall, for Theorem 1
        for g in groups:
            tp = sum(1 for x in test if ghat(x) == g and x["g"] == g)
            acc["det"][f"prec|{g}"].append(tp / max(1, sum(1 for x in test if ghat(x) == g)))
            acc["det"][f"rec|{g}"].append(tp / max(1, sum(1 for x in test if x["g"] == g)))
    return acc, groups


def mean(v): return statistics.mean(v) if v else float("nan")
def sd(v): return statistics.pstdev(v) if v else float("nan")
def med(v):
    v = sorted(v); return v[len(v)//2] if v else float("nan")


def report(acc, groups, alpha, delta, flip, asym=None):
    tag = f"flip={flip}" if asym is None else f"ASYMMETRIC {asym[0]}->other rate={asym[1]}"
    print(f"\n=== alpha={alpha}  delta={delta}  detector {tag} ===")
    dhit = mean(acc["sscm"]["hit"])
    print(f"group-set hit rate {dhit:.3f} (target >= {1-delta:.2f}), "
          f"mean set size {mean(acc['sscm']['setsize']):.3f}")
    for g in groups:
        p, r = mean(acc["det"][f"prec|{g}"]), mean(acc["det"][f"rec|{g}"])
        b1 = max(0.0, r * (1 - alpha / p)) if p > 0 else 0.0
        print(f"  detector on g={g:7s}: precision {p:.3f} recall {r:.3f} "
              f"-> Thm1 bound {b1:.3f}")
    print(f"{'method':8s} {'marginal':>9s} " +
          " ".join(f"{'cov|'+g:>12s}" for g in groups) + f" {'med width':>10s}")
    for m in ["global", "plugin", "union", "sscm", "oracle"]:
        cells = " ".join(f"{mean(acc[m]['cov|'+g]):12.3f}" for g in groups)
        print(f"{m:8s} {mean(acc[m]['marg']):9.3f} {cells} {med(acc[m]['w']):10.4f}")
    print(f"  Thm2 floor for sscm: {1-alpha-delta:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--group", default="scale",
                    help='scale | n_marks | generic:<pos>:<neg>  '
                         '(generic reads r["g"] and d["p_pos"])')
    ap.add_argument("--heuristic", default="u_sample")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--deltas", default="0.05,0.1")
    ap.add_argument("--flips", default="0.0,0.1,0.25,0.4")
    ap.add_argument("--asym", default="", help="e.g. log:0.5  (only that group is misdetected)")
    a = ap.parse_args()

    recs = load(a.meas, a.det, a.group)
    print(f"{os.path.basename(a.meas)} x {os.path.basename(a.det)}: "
          f"{len(recs)} items, group={a.group}, heuristic={a.heuristic}")
    if a.asym:
        src, rate = a.asym.split(":")
        for delta in [float(x) for x in a.deltas.split(",")]:
            acc, groups = evaluate(recs, a.heuristic, a.alpha, delta, a.splits,
                                   asym=(src, float(rate)))
            report(acc, groups, a.alpha, delta, 0.0, asym=(src, float(rate)))
    else:
        for flip in [float(x) for x in a.flips.split(",")]:
            for delta in [float(x) for x in a.deltas.split(",")]:
                acc, groups = evaluate(recs, a.heuristic, a.alpha, delta,
                                       a.splits, flip=flip)
                report(acc, groups, a.alpha, delta, flip)
    print("\nDONE")


if __name__ == "__main__":
    main()

