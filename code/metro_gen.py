"""
Lane B (Idea 3) pilot: a *controlled* chart-measurement benchmark.

Reading a value off a plot is not one skill.  It is: find the axis, recover the
scale, locate the mark, convert to the unit.  Existing chart QA sets mix all of
these with whatever a scraped figure happened to look like, so an error cannot
be attributed.  Here every figure is synthesised, so the ground-truth value is
exact and the generating factors are crossed on purpose:

    scale      linear | log          (does the model assume linearity?)
    gridlines  on | off              (does it need rulers?)
    origin     zero | offset         (does it assume the axis starts at 0?)
    unit       plain | prefixed      (kg vs mg: does it track the prefix?)
    marks      few (5) | many (20)   (does clutter break localisation?)

That is a 2^5 factorial with the exact value known, so the paper can report
which factor causes the error rather than one aggregate accuracy number.
"""
import os, json, random, argparse, itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UNITS = [("m", "mm", 1e-3), ("g", "mg", 1e-3), ("s", "ms", 1e-3),
         ("V", "mV", 1e-3), ("A", "mA", 1e-3)]
QUANT = ["length", "mass", "duration", "voltage", "current"]


def make_figure(cfg, rng, path):
    scale, grid, origin, prefixed, many = cfg
    n = 20 if many else 5
    base, pre, factor = UNITS[rng.randrange(len(UNITS))]
    unit = pre if prefixed else base

    if scale == "log":
        lo = 10 ** rng.uniform(0, 1)
        hi = lo * 10 ** rng.uniform(1.5, 2.5)
        ys = [10 ** rng.uniform(__import__("math").log10(lo),
                                __import__("math").log10(hi)) for _ in range(n)]
    else:
        lo = 0.0 if origin == "zero" else rng.uniform(20, 60)
        hi = lo + rng.uniform(40, 120)
        ys = [rng.uniform(lo + .08 * (hi - lo), hi - .08 * (hi - lo)) for _ in range(n)]

    xs = list(range(1, n + 1))
    target = rng.randrange(n)

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=110)
    ax.plot(xs, ys, marker="o", linewidth=1.1, markersize=4, color="#3b6fb6")
    ax.plot([xs[target]], [ys[target]], marker="o", markersize=9,
            markerfacecolor="none", markeredgecolor="#c0392b", markeredgewidth=1.8)
    if scale == "log":
        ax.set_yscale("log")
    else:
        ax.set_ylim(lo, hi)
    if grid == "on":
        ax.grid(True, linewidth=.5, alpha=.6)
    else:
        ax.grid(False)
    ax.set_xlabel("sample index")
    ax.set_ylabel(f"{QUANT[UNITS.index((base, pre, factor))]} ({unit})")
    ax.set_title("")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    return dict(value=ys[target], unit=unit, index=xs[target],
                scale=scale, gridlines=grid, origin=origin,
                unit_prefixed=bool(prefixed), n_marks=n,
                y_min=min(ys), y_max=max(ys), axis_lo=lo, axis_hi=hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/workspace/rehan1/cfmc/data/metro")
    ap.add_argument("--per_cell", type=int, default=25)
    a = ap.parse_args()
    rng = random.Random(0)
    img_dir = os.path.join(a.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    recs = []
    cells = list(itertools.product(["linear", "log"], ["on", "off"],
                                   ["zero", "offset"], [False, True], [False, True]))
    for ci, cfg in enumerate(cells):
        for k in range(a.per_cell):
            name = f"m{ci:02d}_{k:03d}.png"
            meta = make_figure(cfg, rng, os.path.join(img_dir, name))
            meta.update(id=name[:-4], image=os.path.join(img_dir, name), cell=ci)
            recs.append(meta)
    rng.shuffle(recs)      # factor cells must be interleaved: a --limit that
                           # takes a prefix of a cell-ordered file silently
                           # evaluates only the first few factor combinations
    with open(os.path.join(a.out_dir, "metro_pilot.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print("wrote", len(recs), "figures over", len(cells), "factor cells")


if __name__ == "__main__":
    main()
