"""Controlled chart-measurement benchmark, crossed with the CHART FAMILY.

metro_gen.py varied five factors on a single family (line plot).  A reviewer
asks, fairly, whether the scale effect and the detector behaviour are a property
of measurement or an artefact of line charts.  Here the 2^5 factorial is crossed
with four families that all carry a numeric vertical axis, so a logarithmic
variant exists for each:

    line     the original marker-and-line plot
    bar      vertical bars, target bar outlined
    scatter  unconnected markers
    area     filled line, target marked

Pie and donut charts are deliberately excluded: they have no vertical axis, so
"is the axis logarithmic" is undefined for them and they cannot enter the same
factorial.  That is stated as a limitation rather than papered over.

2^5 x 4 = 128 cells; --per_cell 10 gives 1280 figures, the same size as the
original set, so the two are directly comparable.
"""
import os, json, math, random, argparse, itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UNITS = [("m", "mm", 1e-3), ("g", "mg", 1e-3), ("s", "ms", 1e-3),
         ("V", "mV", 1e-3), ("A", "mA", 1e-3)]
QUANT = ["length", "mass", "duration", "voltage", "current"]
FAMILIES = ["line", "bar", "scatter", "area"]
BLUE, RED = "#3b6fb6", "#c0392b"


def make_figure(cfg, rng, path):
    family, scale, grid, origin, prefixed, many = cfg
    n = 20 if many else 5
    base, pre, factor = UNITS[rng.randrange(len(UNITS))]
    unit = pre if prefixed else base

    if scale == "log":
        lo = 10 ** rng.uniform(0, 1)
        hi = lo * 10 ** rng.uniform(1.5, 2.5)
        ys = [10 ** rng.uniform(math.log10(lo), math.log10(hi)) for _ in range(n)]
    else:
        lo = 0.0 if origin == "zero" else rng.uniform(20, 60)
        hi = lo + rng.uniform(40, 120)
        ys = [rng.uniform(lo + .08 * (hi - lo), hi - .08 * (hi - lo))
              for _ in range(n)]

    xs = list(range(1, n + 1))
    target = rng.randrange(n)
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=110)

    if family == "line":
        ax.plot(xs, ys, marker="o", linewidth=1.1, markersize=4, color=BLUE)
        ax.plot([xs[target]], [ys[target]], marker="o", markersize=9,
                markerfacecolor="none", markeredgecolor=RED, markeredgewidth=1.8)
    elif family == "scatter":
        ax.scatter(xs, ys, s=26, color=BLUE, zorder=3)
        ax.scatter([xs[target]], [ys[target]], s=120, facecolors="none",
                   edgecolors=RED, linewidths=1.8, zorder=4)
    elif family == "bar":
        bottom = (min(ys) / 3.0) if scale == "log" else (lo if origin != "zero" else 0.0)
        bars = ax.bar(xs, [y - bottom for y in ys], bottom=bottom,
                      width=.65 if n == 5 else .8, color=BLUE,
                      edgecolor="white", linewidth=.4)
        bars[target].set_edgecolor(RED); bars[target].set_linewidth(2.0)
    else:  # area
        floor = (min(ys) / 3.0) if scale == "log" else lo
        ax.fill_between(xs, [floor] * n, ys, color=BLUE, alpha=.35)
        ax.plot(xs, ys, linewidth=1.3, color=BLUE)
        ax.plot([xs[target]], [ys[target]], marker="o", markersize=9,
                markerfacecolor="none", markeredgecolor=RED, markeredgewidth=1.8)

    if scale == "log":
        ax.set_yscale("log")
    else:
        ax.set_ylim(lo, hi)
    ax.grid(bool(grid == "on"), linewidth=.5, alpha=.6)
    ax.set_xlabel("sample index")
    ax.set_ylabel(f"{QUANT[UNITS.index((base, pre, factor))]} ({unit})")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

    return dict(value=ys[target], unit=unit, index=xs[target], family=family,
                scale=scale, gridlines=grid, origin=origin,
                unit_prefixed=bool(prefixed), n_marks=n,
                y_min=min(ys), y_max=max(ys), axis_lo=lo, axis_hi=hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/workspace/rehan1/cfmc/data/metro_fam")
    ap.add_argument("--per_cell", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    img_dir = os.path.join(a.out_dir, "images"); os.makedirs(img_dir, exist_ok=True)
    recs = []
    cells = list(itertools.product(FAMILIES, ["linear", "log"], ["on", "off"],
                                   ["zero", "offset"], [False, True], [False, True]))
    for ci, cfg in enumerate(cells):
        for k in range(a.per_cell):
            name = f"f{ci:03d}_{k:03d}.png"
            meta = make_figure(cfg, rng, os.path.join(img_dir, name))
            meta.update(id=name[:-4], image=os.path.join(img_dir, name), cell=ci)
            recs.append(meta)
    rng.shuffle(recs)
    with open(os.path.join(a.out_dir, "metro_pilot.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print("wrote", len(recs), "figures over", len(cells), "cells,",
          len(FAMILIES), "families")


if __name__ == "__main__":
    main()
