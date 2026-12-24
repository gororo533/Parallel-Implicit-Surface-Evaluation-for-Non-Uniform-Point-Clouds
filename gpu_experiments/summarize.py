#!/usr/bin/env python3
"""Tables and figures from results/gpu/*/per_case.csv  ->  results/gpu/SUMMARY.md and results/gpu/fig_*.png

Speedup = time of 1 thread/query divided by the time of the method on the same input; groups show the geometric mean.
Experiments that have not been run are skipped; unfinished ones are summarized over the finished inputs.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results/gpu"
NAME = {"warp": "1 warp/query", "multi": "adaptive lanes", "cell": "shared neighbors"}
COLOR = {"warp": "#64A0E8", "multi": "#C8590E", "cell": "#25599A"}
MARKER = {"warp": "o", "multi": "^", "cell": "s"}
SIZE = {"n100k": 1e5, "n250k": 2.5e5, "n500k": 5e5, "n1m": 1e6, "n2m": 2e6}


def load(experiment):
    path = OUT/experiment/"per_case.csv"
    if not path.exists():
        return []
    text = {"id", "dataset", "model", "cloud", "query", "points", "queries"}
    with open(path) as f:
        return [{k: v if k in text else float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def gmean(x):
    return float(np.exp(np.mean(np.log(x))))


def speedup(rows, method, base="thread"):
    return gmean([r[f"{base}_ms"]/r[f"{method}_ms"] for r in rows])


def groups(rows, *keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(k(r) if callable(k) else r[k] for k in keys), []).append(r)
    return out


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|"*len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def data_name(r):
    if r["dataset"] == "stanford":
        return "Stanford " + r["cloud"].split("_")[0][1:].replace("m", "M")
    return {"pcpnet": "PCPNet", "synthetic": "Synthetic", "hotspot": "Hot spot"}[r["dataset"]]


def order(key):
    """grid64 before grid128"""
    return [int(k[4:]) if isinstance(k, str) and k.startswith("grid") else 0 if k == "near" else k for k in key]


def three(rows):
    return [f"{speedup(rows, m):.2f}" for m in NAME]


def tables():
    md = ["# GPU results", "", "Speedup over 1 thread/query (geometric mean) unless a unit is given.", ""]

    if rows := load("benchmark"):
        fastest = [min(("thread", *NAME), key=lambda m: r[f"{m}_ms"]) for r in rows]
        md += [f"## benchmark ({len(rows)} inputs)", ""]
        md += table(["data", "queries", "n", *NAME.values()],
                    [[*k, len(g), *three(g)] for k, g in groups(rows, data_name, "query").items()] + [["all", "", len(rows), *three(rows)]])
        md += ["Fastest on: " + ", ".join(f"{NAME.get(m, '1 thread/query')} {fastest.count(m)}" for m in ("thread", *NAME)), ""]

    if rows := load("ablation"):
        near = [r for r in rows if r["query"] == "near"]
        grid = [r for r in rows if r["query"] != "near"]
        steps = [("1 warp/query", "+ SoA", "warp", "warp_base"), ("adaptive lanes", "+ SoA", "multi", "multi_base"),
                 ("shared neighbors", "+ shared-memory tile", "cell_tile", "cell_base"),
                 ("shared neighbors", "+ split into items of 8", "cell_tile_split", "cell_base"),
                 ("shared neighbors", "+ SoA", "cell", "cell_base")]
        md += [f"## ablation ({len(rows)} inputs), speedup over the same method without the optimizations", ""]
        md += table(["method", "setting", "all", "near", "grid"],
                    [[m, s, *(f"{speedup(g, new, old):.2f}" if g else "-" for g in (rows, near, grid))] for m, s, new, old in steps])

    for name, keys, header in (("hotspot", ("model", "query", "cloud"), ["shape", "queries", "hot spot"]),
                               ("density", (lambda r: data_name(r), "query", lambda r: (r["cloud"].split("_") + ["uniform"])[1]),
                                ["data", "queries", "sampling"]),
                               ("sweep_grid", (data_name, "query"), ["data", "queries"]),
                               ("sweep_points", (lambda r: r["dataset"], "query", "n_points", "radius"), ["data", "queries", "N", "r"]),
                               ("sweep_radius", (lambda r: r["dataset"], "n_points", "query", "radius"), ["data", "N", "queries", "r"]),
                               ("sweep_queries", (data_name, "n_queries"), ["data", "M"])):
        if rows := load(name):
            show = lambda v: f"{v:g}" if isinstance(v, float) and v < 1 else f"{v:,.0f}" if isinstance(v, float) else v
            md += [f"## {name} ({len(rows)} inputs)", ""]
            md += table([*header, "n", "Gini", *NAME.values()],
                        [[*map(show, k), len(g), f"{np.mean([r['gini'] for r in g]):.2f}", *three(g)]
                         for k, g in sorted(groups(rows, *keys).items(), key=lambda kg: order(kg[0]))])

    if rows := load("reconstruction"):
        med = lambda g, m: f"{np.median([r[f'{m}_ms'] for r in g]):,.1f}"
        md += [f"## reconstruction ({len(rows)} inputs), median ms and speedup of shared neighbors", ""]
        md += table(["data", "queries", "sigma/r", "n", "OpenMP T=10", "1 thread/query", *NAME.values(), "over baseline", "over OpenMP"],
                    [[*k, len(g), *(med(g, m) for m in ("cpu", "thread", *NAME)), f"{speedup(g, 'cell'):.2f}", f"{speedup(g, 'cell', 'cpu'):.0f}"]
                     for k, g in groups(rows, data_name, "query", "sigma_ratio").items()])

    if rows := load("cpu_reference"):
        md += [f"## cpu_reference ({len(rows)} inputs), speedup of shared neighbors", ""]
        md += table(["cloud", "queries", "r", "OpenMP ms", "fastest CPU ms", "shared neighbors ms", "over OpenMP", "over fastest CPU"],
                    [[f"{r['model']} {r['cloud']}", r["query"], f"{r['radius']:g}", f"{r['cpu_ms']:.1f}", f"{r['cpu_opt_ms']:.1f}", f"{r['cell_ms']:.2f}",
                      f"{r['cpu_ms']/r['cell_ms']:.0f}", f"{r['cpu_opt_ms']/r['cell_ms']:.0f}"] for r in rows])
    return md


# ---------------------------------------------------------------- figures

def style(ax, ticks=(0.5, 1, 2, 5, 10, 20)):
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.axhline(1, color="#9E9E9E", lw=.8)
    ax.grid(axis="y", color="#E3E3E3", lw=.6)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(OUT/name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT/name)


def imbalance_figure():
    """speedup against the Gini index of c(x), one point per input"""
    rows = {r["id"]: r for e in ("benchmark", "reconstruction", "density") for r in load(e)}.values()
    if not rows:
        return
    sets = [("PCPNet", "pcpnet"), ("Synthetic", "synthetic"), ("Stanford", "stanford")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 5.4), sharex=True, sharey=True)
    for j, (title, dataset) in enumerate(sets):
        for i, near in enumerate((True, False)):
            ax, t = axs[i, j], [r for r in rows if r["dataset"] == dataset and (r["query"] == "near") == near]
            for m in ("multi", "cell"):
                x, y = np.array([r["gini"] for r in t]), np.array([r["thread_ms"]/r[f"{m}_ms"] for r in t])
                ax.scatter(x, y, s=20, marker=MARKER[m], color=COLOR[m], alpha=.35, linewidths=0)
                bins = [b for b in ((x >= lo) & (x < lo + .2) for lo in np.arange(0, 1, .2)) if b.sum() >= 3] if len(t) else []
                ax.plot([np.median(x[b]) for b in bins], [np.median(y[b]) for b in bins], color=COLOR[m], marker=MARKER[m], lw=2.4,
                        markeredgecolor="white", label=f"{NAME[m]} (line: median per Gini bin)")
            style(ax)
            ax.set_xlim(0, 1)
            ax.set_title(f"{title}, {'near-surface' if near else 'grid'} queries ({len(t)})", loc="left", fontsize=10)
        axs[1, j].set_xlabel("imbalance: Gini of c(x)")
    for ax in axs[:, 0]:
        ax.set_ylabel("speedup over 1 thread/query")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.05))
    save(fig, "fig_imbalance.png")


def lines(ax, rows, x, ls, label=True):
    for m in NAME:
        pts = sorted((k[0], speedup(g, m)) for k, g in groups(rows, x).items())
        ax.plot(*zip(*pts), ls=ls, marker=MARKER[m], ms=4, color=COLOR[m], label=NAME[m] if label else None)


def hotspot_figure():
    rows = load("hotspot")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, query, title in zip(axs, ("near", "grid64"), ("near-surface queries", "64³ grid queries")):
        for shape, ls in (("sphere", "-"), ("torus", "--")):
            if t := [r for r in rows if r["query"] == query and r["model"] == shape]:
                lines(ax, t, lambda r: float(r["cloud"][5:]), ls, ls == "-")
        style(ax)
        ax.set_title(f"{title} (solid: sphere, dashed: torus)", fontsize=10)
        ax.set_xlabel("share α of the points in the hot spot")
    axs[0].set_ylabel("speedup over 1 thread/query")
    axs[0].legend(frameon=False)
    save(fig, "fig_hotspot.png")


def sweep_figure():
    grid, points, radius, queries = (load(f"sweep_{k}") for k in ("grid", "points", "radius", "queries"))
    stanford = lambda rows, **eq: [r for r in rows if r["dataset"] == "stanford" and all(r[k] == v for k, v in eq.items())]
    pcpnet = lambda rows: [r for r in rows if r["dataset"] == "pcpnet"]
    panels = [("grid resolution G", "Stanford 2M", stanford(grid, cloud="n2m"), "PCPNet 100k", pcpnet(grid), lambda r: float(r["query"][4:])),
              ("points N (r ∝ 1/√N)", "Stanford 256³", stanford(points, query="grid256"), "Stanford near", stanford(points, query="near"),
               lambda r: SIZE[r["cloud"]]),
              ("radius r", "Stanford 100k 128³", stanford(radius, query="grid128"), "near", stanford(radius, query="near"), lambda r: r["radius"]),
              ("near-surface queries M", "Stanford 2M", stanford(queries), "PCPNet 100k", pcpnet(queries), lambda r: r["n_queries"])]
    if not any((grid, points, radius, queries)):
        return
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (xlabel, a, solid, b, dashed, x) in zip(axs, panels):
        for t, ls in ((solid, "-"), (dashed, "--")):
            if t:
                lines(ax, t, x, ls, ls == "-")
        style(ax, (0.5, 1, 2, 4, 8, 16))
        ax.set_xscale("log")
        ticks = sorted({x(r) for r in solid + dashed})
        if xlabel.endswith("M"):
            ax.set_xticks(ticks, [f"$2^{{{np.log2(t):.0f}}}$" for t in ticks])
        else:
            ax.set_xticks(ticks, [f"{t/1e6:g}M" if t >= 1e6 else f"{t/1e3:g}k" if t >= 1e3 else f"{t:g}" for t in ticks], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_title(f"solid: {a}, dashed: {b}", fontsize=9)
    axs[0].set_ylabel("speedup over 1 thread/query")
    axs[-1].legend(frameon=False, fontsize=8)
    save(fig, "fig_sweeps.png")


if __name__ == "__main__":
    text = tables()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"SUMMARY.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    imbalance_figure()
    hotspot_figure()
    sweep_figure()
