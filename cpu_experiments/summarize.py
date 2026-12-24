#!/usr/bin/env python3
"""Tables and figures from results/cpu/*/per_case.csv  ->  results/cpu/SUMMARY.md and results/cpu/fig_cpu.png

Speedup = time of the serial base version divided by the time of the method on the same input; groups show the
geometric mean. Efficiency = speedup / 6. Experiments that have not been run are skipped; unfinished ones are summarized
over the finished inputs.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results/cpu"
T = len(json.loads((Path(__file__).parent/"experiments.json").read_text())["cores"])
SCHEDULES = ["static", "dynamic", "guided", "cost"]
COLOR = {"static": "#A9BECB", "dynamic": "#0F4662", "guided": "#D08C3A", "cost": "#6A9F72"}
SIZE = {"n100k": "100k", "n500k": "500k", "n2m": "2M"}


def load(experiment):
    path = OUT/experiment/"per_case.csv"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(row)
    return rows


def gmean(x):
    return float(np.exp(np.mean(np.log(x))))


def speedup(rows, method, base="serial"):
    return gmean([r[f"{base}_core_ms"]/r[f"{method}_core_ms"] for r in rows])


def kind(r):
    return "near" if r["query"].startswith("near") else "grid"


def label(r):
    data = {"synthetic": "Synthetic", "pcpnet": "PCPNet", "stanford": "Stanford", "hotspot": "Hot spot"}[r["dataset"]]
    return data + (" " + SIZE.get(r["cloud"].split("_")[0], "") if r["dataset"] == "stanford" else "")


def table(header, lines):
    return ["| " + " | ".join(header) + " |", "|" + "---|"*len(header)] + ["| " + " | ".join(map(str, l)) + " |" for l in lines]


def schedule_table(rows, methods):
    groups = {}
    for r in rows:
        groups.setdefault((label(r), r["query"]), []).append(r)
    lines = [[d, q, len(g), *[f"{speedup(g, m):.2f}×" for m in methods]] for (d, q), g in groups.items()]
    for name, sel in (("near", lambda r: kind(r) == "near"), ("grid", lambda r: kind(r) == "grid"), ("**all**", lambda r: True)):
        g = [r for r in rows if sel(r)]
        if g:
            lines.append([name, "", len(g), *[f"{speedup(g, m):.2f}×" for m in methods]])
    return table(["Data", "Queries", "Inputs", *methods], lines)


def efficiency_table(rows):
    lines = []
    for name, sel in (("near", lambda r: kind(r) == "near"), ("grid", lambda r: kind(r) == "grid")):
        g = [r for r in rows if sel(r)]
        if not g:
            continue
        for m in SCHEDULES:
            eff = [r["serial_core_ms"]/r[f"{m}_core_ms"]/T for r in g]
            clock = [e*r["serial_mhz"]/r[f"{m}_mhz"] for e, r in zip(eff, g) if r[f"{m}_mhz"] and r["serial_mhz"]]
            tp = [r[f"{m}_thread_max_over_mean"] for r in g if isinstance(r.get(f"{m}_thread_max_over_mean"), float)]
            lines.append([name, m, f"{np.median(eff):.3f}", f"{np.median(clock):.3f}" if clock else "",
                          f"{np.median(tp):.3f}" if tp else "", f"{np.median([r[f'{m}_mhz'] for r in g if r[f'{m}_mhz']]):.0f}"])
    return table(["Queries", "Schedule", "efficiency", "clock-adjusted", "slowest/mean thread", "MHz"], lines)


def version(schedule, opts):
    """method name of a schedule with a set of optimizations, in the order of experiments.json (G, S, O, K)"""
    opts = "".join(x for x in "GSOK" if x in opts)
    return schedule + ("+" + opts if opts else "")


def factorial_table(rows):
    """Main effect of one optimization: its serial speedup, geometric mean over the 8 settings of the other three."""
    lines = []
    for q in ("near", "grid"):
        g = [r for r in rows if kind(r) == q]
        for o in "KSGO" if g else "":
            others = [x for x in "KSGO" if x != o]
            subsets = ["".join(x for x, bit in zip(others, (k >> 2 & 1, k >> 1 & 1, k & 1)) if bit) for k in range(8)]
            lines.append([q, o, f"{gmean([speedup(g, version('serial', s + o), version('serial', s)) for s in subsets]):.2f}×"])
    return table(["Queries", "Optimization", "serial speedup"], lines)


def figure(bench, hot, path):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for k, ls in (("near", "--"), ("grid", "-")):
        g = sorted((r for r in bench if kind(r) == k), key=lambda r: r["gini"])
        for m in ("static", "dynamic"):
            x = np.array([r["gini"] for r in g])
            y = np.array([r["serial_core_ms"]/r[f"{m}_core_ms"]/T for r in g])
            axs[0].scatter(x, y, s=3, color=COLOR[m], alpha=.4, lw=0)
            bins = np.linspace(0, 1, 11)
            mid = [(lo + hi)/2 for lo, hi in zip(bins, bins[1:]) if ((x >= lo) & (x < hi)).sum() >= 3]
            med = [np.median(y[(x >= lo) & (x < hi)]) for lo, hi in zip(bins, bins[1:]) if ((x >= lo) & (x < hi)).sum() >= 3]
            axs[0].plot(mid, med, ls=ls, color=COLOR[m], label=f"{m}, {k}")
    axs[0].set(xlabel="Gini index of c(x)", ylabel=f"efficiency (T = {T})", title="benchmark", ylim=(0, 1.05))
    axs[0].legend(fontsize=7, frameon=False)
    for k, ls in (("near", "--"), ("grid", "-")):
        for m in SCHEDULES if k == "grid" else ("static", "dynamic"):
            alpha = sorted({float(r["cloud"][5:]) for r in hot if kind(r) == k})
            y = [np.mean([r["serial_core_ms"]/r[f"{m}_core_ms"]/T for r in hot if kind(r) == k and float(r["cloud"][5:]) == a]) for a in alpha]
            axs[1].plot(alpha, y, ls=ls, marker="o", ms=3, color=COLOR[m], label=m if k == "grid" else None)
    axs[1].set(xlabel="share α of the points in the hot spot", title="hot spot (solid: grid, dashed: near)", ylim=(0, 1.05))
    axs[1].legend(fontsize=7, frameon=False)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    md = ["# CPU results", "", f"Speedup over the serial base version (geometric mean), T = {T}.", ""]
    for name, methods in (("benchmark", SCHEDULES + ["serial+S", "dynamic+S"]), ("order", SCHEDULES),
                          ("hotspot", SCHEDULES + ["dynamic+S"]), ("density", SCHEDULES + ["dynamic+S"])):
        rows = load(name)
        if rows:
            md += [f"## {name} ({len(rows)} inputs)", "", *schedule_table(rows, methods), "", *efficiency_table(rows), ""]
    rows = load("chunk")
    if rows:
        lines = [[v, q, m, *[f"{speedup([r for r in rows if kind(r) == q], f'{m}@{c}{v}', 'serial'):.2f}×" for c in (1, 16, 256)]]
                 for v in ("", "+S") for q in ("near", "grid") for m in ("dynamic", "guided")]
        md += [f"## chunk ({len(rows)} inputs)", "", *table(["SIMD", "Queries", "Schedule", "chunk 1", "chunk 16", "chunk 256"], lines), ""]
    rows = load("factorial")
    if rows:
        combos = [k[:-len("_core_ms")] for k in rows[0] if k.endswith("_core_ms") and k.startswith("dynamic")]
        lines = [[q, *max((speedup([r for r in rows if kind(r) == q], m), m) for m in combos)[::-1]]
                 for q in ("near", "grid") if any(kind(r) == q for r in rows)]
        md += [f"## factorial ({len(rows)} inputs)", "", *factorial_table(rows), "",
               *table(["Queries", "best version", "speedup over serial"], [[q, m, f"{s:.1f}×"] for q, m, s in lines]), ""]
    rows = load("reconstruction")
    if rows:
        groups = {}
        for r in rows:
            groups.setdefault((label(r), r["query"], r["sigma_ratio"]), []).append(r)
        lines = [[d, q, f"r·{s:g}", len(g), *[f"{np.median([r[f'{m}_core_ms'] for r in g]):,.0f}" for m in ("serial", "dynamic", "dynamic+S")]]
                 for (d, q, s), g in groups.items()]
        md += ["## reconstruction (median ms)", "", *table(["Data", "Queries", "σ", "Inputs", "serial", "dynamic", "dynamic+S"], lines), ""]
    records = [json.loads(f.read_text()) for f in sorted((OUT/"scaling"/"cases").glob("*.json"))]
    if records:
        lines = []
        for method in ("dynamic", "dynamic+S"):
            for cond in ("turbo", "iso"):
                sp = [gmean([r["runs"][f"{method}/{cond}/T1"]["core_ms"]/r["runs"][f"{method}/{cond}/T{t}"]["core_ms"] for r in records]) for t in range(1, T + 1)]
                mhz = [np.median([r["runs"][f"{method}/{cond}/T{t}"]["mhz"] for r in records]) for t in (1, T)]
                lines.append([method, cond, *[f"{s:.2f}" for s in sp], f"{mhz[0]:.0f} → {mhz[1]:.0f}"])
        md += [f"## scaling ({len(records)} inputs)", "", "iso: all cores loaded before each run, so the clock does not depend on T.", "",
               *table(["Method", "Clock", *[f"T={t}" for t in range(1, T + 1)], f"MHz T=1 → T={T}"], lines), ""]
    bench, hot = load("benchmark"), load("hotspot")
    if bench and hot:
        figure(bench, hot, OUT/"fig_cpu.png")
        md += ["![efficiency against imbalance](fig_cpu.png)", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"SUMMARY.md").write_text("\n".join(md))
    print(f"wrote {OUT/'SUMMARY.md'}")


if __name__ == "__main__":
    main()
