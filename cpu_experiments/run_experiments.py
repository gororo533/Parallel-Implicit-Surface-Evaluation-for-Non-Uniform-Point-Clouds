#!/usr/bin/env python3
"""Run the CPU experiments of experiments.json on the six performance cores of one machine.

  python cpu_experiments/run_experiments.py --list               # experiments and number of inputs
  python cpu_experiments/run_experiments.py benchmark hotspot    # run some experiments ("all" = every one)
  python cpu_experiments/run_experiments.py hotspot --limit 2    # only the first two inputs

A method is "<schedule>[@chunk][+optimizations]", for example "dynamic+S" or "serial+GSOK". The schedules are serial,
static, dynamic, guided and cost (omp-cost); the optimizations are K (skip empty queries), S (SoA + AVX2), G (adaptive
grid) and O (Morton order). Without @chunk, dynamic and guided use the chunk of experiments.json for the query type.

For every input the methods run back to back. The base serial run comes first, and the order of the other methods is
rotated from input to input, so no method always runs in the same power state. Every method first runs once to estimate
its time, then repeats as often as fits in about 0.5 s (3 to 15 times) after one warm-up; we keep the median core time.
Each run uses the first T cores with OMP_PROC_BIND=close, and the clock of these cores is sampled every 0.1 s. Every
field is compared with the serial field: the valid masks must be equal and |df| <= atol + rtol |f|.

Output in results/cpu/<experiment>/: cases/<id>.json (one per input) and per_case.csv. Finished inputs are kept, so the
same command resumes an interrupted run.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT/"build/cpu/imls_bench"
OUT = ROOT/"results/cpu"
CONFIG = json.loads((ROOT/"cpu_experiments/experiments.json").read_text())
EXPERIMENTS, CORES = CONFIG["experiments"], CONFIG["cores"]


def log(message):
    print(time.strftime("[%F %T] ") + message, flush=True)


# ---------------------------------------------------------------- inputs and methods

def as_list(x):
    return x if isinstance(x, list) else [x]


def morton_sorted(path):
    """Copy of a query file sorted along a Morton curve (21 bits per axis over the bounding box)."""
    out = path.with_name(path.stem + "_morton.bin")
    if not out.exists():
        q = np.fromfile(path, "<f4").reshape(-1, 3)
        a = ((q - q.min(0))/max(float(np.ptp(q, axis=0).max()), 1e-30)*((1 << 21) - 1)).astype(np.uint64)
        code = np.zeros(len(q), np.uint64)
        for b, axis in itertools.product(range(21), range(3)):
            code |= ((a[:, axis] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3*b + axis)
        q[np.argsort(code, kind="stable")].astype("<f4").tofile(out)
    return out


def plan(name):
    """Expand the input blocks of an experiment into one dict per input."""
    cases = []
    for block in EXPERIMENTS[name]["inputs"]:
        dataset = block["data"].split("_")[0]
        models = block.get("models", CONFIG["models"][block["data"]])
        for query, radius, ratio, cloud, model in itertools.product(
                block["queries"], as_list(block["radius"]), as_list(block.get("sigma_ratio", 0.5)), block["clouds"], models):
            folder = f"data/{dataset}/{model}"
            suffix = "_morton" if block.get("sort") else ""
            cases.append(dict(id=f"{dataset}_{model}_{cloud}_{query}{suffix}_r{radius:g}_s{ratio:g}", dataset=dataset, model=model,
                              cloud=cloud, query=query + suffix, radius=radius, sigma_ratio=ratio, points=f"{folder}/{cloud}.bin",
                              queries=f"{folder}/queries_{query}.bin", sort=bool(block.get("sort"))))
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError(f"{name}: duplicate inputs")
    return cases


def method_flags(method, query):
    """'dynamic@16+GS' -> (schedule, chunk, optimizations, flags)."""
    head, _, opts = method.partition("+")
    schedule, _, chunk = head.partition("@")
    flags = ["--mode", CONFIG["schedules"][schedule]]
    for o in opts:
        flags += CONFIG["optimizations"][o]
    if "G" in opts and "S" in opts:            # SIMD prefers larger sub-cells
        flags[flags.index("--subdiv-target") + 1] = str(CONFIG["simd_subdiv_target"])
    if schedule in ("dynamic", "guided"):
        kind = "near" if query.startswith("near") else "grid"
        flags += ["--chunk", chunk or str(CONFIG["chunk"]["simd" if "S" in opts else "scalar"][kind])]
    if schedule == "cost":
        flags += ["--cost-overhead", str(CONFIG["cost_overhead"])]
    return schedule, flags


# ---------------------------------------------------------------- one run

class Clock:
    """Samples the clock of some cores every 0.1 s; median of the busy samples (> 1.5 GHz) in MHz."""

    def __init__(self, cores):
        self.files = [Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq") for c in cores]
        self.samples, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.wait(0.1):
            for f in self.files:
                try:
                    self.samples.append(int(f.read_text())/1000)
                except OSError:
                    pass

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def mhz(self):
        busy = [s for s in self.samples if s > 1500]
        return statistics.median(busy) if busy else None


def execute(case, flags, threads, prefix, repeat, warmup, more=()):
    cores = CORES[:threads]
    cmd = ["taskset", "-c", ",".join(map(str, cores)), BENCH, "--points", case["points"], "--queries", case["run_queries"],
           "--radius", str(case["radius"]), "--sigma", str(round(case["radius"]*case["sigma_ratio"], 6)), "--threads", str(threads),
           *flags, *more, "--repeat", str(repeat), "--warmup", str(warmup), "--out", prefix]
    env = {**os.environ, "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"}
    with Clock(cores) as clock:
        p = subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{p.stderr}")
    return json.loads(Path(f"{prefix}_metrics.json").read_text()), clock.mhz()


def timed(case, method, threads, prefix, profile=False, repeat=None):
    """Pilot run, then the timed run with as many repeats as fit in the time budget."""
    schedule, flags = method_flags(method, case["query"])
    threads = 1 if schedule == "serial" else threads
    if repeat is None:
        pilot, _ = execute(case, flags, threads, prefix, 1, 0)
        lo, hi = CONFIG["repeat"]
        repeat = min(hi, max(lo, round(CONFIG["time_budget_ms"]/max(pilot["timing_ms"]["core"]["median"], 1e-3))))
    m, mhz = execute(case, flags, threads, prefix, repeat, CONFIG["warmup"],
                     ["--profile-threads"] if profile and schedule != "serial" else [])
    return m, dict(core_ms=m["timing_ms"]["core"]["median"], mhz=mhz, repeat=repeat,
                   thread_max_over_mean=(m.get("thread_profile") or {}).get("time_max_over_mean"))


def workload(cost):
    """Imbalance of c(x) over all queries (Gini index, 0 = equal work), share of empty queries, total candidates."""
    c = np.sort(cost).astype(np.float64)
    n = len(c)
    gini = 2*np.dot(np.arange(1, n + 1), c)/(n*c.sum()) - (n + 1)/n if c.sum() else 0.0
    return dict(gini=float(gini), empty=float((c == 0).mean()), candidates=int(c.sum()))


def compare(reference, prefix):
    (f0, v0), f, v = reference, np.fromfile(f"{prefix}_field.bin", "<f4"), np.fromfile(f"{prefix}_valid.bin", "u1")
    both = (v0 == 1) & (v == 1)
    diff = np.abs(f[both] - f0[both])
    limit = CONFIG["tolerance"]["atol"] + CONFIG["tolerance"]["rtol"]*np.abs(f0[both])
    return dict(mask_mismatch=int((v != v0).sum()), field_fail=int((~(diff <= limit)).sum()),
                max_abs=float(diff.max()) if diff.size else 0.0)


# ---------------------------------------------------------------- one input

def measure(case, experiment, index, tmp_root):
    methods = EXPERIMENTS[experiment]["methods"]
    order = [methods[0]] + [methods[1:][(k + index) % (len(methods) - 1)] for k in range(len(methods) - 1)]
    runs, reference, load = {}, None, {}
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=".run-") as tmp:
        for name in order:
            prefix = Path(tmp)/"run"
            m, runs[name] = timed(case, name, len(CORES), prefix, EXPERIMENTS[experiment].get("profile_threads", False))
            if reference is None:
                reference = np.fromfile(f"{prefix}_field.bin", "<f4"), np.fromfile(f"{prefix}_valid.bin", "u1")
                load = dict(n_points=m["n_points"], n_queries=m["n_queries"], valid_ratio=m["valid_ratio"],
                            **workload(np.fromfile(f"{prefix}_cost.bin", "<i4")))
            runs[name].update(compare(reference, prefix))
    failed = [k for k, r in runs.items() if r["mask_mismatch"] or r["field_fail"]]
    if failed:
        raise RuntimeError(f"{case['id']}: {failed} differ from {methods[0]}: {runs}")
    return dict(case={**case, **load}, runs={k: runs[k] for k in methods}, order=order)


def measure_scaling(case, experiment, index, tmp_root):
    """Each method at T = 1..6, once after a cool-down (turbo) and once after loading all cores (iso)."""
    e = EXPERIMENTS[experiment]
    runs, reference = {}, None
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=".run-") as tmp:
        prefix = Path(tmp)/"run"
        for name, condition, threads in itertools.product(e["methods"], ("turbo", "iso"), e["threads"]):
            method = name if threads > 1 else "serial" + name[len(name.partition("+")[0]):]
            spinners = []
            if condition == "turbo":
                time.sleep(e["cooldown_s"])
            else:                              # the same serial work on every core, so all cores reach their loaded clock
                _, flags = method_flags("serial" + name[len(name.partition("+")[0]):], case["query"])
                for c in CORES:
                    spinners.append(subprocess.Popen(list(map(str, [
                        "taskset", "-c", c, BENCH, "--points", case["points"], "--queries", case["run_queries"],
                        "--radius", case["radius"], "--sigma", round(case["radius"]*case["sigma_ratio"], 6), *flags,
                        "--repeat", 100000, "--warmup", 0, "--out", Path(tmp)/f"spin{c}"])),
                        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
                time.sleep(e["preload_s"])
                for p in spinners[:threads]:
                    p.kill()
                    p.wait()
            try:
                _, run = timed(case, method, threads, prefix, repeat=e["repeat"][name])
            finally:
                for p in spinners:
                    p.kill()
                    p.wait()
            if reference is None:
                reference = np.fromfile(f"{prefix}_field.bin", "<f4"), np.fromfile(f"{prefix}_valid.bin", "u1")
            run.update(compare(reference, prefix))
            if run["mask_mismatch"] or run["field_fail"]:
                raise RuntimeError(f"{case['id']}: {name} {condition} T={threads} differs: {run}")
            runs[f"{name}/{condition}/T{threads}"] = run
            log(f"  {case['id']} {name} {condition} T={threads}: {run['core_ms']:.1f} ms, {run['mhz']} MHz")
    return dict(case=case, runs=runs)


# ---------------------------------------------------------------- experiments

def write_csv(out):
    records = [json.loads(f.read_text()) for f in sorted((out/"cases").glob("*.json"))]
    rows = [{**r["case"], **{f"{m}_{k}": run[k] for m, run in r["runs"].items() for k in ("core_ms", "mhz", "thread_max_over_mean")},
             "max_abs": max(run["max_abs"] for run in r["runs"].values())} for r in records]
    if rows:
        with open(out/"per_case.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def run(name, limit):
    cases, out = plan(name), OUT/name
    missing = sorted({c[k] for c in cases for k in ("points", "queries") if not (ROOT/c[k]).is_file()})
    if missing:
        raise SystemExit(f"{len(missing)} input files are missing, e.g. {missing[0]}: run data_prep/prepare_data.sh")
    for c in cases:
        c["run_queries"] = str(morton_sorted(ROOT/c["queries"]).relative_to(ROOT)) if c["sort"] else c["queries"]
    (out/"cases").mkdir(parents=True, exist_ok=True)

    # One output folder holds the results of one binary and one configuration.
    identity = dict(binary=hashlib.sha256(BENCH.read_bytes()).hexdigest(), experiment=EXPERIMENTS[name],
                    settings={k: v for k, v in CONFIG.items() if k not in ("experiments", "models")}, cases=cases)
    manifest = out/"manifest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    if saved and saved != identity:
        raise SystemExit(f"{out} was measured with another binary or configuration: move it away first")
    if not saved:
        manifest.write_text(json.dumps(identity, indent=1))

    todo = [(i, c) for i, c in enumerate(cases) if not (out/"cases"/f"{c['id']}.json").exists()]
    log(f"{name}: {len(cases) - len(todo)} of {len(cases)} inputs done")
    for i, case in todo[:limit]:
        record = (measure_scaling if name == "scaling" else measure)(case, name, i, out)
        tmp = out/"cases"/".tmp"
        tmp.write_text(json.dumps(record, indent=1))
        tmp.replace(out/"cases"/f"{case['id']}.json")
        if name != "scaling":
            log(f"[{i + 1}/{len(cases)}] {case['id']}  " + "  ".join(f"{m} {r['core_ms']:.2f}" for m, r in record["runs"].items()))
        write_csv(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="*", metavar="experiment", help="names from --list, or all")
    p.add_argument("--list", action="store_true")
    p.add_argument("--limit", type=int, help="stop after this many new inputs per experiment")
    a = p.parse_args()
    if a.list or not a.experiments:
        for name, e in EXPERIMENTS.items():
            print(f"{name:15s} {len(plan(name)):4d} inputs x {len(e['methods'])} methods   {e['about']}")
        return
    names = list(EXPERIMENTS) if a.experiments == ["all"] else a.experiments
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        p.error(f"unknown experiment: {', '.join(unknown)}")
    if not BENCH.is_file():
        raise SystemExit("build/cpu is missing: run cpu_experiments/setup.sh")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
    for name in names:
        run(name, a.limit)


if __name__ == "__main__":
    main()
