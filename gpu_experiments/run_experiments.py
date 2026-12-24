#!/usr/bin/env python3
"""Run the GPU experiments of experiments.json on one RTX 2080 Ti.

  python gpu_experiments/run_experiments.py --list               # experiments and number of inputs
  python gpu_experiments/run_experiments.py benchmark hotspot    # run some experiments ("all" = every one)
  python gpu_experiments/run_experiments.py hotspot --limit 2    # only the first two inputs

For every input the methods run back to back on the same GPU. Each GPU run starts when no other process uses the GPU,
follows 600 ms of warm-up load, and is discarded if another process appears. Every field is compared with the field of
the first method: the valid masks must be equal and |df| <= atol + rtol |f|.

Output in results/gpu/<experiment>/: cases/<id>.json (one per input) and per_case.csv. Finished inputs are kept, so the
same command resumes an interrupted run.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH, WARM = ROOT/"build/gpu/imls_bench", ROOT/"build/gpu/gpu_warm"
OUT = ROOT/"results/gpu"
CONFIG = json.loads((ROOT/"gpu_experiments/experiments.json").read_text())
METHODS, EXPERIMENTS = CONFIG["methods"], CONFIG["experiments"]


class BusyGPU(RuntimeError):
    pass


def log(message):
    print(time.strftime("[%F %T] ") + message, flush=True)


# ---------------------------------------------------------------- inputs

def as_list(x):
    return x if isinstance(x, list) else [x]


def plan(name):
    """Expand the input blocks of an experiment into one dict per input."""
    inputs = EXPERIMENTS[name]["inputs"]
    if isinstance(inputs, str):             # same inputs as another experiment
        return plan(inputs)
    cases = []
    for block in inputs:
        dataset = block["data"].removesuffix("_8")
        models = block.get("models", CONFIG["models"][block["data"]])
        for query, radius, ratio, cloud, model in itertools.product(
                block["queries"], as_list(block["radius"]), as_list(block.get("sigma_ratio", 0.5)), block["clouds"], models):
            folder = f"data/{dataset}/{model}"
            cases.append(dict(id=f"{dataset}_{model}_{cloud}_{query}_r{radius:g}_s{ratio:g}", dataset=dataset, model=model,
                              cloud=cloud, query=query, radius=radius, sigma_ratio=ratio, points=f"{folder}/{cloud}.bin",
                              queries=f"{folder}/queries_{query}.bin", repeat=block["repeat"], warmup=block["warmup"]))
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError(f"{name}: duplicate inputs")
    return cases


# ---------------------------------------------------------------- shared GPU server

def smi(query, fields):
    text = subprocess.run(["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=15, check=True).stdout
    return [[v.strip() for v in line.split(",")] for line in text.splitlines() if line.strip()]


def gpu_users(uuid):
    return {int(pid) for u, pid in smi("compute-apps", "gpu_uuid,pid") if u == uuid}


def idle_gpus():
    busy = {u for u, _ in smi("compute-apps", "gpu_uuid,pid")}
    return [dict(index=i, uuid=u, bus=bus, name=name) for i, u, bus, name, util, mem in
            smi("gpu", "index,uuid,pci.bus_id,name,utilization.gpu,memory.used") if u not in busy and util == "0" and int(mem) <= 64]


def wait_for_gpu(wanted):
    """First idle GPU, or the wanted one (index or UUID) as soon as it is idle."""
    waiting = False
    while True:
        for gpu in idle_gpus():
            if wanted in (None, gpu["index"], gpu["uuid"]):
                return gpu
        if not waiting:
            log(f"waiting for {'an idle GPU' if wanted is None else f'GPU {wanted}'}")
            waiting = True
        time.sleep(30)


def cpu_binding(gpu):
    """Run on the NUMA node of the GPU."""
    bus = gpu["bus"].lower()
    node = Path("/sys/bus/pci/devices")/(bus[4:] if len(bus) > 12 else bus)/"numa_node"
    if shutil.which("numactl") and node.is_file() and node.read_text().strip().isdecimal():
        n = node.read_text().strip()
        return ["numactl", f"--cpunodebind={n}", f"--preferred={n}"]
    return []


def execute(cmd, env, gpu=None):
    """Run a command; with a GPU, stop it and raise BusyGPU when another process uses that GPU."""
    if gpu and gpu_users(gpu["uuid"]):
        raise BusyGPU
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        while True:
            try:
                p.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                if gpu and gpu_users(gpu["uuid"]) - {p.pid}:
                    raise BusyGPU
        if gpu and gpu_users(gpu["uuid"]) - {p.pid}:
            raise BusyGPU
        if p.returncode:
            raise RuntimeError(f"{' '.join(map(str, cmd))}\n{p.stderr.read()}")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


# ---------------------------------------------------------------- one input

def workload(cost):
    """Imbalance of c(x): Gini index over the queries that have candidates, share of empty queries, total candidates."""
    c = np.sort(cost[cost > 0]).astype(np.float64)
    n = len(c)
    gini = 2*np.dot(np.arange(1, n + 1), c)/(n*c.sum()) - (n + 1)/n if n else 0.0
    return dict(gini=float(gini), empty=1 - n/len(cost), candidates=int(c.sum()))


def compare(reference, prefix):
    (f0, v0), f, v = reference, np.fromfile(f"{prefix}_field.bin", "<f4"), np.fromfile(f"{prefix}_valid.bin", "u1")
    both = (v0 == 1) & (v == 1)
    diff = np.abs(f[both] - f0[both])
    limit = CONFIG["tolerance"]["atol"] + CONFIG["tolerance"]["rtol"]*np.abs(f0[both])
    return dict(mask_mismatch=int((v != v0).sum()), field_fail=int((~(diff <= limit)).sum()),
                max_abs=float(diff.max()) if diff.size else 0.0)


def measure(case, methods, gpu, tmp_root):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu["uuid"],
           "WARM_MS": str(CONFIG["warm_ms"]), "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"}
    bind = cpu_binding(gpu)
    runs, reference, load = {}, None, {}
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=".run-") as tmp:
        for name in methods:
            method, prefix = METHODS[name], Path(tmp)/name
            on_gpu = method["mode"].startswith("cuda")
            cmd = [*bind, BENCH, "--points", case["points"], "--queries", case["queries"], "--radius", str(case["radius"]),
                   "--sigma", str(round(case["radius"]*case["sigma_ratio"], 6)), "--mode", method["mode"],
                   *(CONFIG["common_flags"] if on_gpu else []), *method["flags"], "--out", prefix,
                   "--repeat", str(method.get("repeat", case["repeat"])), "--warmup", str(method.get("warmup", case["warmup"]))]
            if on_gpu:
                execute([*bind, WARM], env, gpu)
            execute(cmd, env, gpu if on_gpu else None)
            m = json.loads(Path(f"{prefix}_metrics.json").read_text())
            if reference is None:
                reference = np.fromfile(f"{prefix}_field.bin", "<f4"), np.fromfile(f"{prefix}_valid.bin", "u1")
            if name == "thread":
                load = dict(n_points=m["n_points"], n_queries=m["n_queries"], valid_ratio=m["valid_ratio"],
                            **workload(np.fromfile(f"{prefix}_cost.bin", "<i4")))
            t = m["timing_ms"]
            runs[name] = dict(core_ms=t["core"]["median"], p95_ms=t["core"]["p95"], evaluate_ms=t["evaluate"]["median"],
                              schedule_ms=t["estimate"]["median"] + t["group"]["median"], **compare(reference, prefix))
            for f in Path(tmp).glob(f"{name}_*.bin"):
                f.unlink()
    failed = [k for k, r in runs.items() if r["mask_mismatch"] or r["field_fail"]]
    if failed:
        raise RuntimeError(f"{case['id']}: {failed} differ from {methods[0]}: {runs}")
    return dict(case={**case, **load}, runs=runs)


# ---------------------------------------------------------------- experiments

def write_csv(out):
    records = [json.loads(f.read_text()) for f in sorted((out/"cases").glob("*.json"))]
    rows = [{**r["case"], **{f"{m}_ms": run["core_ms"] for m, run in r["runs"].items()},
             "max_abs": max(run["max_abs"] for run in r["runs"].values())} for r in records]
    if rows:
        with open(out/"per_case.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def run(name, wanted, limit):
    methods, cases, out = EXPERIMENTS[name]["methods"], plan(name), OUT/name
    missing = sorted({c[k] for c in cases for k in ("points", "queries") if not (ROOT/c[k]).is_file()})
    if missing:
        raise SystemExit(f"{len(missing)} input files are missing, e.g. {missing[0]}: run data_prep/prepare_data.sh")
    (out/"cases").mkdir(parents=True, exist_ok=True)

    # One output folder holds the results of one binary, one configuration and one GPU.
    identity = dict(binary=hashlib.sha256(BENCH.read_bytes()).hexdigest(), common_flags=CONFIG["common_flags"],
                    methods={m: METHODS[m] for m in methods}, cases=cases)
    manifest = out/"manifest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    if saved and {k: saved[k] for k in identity} != identity:
        raise SystemExit(f"{out} was measured with another binary or configuration: move it away first")
    if saved and wanted not in (None, saved["gpu"]["index"], saved["gpu"]["uuid"]):
        raise SystemExit(f"{out} was measured on GPU {saved['gpu']['index']}: use that GPU or move the folder away")
    gpu = wait_for_gpu(saved["gpu"]["uuid"] if saved else wanted)
    if not saved:
        manifest.write_text(json.dumps({**identity, "gpu": gpu}, indent=1))

    todo = [c for c in cases if not (out/"cases"/f"{c['id']}.json").exists()]
    log(f"{name}: {len(cases) - len(todo)} of {len(cases)} inputs done, GPU {gpu['index']} ({gpu['name']})")
    for i, case in enumerate(todo[:limit], len(cases) - len(todo) + 1):
        while True:
            try:
                record = measure(case, methods, gpu, out)
                break
            except BusyGPU:
                log(f"another process uses GPU {gpu['index']}: input discarded, waiting")
                wait_for_gpu(gpu["uuid"])
        tmp = out/"cases"/".tmp"
        tmp.write_text(json.dumps(record, indent=1))
        tmp.replace(out/"cases"/f"{case['id']}.json")
        log(f"[{i}/{len(cases)}] {case['id']}  " + "  ".join(f"{m} {r['core_ms']:.2f}" for m, r in record["runs"].items()))
        write_csv(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="*", metavar="experiment", help="names from --list, or all")
    p.add_argument("--list", action="store_true")
    p.add_argument("--gpu", help="nvidia-smi index or UUID (default: the first idle GPU)")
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
    if not BENCH.is_file() or not WARM.is_file():
        raise SystemExit("build/gpu is missing: run gpu_experiments/setup.sh")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
    for name in names:
        run(name, a.gpu, a.limit)


if __name__ == "__main__":
    main()
