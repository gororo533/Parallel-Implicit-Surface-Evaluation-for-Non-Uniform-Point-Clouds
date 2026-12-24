"""Independent O(N*M) FP64 reference catches CSR search errors, not just backend parity."""
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest


def brute(points, queries, radius, sigma, min_neighbors=1, eps=1e-8):
    p, q = points.astype(float), queries.astype(float)
    result, valid = [], []
    for x in q:
        d = x-p[:, :3]
        d2 = (d*d).sum(1)
        take = d2 <= radius*radius
        w = np.exp(-d2[take]/(2*sigma*sigma))
        ok = int(take.sum() >= min_neighbors and w.sum() > eps)
        result.append(float((w*(p[take, 3:]*d[take]).sum(1)).sum()/w.sum()) if ok else 0.)
        valid.append(ok)
    return np.array(result), np.array(valid, dtype=np.uint8)


def invoke(exe, path, points, queries, mode="serial", more=(), check=True):
    path.mkdir(parents=True, exist_ok=True)
    p, q = path/"p.bin", path/"q.bin"
    points.astype("<f4").tofile(p); queries.astype("<f4").tofile(q)
    out = path/"run"
    cmd = [exe, "--points", str(p), "--queries", str(q), "--mode", mode, "--threads", "3", "--out", str(out),
           "--repeat", "2", "--warmup", "1"]+(["--check"] if check else [])+list(more)
    process = subprocess.run(cmd, capture_output=True, text=True)
    return process, out


def random_scene(n=187, m=97):
    rng = np.random.default_rng(4)
    xyz = rng.uniform(-.2, .2, (n, 3)).astype(np.float32)
    normal = rng.normal(size=(n, 3)); normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    pts = np.column_stack((xyz, normal)).astype(np.float32)
    qs = rng.uniform(-.26, .26, (m, 3)).astype(np.float32)
    return pts, qs


@pytest.mark.parametrize("mode", ["serial", "omp-static", "omp-dynamic", "omp-guided", "omp-cost"])
def test_independent_reference(exe, tmp_path, mode):
    pts, qs = random_scene()
    proc, out = invoke(exe, tmp_path, pts, qs, mode, ["--radius", ".13", "--sigma", ".065"])
    assert proc.returncode == 0, proc.stderr
    expected, valid = brute(pts, qs, .13, .065)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-7, rtol=2e-5)
    metrics = json.loads(Path(str(out)+"_metrics.json").read_text())
    assert metrics["correctness"]["passed"]
    assert len(metrics["timing_ms"]["core"]["samples"]) == 2


@pytest.mark.parametrize("mode", ["serial", "omp-dynamic", "omp-cost"])
@pytest.mark.parametrize("variant", range(16))
def test_cpu_optimizations(exe, tmp_path, mode, variant):
    """Every combination of the CPU optimizations K (skip empty queries), S (AVX2), G (adaptive grid), O (Morton order)."""
    flags = [["--skip-empty", "cell"], ["--kernel", "simd"], ["--grid", "adaptive", "--subdiv-target", "1"], ["--order", "morton"]]
    more = [f for bit, f in enumerate(flags) if variant >> bit & 1 for f in f] + ["--cost-overhead", "5", "--chunk", "4"]
    pts, qs = random_scene()
    qs[:10] += 5                                # far queries without candidates
    proc, out = invoke(exe, tmp_path, pts, qs, mode, ["--radius", ".13", "--sigma", ".065"] + more)
    assert proc.returncode == 0, proc.stderr
    expected, valid = brute(pts, qs, .13, .065)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-6, rtol=2e-4)
    metrics = json.loads(Path(str(out)+"_metrics.json").read_text())
    assert metrics["correctness"]["passed"]


@pytest.mark.parametrize("minimum", [1, 2, 4])
def test_radius_boundary_empty_and_far_queries(exe, tmp_path, minimum):
    pts = np.array([[0,0,0,0,0,1], [0,0,.5,0,0,1], [0,0,-.5,0,0,1]], dtype=np.float32)
    qs = np.array([[1,0,0], [1.001,0,0], [0,0,.25], [0,0,0], [1e30,0,0], [-1e30,0,0]], dtype=np.float32)
    proc, out = invoke(exe, tmp_path, pts, qs, more=["--radius", "1", "--sigma", ".5", "--min-neighbors", str(minimum)])
    assert proc.returncode == 0, proc.stderr
    expected, valid = brute(pts, qs, 1, .5, minimum)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=1e-7)


@pytest.mark.parametrize("bad", ["nan-query", "zero-normal", "truncated", "empty"])
def test_reject_bad_input(exe, tmp_path, bad):
    pts, qs = random_scene()
    if bad == "nan-query":
        qs[0, 0] = np.nan
    if bad == "zero-normal":
        pts[0, 3:] = 0
    if bad in ("truncated", "empty"):
        pts.astype("<f4").tofile(tmp_path/"p.bin")
        (tmp_path/"q.bin").write_bytes(b"abc" if bad == "truncated" else b"")
        proc = subprocess.run([exe, "--points", str(tmp_path/"p.bin"), "--queries", str(tmp_path/"q.bin")], capture_output=True)
    else:
        proc, _ = invoke(exe, tmp_path, pts, qs)
    assert proc.returncode != 0


@pytest.mark.parametrize("flags", [["--radius", "0"], ["--sigma", "nan"], ["--threads", "0"], ["--repeat", "0"], ["--block", "33"], ["--bin-high", "10"], ["--chunk", "-1"], ["--repeat", "3x"],
                                   ["--gpu-layout", "indexed"], ["--gpu-layout", "soa"]])
def test_reject_bad_flags(exe, tmp_path, flags):
    pts, qs = random_scene()
    proc, _ = invoke(exe, tmp_path, pts, qs, more=flags)
    assert proc.returncode != 0


def test_grid_matches_brute_for_varied_scales(exe, tmp_path):
    pts, qs = random_scene(100, 81)
    for scale in (.01, 1., 100.):
        p, q = pts.copy(), qs.copy(); p[:, :3] *= scale; q *= scale
        r, s = .13*scale, .065*scale
        proc, out = invoke(exe, tmp_path/str(scale), p, q, more=["--radius", str(r), "--sigma", str(s)])
        assert proc.returncode == 0, proc.stderr
        expected, valid = brute(p, q, r, s)
        np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
        np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-6*scale, rtol=2e-5)


@pytest.mark.parametrize("layout", ["sorted", "indexed"])
@pytest.mark.parametrize("mode", ["cuda", "cuda-warp", "cuda-binned", "cuda-adaptive", "cuda-multi", "cuda-cell"])
@pytest.mark.parametrize("count", [1, 31, 32, 33, 257])
def test_cuda_independent_reference_and_tail_warps(gpu, tmp_path, mode, count, layout):
    # --lane-work 6 --block-threshold 140 spreads random_scene over all six cuda-multi classes (checked with the L3 model)
    pts, qs = random_scene(m=count)
    proc, out = invoke(gpu, tmp_path, pts, qs, mode, ["--radius", ".13", "--sigma", ".065", "--block", "128", "--warp-threshold", "24", "--bin-low", "12", "--bin-high", "48",
                                                      "--lane-work", "6", "--block-threshold", "140", "--gpu-layout", layout])
    assert proc.returncode == 0, proc.stderr
    expected, valid = brute(pts, qs, .13, .065)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("threshold", [0, 1, 2147483647])
def test_cuda_empty_light_or_heavy_queues(gpu, tmp_path, threshold):
    pts, qs = random_scene()
    proc, _ = invoke(gpu, tmp_path, pts, qs, "cuda-adaptive", ["--warp-threshold", str(threshold)])
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("low,high", [(0, 1), (2147483646, 2147483647)])
def test_cuda_binned_empty_classes(gpu, tmp_path, low, high):
    pts, qs = random_scene()
    proc, out = invoke(gpu, tmp_path, pts, qs, "cuda-binned", ["--bin-low", str(low), "--bin-high", str(high), "--profile-stages"])
    assert proc.returncode == 0, proc.stderr
    m = json.loads(Path(str(out)+"_metrics.json").read_text())
    assert sum(m["bin_counts"]) == len(qs)
    assert len(m["component_profile"]["prefix_ms"]["samples"]) == 2
    assert len(m["timing_ms"]["core"]["samples"]) == 2


@pytest.mark.parametrize("block", [32, 1024])
@pytest.mark.parametrize("mode", ["cuda-binned", "cuda-adaptive"])
def test_cuda_queue_tiles_at_block_limits(gpu, tmp_path, mode, block):
    """Block-aggregated scatter: one-warp and 32-warp tiles, partial last tile (--check audits the queue).
    evaluate_group<32> (warp per query) may not fit 1024 threads per block (registers); then the run must stop with a clear message."""
    pts, qs = random_scene(m=1500)
    proc, out = invoke(gpu, tmp_path, pts, qs, mode, ["--radius", ".13", "--sigma", ".065", "--block", str(block), "--warp-threshold", "24", "--bin-low", "12", "--bin-high", "48"])
    if proc.returncode and mode == "cuda-adaptive" and block == 1024:
        assert "exceeds the limit of evaluate_" in proc.stderr, proc.stderr
        return
    assert proc.returncode == 0, proc.stderr
    m = json.loads(Path(str(out)+"_metrics.json").read_text())
    assert m["correctness"]["passed"] and sum(m["bin_counts"]) == len(qs)


@pytest.mark.parametrize("streams", ["single", "multi"])
@pytest.mark.parametrize("mode", ["cuda-binned", "cuda-adaptive", "cuda-multi"])
def test_cuda_class_streams_match_reference(gpu, tmp_path, mode, streams):
    """One stream per class (fork/join) and all classes on one stream give the reference field."""
    pts, qs = random_scene(m=900)
    proc, out = invoke(gpu, tmp_path, pts, qs, mode, ["--radius", ".13", "--sigma", ".065", "--warp-threshold", "24", "--bin-low", "12",
                                                      "--bin-high", "48", "--lane-work", "6", "--block-threshold", "140", "--gpu-streams", streams])
    assert proc.returncode == 0, proc.stderr
    expected, valid = brute(pts, qs, .13, .065)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-6, rtol=2e-4)
    m = json.loads(Path(str(out)+"_metrics.json").read_text())
    if mode == "cuda-multi":
        assert len(m["bin_counts"]) == 6 and all(c > 0 for c in m["bin_counts"])  # every granularity used


@pytest.mark.parametrize("lattice", [3, 9, 17])
def test_cuda_cell_many_queries_per_cell(gpu, tmp_path, lattice):
    """Dense lattices put 1..>32 queries in one cell (all group sizes, several passes); far queries stay invalid."""
    pts, _ = random_scene()
    axis = np.linspace(-.3, .3, lattice)
    qs = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    qs = np.concatenate((qs, [[1e30, 0, 0], [5, 5, 5]])).astype(np.float32)
    proc, out = invoke(gpu, tmp_path, pts, qs, "cuda-cell", ["--radius", ".13", "--sigma", ".065", "--profile-stages"])
    assert proc.returncode == 0, proc.stderr  # --check also audits the cell queue
    expected, valid = brute(pts, qs, .13, .065)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-6, rtol=2e-4)
    m = json.loads(Path(str(out)+"_metrics.json").read_text())
    assert m["cell_profile"]["active_cells"] > 0 and len(m["component_profile"]["prefix_ms"]["samples"]) == 2


@pytest.mark.parametrize("layout", ["sorted", "indexed", "soa", "soa4", "indexed-soa"])
@pytest.mark.parametrize("mode,extra", [("cuda", []), ("cuda-warp", []), ("cuda-multi", []), ("cuda-adaptive", []),
                                        ("cuda", ["--gpu-order", "cell"]), ("cuda-warp", ["--gpu-order", "cell"]),
                                        ("cuda-multi", ["--gpu-order", "cell"]), ("cuda-binned", ["--gpu-order", "cell"]),
                                        ("cuda-cell", []), ("cuda-cell", ["--cell-stage", "shared"]),
                                        ("cuda-cell", ["--cell-chunk", "3"]), ("cuda-cell", ["--cell-stage", "shared", "--cell-chunk", "4"])])
@pytest.mark.parametrize("count", [1, 33, 257])
def test_cuda_layouts_order_and_cell_stage(gpu, tmp_path, mode, extra, layout, count):
    # SoA layouts, query reordering by cell and the shared-memory cell kernel against the brute-force reference
    pts, qs = random_scene(m=count)
    qs[0] = (50., 50., 50.)          # a query outside the padded grid (the extra bucket of --gpu-order cell)
    proc, out = invoke(gpu, tmp_path, pts, qs, mode, ["--radius", ".13", "--sigma", ".065", "--block", "128", "--bin-low", "12", "--bin-high", "48",
                                                      "--lane-work", "6", "--block-threshold", "140", "--gpu-layout", layout, *extra])
    assert proc.returncode == 0, proc.stderr
    expected, valid = brute(pts, qs, .13, .065)
    np.testing.assert_array_equal(np.fromfile(str(out)+"_valid.bin", dtype="u1"), valid)
    np.testing.assert_allclose(np.fromfile(str(out)+"_field.bin", dtype="<f4"), expected, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("flags", [["--gpu-order", "cell"], ["--cell-stage", "shared"], ["--cell-chunk", "8"], ["--gpu-layout", "aos"]])
def test_reject_misplaced_gpu_switches(gpu, tmp_path, flags):
    pts, qs = random_scene()
    for mode in ("serial", "cuda-cell" if flags[0] == "--gpu-order" else "cuda"):
        proc, _ = invoke(gpu, tmp_path, pts, qs, mode, flags)
        assert proc.returncode != 0
