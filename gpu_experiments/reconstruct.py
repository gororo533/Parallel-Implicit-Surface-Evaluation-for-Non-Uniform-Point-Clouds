#!/usr/bin/env python3
"""Reconstruct one cloud: field on a grid -> marching cubes -> PLY mesh and a rendered PNG.

  python gpu_experiments/reconstruct.py data/stanford/dragon/n2m.bin --grid 256 --radius 0.0179 --method cell
  python gpu_experiments/reconstruct.py data/pcpnet/bunny100k/gradient.bin --method cpu     # OpenMP, for comparison

Methods are those of experiments.json (thread, warp, multi, cell, cpu, ...). GPU runs use the first visible GPU
(CUDA_VISIBLE_DEVICES). Output: results/meshes/<model>_<cloud>_<method>.{ply,png}
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData, PlyElement
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT/"gpu_experiments/experiments.json").read_text())


def evaluate(cloud, queries, a):
    method = CONFIG["methods"][a.method]
    flags = method["flags"] + (CONFIG["common_flags"] if method["mode"].startswith("cuda") else [])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"run"
        subprocess.run([ROOT/"build/gpu/imls_bench", "--points", cloud, "--queries", queries, "--radius", str(a.radius),
                        "--sigma", str(a.radius*a.sigma_ratio), "--mode", method["mode"], *flags, "--repeat", "3", "--warmup", "1",
                        "--out", out], check=True)
        ms = json.loads(Path(f"{out}_metrics.json").read_text())["timing_ms"]["core"]["median"]
        return np.fromfile(f"{out}_field.bin", "<f4"), np.fromfile(f"{out}_valid.bin", "u1") == 1, ms


def extract(field, valid, origin, spacing):
    """Zero level set, using only the cubes whose eight corners are valid."""
    cubes = np.ones(np.array(valid.shape) - 1, bool)
    for corner in np.ndindex(2, 2, 2):
        cubes &= valid[tuple(slice(c, n - 1 + c) for c, n in zip(corner, valid.shape))]
    vertices, faces, _, _ = marching_cubes(field, 0., allow_degenerate=False)
    # A triangle on the face between two cubes is kept only if both cubes are valid.
    center = vertices[faces].mean(axis=1)
    low, high = np.floor(center - 2e-5).astype(int), np.floor(center + 2e-5).astype(int)
    keep = np.ones(len(faces), bool)
    for corner in np.ndindex(2, 2, 2):
        cube = np.clip(np.where(corner, high, low), 0, np.array(cubes.shape) - 1)
        keep &= cubes[tuple(cube.T)]
    used, index = np.unique(faces[keep], return_inverse=True)
    return vertices[used]*spacing + origin, index.reshape(-1, 3)


def write_ply(path, vertices, faces):
    v = np.array(list(map(tuple, vertices)), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    f = np.empty(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    f["vertex_indices"] = faces
    PlyData([PlyElement.describe(v, "vertex"), PlyElement.describe(f, "face")]).write(path)


def render(path, vertices, faces, view, title, size=900):
    """Orthographic z-buffer picture of dense surface samples with two-sided Lambert shading."""
    axis = "xyz".index(view[-1])
    d = np.eye(3)[axis]*(-1 if view[0] == "-" else 1)
    up = np.eye(3)[1 if axis == 2 else 2]
    right = np.cross(up, d)
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    rng, n = np.random.default_rng(0), 24*size*size
    ids = np.minimum(np.searchsorted(np.cumsum(area)/area.sum(), rng.random(n)), len(area) - 1)
    s, t = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    p = (1 - s)*tri[ids, 0] + s*(1 - t)*tri[ids, 1] + s*t*tri[ids, 2]
    light = .4*right + .6*up + d
    shade = .18 + .82*np.abs(normal[ids]@light)/(area[ids]*np.linalg.norm(light))
    u, v = p@right, p@up
    span = 1.04*max(np.ptp(u), np.ptp(v))
    px = ((u - (u.max() + u.min())/2)/span*size + size/2).astype(int)
    py = (((v.max() + v.min())/2 - v)/span*size + size/2).astype(int)
    order = np.argsort(p@d)                     # far to near: the nearest sample of a pixel is written last
    image = np.ones((size, size))
    image[py[order], px[order]] = shade[order]
    plt.imsave(path, image, cmap="gray", vmin=0, vmax=1, metadata={"Title": title})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cloud", type=Path)
    p.add_argument("--grid", type=int, default=128, help="uses queries_grid<G>.bin next to the cloud")
    p.add_argument("--radius", type=float, default=.08)
    p.add_argument("--sigma-ratio", type=float, default=.25, help="sigma / r")
    p.add_argument("--method", default="cell", choices=CONFIG["methods"])
    p.add_argument("--view", default="z", help="axis the camera looks from: z, -z, y, ...")
    a = p.parse_args()
    queries = a.cloud.parent/f"queries_grid{a.grid}.bin"
    field, valid, ms = evaluate(a.cloud, queries, a)

    lattice = np.memmap(queries, "<f4", mode="r").reshape(-1, 3)
    origin, spacing = np.array(lattice[0], float), (np.array(lattice[-1], float) - lattice[0])/(a.grid - 1)
    vertices, faces = extract(field.reshape([a.grid]*3), valid.reshape([a.grid]*3), origin, spacing)
    out = ROOT/"results/meshes"/f"{a.cloud.parent.name}_{a.cloud.stem}_{a.method}"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_ply(f"{out}.ply", vertices, faces)
    render(f"{out}.png", vertices, faces, a.view, out.name)
    print(f"{a.method}: field {ms:.1f} ms, {len(vertices):,} vertices, {len(faces):,} faces -> {out}.ply, .png")


if __name__ == "__main__":
    main()
