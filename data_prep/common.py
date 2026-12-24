"""File formats and query sets shared by the data preparation scripts.

Clouds are headerless little-endian float32 records (x y z nx ny nz); queries are (x y z).
Every model has its own directory:  <cloud>.bin,  queries_near.bin,  queries_grid<G>.bin
All clouds of a model share the same queries.
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1]/"data"
SEED = 42


def write(path, array):
    """Write float32 records; the rename keeps an interrupted run from leaving a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    np.asarray(array).astype("<f4").tofile(tmp)
    tmp.replace(path)
    print(f"  {path.relative_to(DATA)}", flush=True)


def write_cloud(path, xyz, normals):
    lengths = np.linalg.norm(normals, axis=1)
    if xyz.shape != normals.shape or not np.isfinite(xyz).all() or not np.isfinite(normals).all() or (lengths < 1e-12).any():
        raise ValueError(f"{path}: invalid points or normals")
    write(path, np.column_stack((xyz, normals/lengths[:, None])))


def read_cloud(path):
    return np.fromfile(path, "<f4").reshape(-1, 6)


def lattice(lo, hi, grid):
    """grid^3 lattice in C order (z changes fastest)."""
    axes = [np.linspace(lo[k], hi[k], grid, dtype=np.float32) for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def write_grid_queries(cloud, grids, padding=.10):
    """queries_grid<G>.bin next to the cloud: a lattice over its bounding box plus padding."""
    cloud = Path(cloud)
    missing = [g for g in grids if not (cloud.parent/f"queries_grid{g}.bin").exists()]
    if missing:
        pts = read_cloud(cloud)
        lo, hi = pts[:, :3].min(0) - padding, pts[:, :3].max(0) + padding
        for g in missing:
            write(cloud.parent/f"queries_grid{g}.bin", lattice(lo, hi, g))


def write_near_queries(cloud, count, name="near", band=.04):
    """queries_<name>.bin next to the cloud: points of the cloud moved by at most `band` along their normals."""
    cloud = Path(cloud)
    out = cloud.parent/f"queries_{name}.bin"
    if out.exists():
        return
    pts = read_cloud(cloud)
    rng = np.random.default_rng(SEED)
    chosen = pts[rng.integers(len(pts), size=count)]
    normals = chosen[:, 3:]/np.linalg.norm(chosen[:, 3:], axis=1, keepdims=True)
    write(out, chosen[:, :3] + normals*rng.uniform(-band, band, (count, 1)))
