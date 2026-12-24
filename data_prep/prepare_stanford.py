"""Clouds sampled from seven Stanford scans  ->  data/stanford/<model>/

n100k, n500k, n2m        area-uniform samples with face normals (longest side of the mesh = 1)
n250k, n1m               random subsets of n2m
n100k_*, n2m_*           gradient, clustered and skewed sampling
Queries come from the uniform 100k cloud, so every cloud of a model shares them.
"""
import argparse
import gzip
from pathlib import Path
import shutil
import tarfile
import tempfile

import numpy as np
from plyfile import PlyData

from common import DATA, SEED, read_cloud, write, write_cloud, write_grid_queries, write_near_queries

# model -> (archive, member of the tar file or None for a plain .ply.gz)
MODELS = {
    "armadillo": ("Armadillo.ply.gz", None),
    "bunny": ("bunny.tar.gz", "bunny/reconstruction/bun_zipper.ply"),
    "dragon": ("dragon_recon.tar.gz", "dragon_recon/dragon_vrip.ply"),
    "happy_buddha": ("happy_recon.tar.gz", "happy_recon/happy_vrip.ply"),
    "lucy": ("lucy.tar.gz", "lucy.ply"),
    "xyzrgb_dragon": ("xyzrgb_dragon.ply.gz", None),
    "xyzrgb_statuette": ("xyzrgb_statuette.ply.gz", None),
}
DISTRIBUTIONS = ("uniform", "gradient", "clustered", "skewed")
SIZES = {"n100k": 100_000, "n500k": 500_000, "n2m": 2_000_000}
CLOUDS = [(size, "uniform") for size in SIZES] + [(size, d) for size in ("n100k", "n2m") for d in DISTRIBUTIONS[1:]]


def read_mesh(path, member):
    """Vertices and faces of one PLY file; a tar archive is not extracted."""
    with tempfile.TemporaryFile() as stream:
        if member is None:
            with gzip.open(path, "rb") as f:
                shutil.copyfileobj(f, stream, 1 << 20)
        else:
            with tarfile.open(path) as tar, tar.extractfile(member) as f:
                shutil.copyfileobj(f, stream, 1 << 20)
        stream.seek(0)
        ply = PlyData.read(stream, mmap="r", known_list_len={"face": {"vertex_indices": 3}})
        v = np.column_stack([ply["vertex"][k] for k in ("x", "y", "z")]).astype(np.float64)
        f = ply["face"].data["vertex_indices"]
        f = np.stack(f) if f.dtype == object else np.asarray(f)
    return v, f.astype(np.int64)


def triangles(path, member):
    v, f = read_mesh(path, member)
    lo, hi = v.min(0), v.max(0)
    center, scale = (lo + hi)/2, float((hi - lo).max())
    spots = v[[v[:, 2].argmax(), v[:, 0].argmax(), v[:, 1].argmin()]]
    tri = v[f]
    tri -= center
    tri /= scale
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    good = area2 > 1e-14
    cdf = np.cumsum(area2[good])
    cdf /= cdf[-1]
    return dict(triangles=tri[good], normals=normal[good], cdf=cdf, lo=(lo - center)/scale, hi=(hi - center)/scale,
                spots=(spots - center)/scale)


def sample_uniform(rng, n, mesh):
    ids = np.minimum(np.searchsorted(mesh["cdf"], rng.random(n)), len(mesh["cdf"]) - 1)
    u, w = np.sqrt(rng.random(n)), rng.random(n)
    t = mesh["triangles"][ids]
    xyz = (1 - u[:, None])*t[:, 0] + (u*(1 - w))[:, None]*t[:, 1] + (u*w)[:, None]*t[:, 2]
    return xyz, mesh["normals"][ids]


def sample(rng, n, mesh, distribution):
    """Area-uniform proposals, accepted with a density that depends on the position."""
    if distribution == "uniform":
        return sample_uniform(rng, n, mesh)
    xyzs, normals, have = [], [], 0
    while have < n:
        xyz, normal = sample_uniform(rng, min(1_000_000, max(1024, 8*(n - have))), mesh)
        if distribution == "gradient":
            x = (xyz[:, 0] - mesh["lo"][0])/max(float(mesh["hi"][0] - mesh["lo"][0]), 1e-12)
            prob = .06 + .94*np.clip(x, 0, 1)
        elif distribution == "clustered":
            d2 = ((xyz[:, None] - mesh["spots"])**2).sum(2).min(1)
            prob = .035 + .965*np.exp(-d2/(2*.10**2))
        else:  # skewed
            d2 = ((xyz - mesh["spots"][0])**2).sum(1)
            prob = .008 + .992*np.exp(-d2/(2*.06**2))
        keep = rng.random(len(xyz)) < prob
        xyzs.append(xyz[keep])
        normals.append(normal[keep])
        have += int(keep.sum())
    return np.concatenate(xyzs)[:n], np.concatenate(normals)[:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--downloads", type=Path, default=DATA/"downloads")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="to generate models in parallel processes")
    a = p.parse_args()
    for i, (model, (archive, member)) in enumerate(MODELS.items()):
        if model not in a.models:
            continue
        dst = DATA/"stanford"/model
        name = lambda size, d: size if d == "uniform" else f"{size}_{d}"
        missing = [(s, d) for s, d in CLOUDS if not (dst/f"{name(s, d)}.bin").exists()]
        if missing:
            mesh = triangles(a.downloads/archive, member)
            for size, distribution in missing:
                n = SIZES[size]
                rng = np.random.default_rng(SEED + n + 1000*DISTRIBUTIONS.index(distribution))
                write_cloud(dst/f"{name(size, distribution)}.bin", *sample(rng, n, mesh, distribution))
            del mesh
        for size, n, seed in (("n250k", 250_000, 1000 + i), ("n1m", 1_000_000, 2000 + i)):
            if not (dst/f"{size}.bin").exists():
                pts = read_cloud(dst/"n2m.bin")
                rng = np.random.default_rng(seed)
                write(dst/f"{size}.bin", pts[np.sort(rng.choice(len(pts), size=n, replace=False))])
        write_near_queries(dst/"n100k.bin", 32_768)
        write_grid_queries(dst/"n100k.bin", [64, 128, 256])
    for m in (12, 14, 16, 18, 20) if "dragon" in a.models else ():
        write_near_queries(DATA/"stanford/dragon/n100k.bin", 2**m, f"near_m{2**m}")


if __name__ == "__main__":
    main()
