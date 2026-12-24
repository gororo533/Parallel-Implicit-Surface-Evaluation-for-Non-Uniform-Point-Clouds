"""PCPNet clouds (100k points): 24 shapes x {uniform, gradient, striped, 3 noise levels}  ->  data/pcpnet/<shape>/

All versions of a shape use the transform of the uniform version (longest side = 1) and the same queries.
Eight shapes also get subsets of 12.5k-50k points, and two get query sets of 2^12-2^20 near-surface points (setting sweeps).
The members are read from the zip file directly; nothing is extracted.
"""
import argparse
import zipfile

import numpy as np

from common import DATA, read_cloud, write, write_cloud, write_grid_queries, write_near_queries

VERSIONS = {"uniform": "", "gradient": "_ddist_minmax", "striped": "_ddist_minmax_layers",
            "noise_1e-2": "_noise_white_1.00e-02", "noise_5e-2": "_noise_white_5.00e-02", "noise_1e-1": "_noise_white_1.00e-01"}
SUBSET_SHAPES = ["bunny100k", "Cup33100k", "Liberty100k", "armadillo100k", "fandisk100k", "cylinder100k", "netsuke100k",
                 "star_sharp100k"]
SUBSET_SIZES = [12_500, 25_000, 50_000]


def load(archive, member):
    with archive.open(member) as f:
        return np.loadtxt(f, ndmin=2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", default=DATA/"downloads/pclouds.zip")
    a = p.parse_args()
    archive = zipfile.ZipFile(a.zip)
    files = {n.rsplit("/", 1)[-1]: n for n in archive.namelist() if not n.startswith("__MACOSX")}
    shapes = sorted(f[:-4] for f in files if f.endswith(".xyz")
                    and all(f[:-4] + s + ".xyz" in files for s in ("_ddist_minmax", "_ddist_minmax_layers")))
    if len(shapes) != 24:
        raise SystemExit(f"expected 24 shapes with density versions, found {len(shapes)}")

    for shape in shapes:
        dst = DATA/"pcpnet"/shape
        missing = [v for v in VERSIONS if not (dst/f"{v}.bin").exists()]
        if missing:
            base = load(archive, files[f"{shape}.xyz"])
            center, scale = (base.min(0) + base.max(0))/2, float(np.ptp(base, axis=0).max())
        for version in missing:
            name = shape + VERSIONS[version]
            xyz, normals = load(archive, files[name + ".xyz"]), load(archive, files[name + ".normals"])
            write_cloud(dst/f"{version}.bin", (xyz - center)/scale, normals)
        write_near_queries(dst/"uniform.bin", 8192)
        write_grid_queries(dst/"uniform.bin", [64, 128, 256])

    for i, shape in enumerate(SUBSET_SHAPES):
        dst = DATA/"pcpnet"/shape
        for j, version in enumerate(("uniform", "gradient")):
            for k, n in enumerate(SUBSET_SIZES):
                out = dst/f"{version}_n{n}.bin"
                if not out.exists():
                    pts = read_cloud(dst/f"{version}.bin")
                    rng = np.random.default_rng(3000 + 100*i + 10*j + k)
                    write(out, pts[np.sort(rng.choice(len(pts), size=n, replace=False))])
    for shape in ("Cup33100k", "Liberty100k"):
        for m in (12, 14, 16, 18, 20):
            write_near_queries(DATA/"pcpnet"/shape/"uniform.bin", 2**m, f"near_m{2**m}")


if __name__ == "__main__":
    main()
