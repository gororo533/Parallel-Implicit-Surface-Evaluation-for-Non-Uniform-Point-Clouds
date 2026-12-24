"""Sphere and torus clouds (100k points).

data/synthetic/<shape>/  uniform, gradient, clustered and skewed sampling
data/hotspot/<shape>/    alpha0.00 ... alpha0.95: a share alpha of the points lies in one Gaussian spot
"""
import numpy as np

from common import DATA, SEED, lattice, write, write_grid_queries

SHAPES = ("sphere", "torus")
DISTRIBUTIONS = ("uniform", "gradient", "clustered", "skewed")
ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.95)
N, NEAR, BAND = 100_000, 32_768, .045
R, MAJOR, MINOR = .5, .35, .15


def extent(shape):
    return R if shape == "sphere" else MAJOR + MINOR


def spot_center(shape):
    return np.array([0, 0, R]) if shape == "sphere" else np.array([MAJOR + MINOR, 0, 0])


def uniform_surface(rng, n, shape):
    if shape == "sphere":
        z = rng.uniform(-1, 1, n)
        theta = rng.uniform(0, 2*np.pi, n)
        a = np.sqrt(1 - z*z)
        normal = np.column_stack((a*np.cos(theta), a*np.sin(theta), z))
        return R*normal, normal
    # Rejection on the area element (MAJOR + MINOR cos v) du dv; uniform angles alone are biased.
    parts, count = [], 0
    while count < n:
        v = rng.uniform(0, 2*np.pi, max(32, 2*(n - count)))
        v = v[rng.random(len(v)) < (MAJOR + MINOR*np.cos(v))/(MAJOR + MINOR)]
        parts.append(v)
        count += len(v)
    v = np.concatenate(parts)[:n]
    u = rng.uniform(0, 2*np.pi, n)
    normal = np.column_stack((np.cos(v)*np.cos(u), np.cos(v)*np.sin(u), np.sin(v)))
    ring = MAJOR + MINOR*np.cos(v)
    return np.column_stack((ring*np.cos(u), ring*np.sin(u), MINOR*np.sin(v))), normal


def sample_surface(rng, n, shape, distribution):
    if distribution == "uniform":
        return uniform_surface(rng, n, shape)
    xyzs, normals, count = [], [], 0
    size = extent(shape)
    while count < n:
        xyz, normal = uniform_surface(rng, min(1_000_000, max(1024, 8*(n - count))), shape)
        if distribution == "gradient":
            prob = .06 + .94*np.clip((xyz[:, 0]/size + 1)/2, 0, 1)
        elif distribution == "skewed":
            prob = .008 + .992*np.exp(-np.sum((xyz - spot_center(shape))**2, axis=1)/(2*(.12*size)**2))
        else:  # clustered
            centers = np.array([[0, 0, R], [R, 0, 0], [0, -R, 0]]) if shape == "sphere" else \
                np.array([[MAJOR + MINOR, 0, 0], [0, MAJOR + MINOR, 0], [-MAJOR, 0, MINOR]])
            d2 = ((xyz[:, None] - centers)**2).sum(2).min(1)
            prob = .035 + .965*np.exp(-d2/(2*(.20*size)**2))
        keep = rng.random(len(xyz)) < prob
        xyzs.append(xyz[keep])
        normals.append(normal[keep])
        count += int(keep.sum())
    return np.concatenate(xyzs)[:n], np.concatenate(normals)[:n]


def spot_sample(rng, n, shape):
    """n surface points inside the Gaussian spot of the skewed distribution."""
    xs, ns, got = [], [], 0
    while got < n:
        xyz, normal = uniform_surface(rng, 1_000_000, shape)
        keep = rng.random(len(xyz)) < np.exp(-np.sum((xyz - spot_center(shape))**2, axis=1)/(2*(.12*extent(shape))**2))
        xs.append(xyz[keep])
        ns.append(normal[keep])
        got += int(keep.sum())
    return np.concatenate(xs)[:n], np.concatenate(ns)[:n]


def analytic_queries(dst, shape, seed):
    """near-surface and 64^3 queries that do not depend on the sampling of the clouds"""
    rng = np.random.default_rng(seed)
    xyz, normal = uniform_surface(rng, NEAR, shape)
    write(dst/"queries_near.bin", xyz + rng.uniform(-BAND, BAND, (NEAR, 1))*normal)
    half = extent(shape) + .12
    write(dst/"queries_grid64.bin", lattice([-half]*3, [half]*3, 64))


def main():
    for k, shape in enumerate(SHAPES):
        dst = DATA/"synthetic"/shape
        if not (dst/"queries_grid128.bin").exists():
            for i, distribution in enumerate(DISTRIBUTIONS):
                rng = np.random.default_rng(SEED + 1000*i)
                write(dst/f"{distribution}.bin", np.column_stack(sample_surface(rng, N, shape, distribution)))
            analytic_queries(dst, shape, SEED + 100_000)
            write_grid_queries(dst/"uniform.bin", [128])

        dst = DATA/"hotspot"/shape
        if not (dst/"queries_grid64.bin").exists():
            for j, alpha in enumerate(ALPHAS):
                rng = np.random.default_rng(1000 + 100*k + j)
                in_spot = round(N*alpha)
                xyz, normal = uniform_surface(rng, N - in_spot, shape)
                if in_spot:
                    xs, ns = spot_sample(rng, in_spot, shape)
                    xyz, normal = np.concatenate([xyz, xs]), np.concatenate([normal, ns])
                order = rng.permutation(N)
                write(dst/f"alpha{alpha:.2f}.bin", np.column_stack((xyz[order], normal[order])))
            analytic_queries(dst, shape, 7 + k)


if __name__ == "__main__":
    main()
