# Parallel Implicit Surface Evaluation for Non-Uniform Point Clouds

Evaluating an implicit moving least-squares (IMLS) field at many query points is the core of point-cloud surface reconstruction. Non-uniform sampling makes the work per query highly uneven. This project parallelizes the evaluation with OpenMP and CUDA on one shared grid index. On an RTX 2080 Ti we add two methods to the direct one-thread-per-query mapping:

- **Adaptive lanes** gives each query a number of lanes proportional to its work. It reaches 17× over the baseline under extreme imbalance.
- **Shared neighbors** loads the candidate points of a grid cell once for all queries in the cell. It evaluates reconstruction grids 2.4–4.7× faster than the baseline and more than 200× faster than 10 OpenMP threads.

![Input points and the meshes from the CPU field and the two GPU methods](docs/figures/meshes.png)

*Meshes from the field of each platform (σ = r/4) with the field-evaluation time. The GPU meshes have the same number of vertices as the CPU mesh.*

## Introduction

Implicit methods reconstruct a surface by evaluating a scalar field f(x) in space and extracting its zero level set. For an oriented point cloud (pᵢ, nᵢ), the IMLS field at a query x is the weighted distance to the tangent planes of the points within radius r:

$$f(\mathbf{x})=\frac{\sum_i w_i\,\mathbf{n}_i^{\mathsf T}(\mathbf{x}-\mathbf{p}_i)}{\sum_i w_i},\qquad w_i=e^{-\|\mathbf{x}-\mathbf{p}_i\|^2/2\sigma^2}$$

All queries are independent, but their work is not equal. The points are stored in a uniform grid with cell size r, and a query tests every point in the 27 cells around it. This *candidate count* c(x) ranges from zero to thousands or more because real clouds are sampled unevenly. On a GPU the 32 lanes of a warp run in lock-step, so a warp lasts as long as its heaviest query. We ask how to map such irregular queries onto CPU threads and GPU lanes, and we measure the imbalance with the Gini index of c(x) (0 = equal work).

![Pipeline](docs/figures/overview.png)

All methods share the same grid index, queries and FP32 formula, so time differences come only from the parallel design.

### GPU methods

| Method | `--mode` | Name in the scripts | Mapping |
|---|---|---|---|
| 1 thread/query (baseline) | `cuda` | `thread` | One lane runs one query. |
| 1 warp/query | `cuda-warp` | `warp` | The 32 lanes of a warp split the candidates of one query. |
| **Adaptive lanes** | `cuda-multi` | `multi` | A query gets 1, 4, 8, 16 or 32 lanes (about 64 candidates per lane), or a block of 8 warps from 16,384 candidates on. |
| **Shared neighbors** | `cuda-cell` | `cell` | A warp loads the candidates of one cell into shared memory, and all queries of the cell test them. Crowded cells are split into items of at most 8 queries, which warps take dynamically. |

![Adaptive lanes, shared neighbors and the split of crowded cells](docs/figures/cuda_methods.png)

The exact flags of each method are in [`gpu_experiments/experiments.json`](gpu_experiments/experiments.json). The program also keeps two methods from our proposal, `cuda-binned` and `cuda-adaptive`. They group queries of similar cost, which gave no gain (0.98×), and they are not used in the experiments. Note that `cuda-adaptive` is not the adaptive-lanes method.

### CPU methods

The CPU loops over the queries with an OpenMP `parallel for`. We compare four schedules and four optimizations of the work per query.

| Schedule | `--mode` | Mapping |
|---|---|---|
| serial (reference) | `serial` | One thread. |
| static | `omp-static` | Each thread gets one fixed block of queries. |
| dynamic | `omp-dynamic` | Threads take the next chunk of queries when they finish (chunk 16 or 256, see below). |
| guided | `omp-guided` | Like dynamic, but the chunks start large and shrink. |
| cost | `omp-cost` | Counts c(x) first and cuts the queries into one block of equal estimated work per thread. |

| Optimization | Flags | Effect |
|---|---|---|
| K: skip empty queries | `--skip-empty cell` | A query whose 27 cells hold no point is written invalid without a search. |
| S: SoA + AVX2 | `--kernel simd` | Separate coordinate arrays; eight candidates per AVX2 instruction with a masked tail. |
| G: adaptive grid | `--grid adaptive` | Splits a crowded cell into up to 4³ sub-cells and skips those that miss the query ball. |
| O: Morton order | `--order morton` | Evaluates the queries along a Morton curve for cache reuse. |

The exact flags are in [`cpu_experiments/experiments.json`](cpu_experiments/experiments.json).

## Repository layout

```
include/, src/        IMLS core, grid index, OpenMP and CUDA (src/cuda.cu) backends, command-line program
tests/                all backends against an independent NumPy reference
data_prep/            download and generate every input of the experiments
gpu_experiments/      environment, build, experiment runner, summary and mesh reconstruction for the RTX 2080 Ti
cpu_experiments/      environment, build, experiment runner and summary for the six performance cores of a laptop CPU
docs/figures/         figures of this README
```

`data/`, `build/` and `results/` are created by the scripts and ignored by git.

## Running the GPU experiments

Requirements: Linux, an RTX 2080 Ti with a driver that supports CUDA 12.8, `g++` with OpenMP, and conda. All commands run from the root of the repository.

**1. Environment and build**

```bash
conda env create -f gpu_experiments/environment.yml
conda activate imls-2080ti
bash gpu_experiments/setup.sh            # builds build/gpu; TEST=1 also runs the tests on the GPU
```

**2. Data**

```bash
bash data_prep/prepare_data.sh           # about 11 GB; checks SHA-256 sums at the end
```

This downloads PCPNet and seven Stanford scans, samples the clouds and writes the query sets. An interrupted run can be restarted. If a server is not reachable, put the archive in `data/downloads/` by hand and rerun the script; the checksums show whether it is the right file.

**3. Experiments**

```bash
python gpu_experiments/run_experiments.py --list               # all experiments
python gpu_experiments/run_experiments.py hotspot --limit 2    # short check with two inputs
python gpu_experiments/run_experiments.py benchmark --gpu 0    # one experiment on one GPU
python gpu_experiments/run_experiments.py all                  # everything
python gpu_experiments/summarize.py                            # tables and figures from the finished inputs
```

| Experiment | Inputs | Purpose |
|---|---:|---|
| `benchmark` | 360 | the four methods on all data sets |
| `ablation` | 360 | contribution of each optimization |
| `hotspot` | 24 | controlled imbalance |
| `density` | 112 | Stanford models with four kinds of sampling |
| `reconstruction` | 236 | 128³ and 256³ grids, checked against the OpenMP field |
| `sweep_grid`, `sweep_points`, `sweep_radius`, `sweep_queries` | 823 | grid resolution G, points N, radius r, number of queries M |
| `cpu_reference` | 35 | the fastest CPU version of the GPU host |

One 100k-point input takes about 15 s with four methods, so the large experiments run for hours. Finished inputs are kept, and the same command resumes the run. The runner waits until the GPU has no other process and warms it up for 600 ms before each run. It discards a run if another process appears, and it stops if a field differs from the reference (equal validity masks, |Δf| ≤ 2·10⁻⁵ + 2·10⁻⁴|f|). Results go to `results/gpu/`.

**4. Meshes**

```bash
python gpu_experiments/reconstruct.py data/pcpnet/bunny100k/gradient.bin --method cell
python gpu_experiments/reconstruct.py data/stanford/dragon/n2m.bin --grid 256 --radius 0.0179 --method cell
```

This evaluates the field, runs marching cubes and writes a PLY mesh and a picture to `results/meshes/`.

**Single run**

```bash
build/gpu/imls_bench --points data/pcpnet/bunny100k/gradient.bin --queries data/pcpnet/bunny100k/queries_grid128.bin \
  --radius 0.08 --sigma 0.04 --mode cuda-cell --gpu-layout soa --cell-stage shared --cell-chunk 8 --repeat 5 --warmup 2 --out run
```

Point files are headerless little-endian float32 records `x y z nx ny nz`, and query files are `x y z`. The program writes `run_metrics.json` (times), `run_field.bin`, `run_valid.bin` and `run_cost.bin` (c(x)).

## Running the CPU experiments

Requirements: Linux, an x86-64 CPU with AVX2, `g++` with OpenMP, and conda. The scripts use cores 0–5 (the six performance cores of an Intel Core Ultra 7 255H); change `cores` in `cpu_experiments/experiments.json` for another CPU. The data are the same as for the GPU (step 2 above).

```bash
conda env create -f cpu_experiments/environment.yml
conda activate imls-cpu
bash cpu_experiments/setup.sh                                  # builds build/cpu; TEST=1 also runs the tests
python cpu_experiments/run_experiments.py --list               # all experiments
python cpu_experiments/run_experiments.py hotspot --limit 2    # short check with two inputs
python cpu_experiments/run_experiments.py all                  # everything, about 5 hours
python cpu_experiments/summarize.py                            # results/cpu/SUMMARY.md and fig_cpu.png
```

| Experiment | Inputs | Purpose |
|---|---:|---|
| `chunk` | 40 | chunk size of dynamic and guided |
| `benchmark` | 360 | four schedules and SIMD on the inputs of the GPU benchmark |
| `order` | 173 | the same near-surface queries sorted in spatial (Morton) order |
| `factorial` | 32 | all 16 combinations of K, S, G and O |
| `hotspot` | 24 | controlled imbalance |
| `density` | 42 | Stanford models with three more kinds of sampling |
| `reconstruction` | 113 | 128³ and 256³ grids of the GPU experiment |
| `scaling` | 4 | T = 1…6 with a free clock and with the clock held low |

Every method first runs once to estimate its time and then repeats as often as fits in about 0.5 s (3 to 15 times); we keep the median. The base serial run comes first on each input, and the order of the other methods rotates from input to input, so no method always runs in the same power state. The clock of the used cores is logged during every run, because six busy cores run slower than one. Every field is compared with the serial field (equal validity masks, |Δf| ≤ 2·10⁻⁵ + 2·10⁻⁴|f|). Results go to `results/cpu/`, and the same command resumes an interrupted run.

## Results

Setup: RTX 2080 Ti (11 GB), CUDA 12.8, driver 570, Ubuntu 24.04, g++ 13.3. The data are synthetic shapes, 24 PCPNet shapes and 7 Stanford scans with 100k to 2M points. We use r = 0.08·√(10⁵/N) and σ = r/2 unless stated. Times are the median of repeated runs and cover scheduling, evaluation and write-back, but not file I/O or index building. **Speedup is relative to the 1 thread/query baseline on the same GPU**, as the geometric mean over inputs.

### Benchmark (360 inputs)

| Data | Queries | Inputs | 1 warp/query | Adaptive lanes | Shared neighbors |
|---|---|---:|---:|---:|---:|
| PCPNet 100k | near-surface | 144 | **5.86×** | 5.30× | 5.55× |
| | 64³ grid | 144 | 1.68× | 1.96× | **3.28×** |
| Synthetic 100k | near-surface | 8 | 4.86× | 5.18× | **6.55×** |
| | 64³ grid | 8 | 3.17× | 4.28× | **5.32×** |
| Stanford 100k | near-surface | 7 | 3.76× | 3.73× | **6.84×** |
| | 64³ grid | 7 | 1.46× | 1.72× | **3.24×** |
| | 128³ grid | 7 | 0.91× | 1.06× | **2.18×** |
| Stanford 500k | near-surface | 7 | 2.46× | 2.44× | **7.58×** |
| | 64³ grid | 7 | 2.46× | 2.76× | **5.12×** |
| Stanford 2M | near-surface | 7 | 2.45× | 2.47× | **5.55×** |
| | 64³ grid | 7 | 2.45× | 2.64× | **3.64×** |
| | 256³ grid | 7 | 0.77× | 1.04× | **4.56×** |
| **All** | | 360 | 2.92× | 3.06× | **4.37×** |

Shared neighbors is the fastest method on 281 of the 360 inputs, and the baseline on none. Its largest single improvement is the split of crowded cells: the shared-memory tile alone gives 1.44×, the split raises this to 3.50×, and storing positions and normals in separate arrays to 3.85× (relative to shared neighbors without these steps).

![Speedup against imbalance](docs/figures/imbalance.png)

*Speedup against imbalance for the benchmark, density and reconstruction inputs. Grid queries favor shared neighbors. On near-surface queries adaptive lanes gains with the imbalance.*

### Controlled imbalance

A share α of the 100k points is moved into one hot spot, which raises the Gini index of the near-surface queries from 0.07 to 0.91. The speedup of adaptive lanes grows up to 17.3×, and it is the fastest method on 16 of the 24 inputs. Shared neighbors stays at about 4–9×.

![Hot-spot clouds](docs/figures/hotspot_clouds.png)
![Speedup against the share of points in the hot spot](docs/figures/hotspot.png)

### Surface reconstruction

Median field-evaluation time in ms (σ = r/2). "CPU" is OpenMP with dynamic scheduling and 10 threads on a Xeon Silver 4210.

| Data (clouds) | CPU | 1 thread/query | 1 warp/query | Adaptive lanes | Shared neighbors | over baseline | over CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCPNet, 128³ (96) | 1,895 | 23.7 | 22.1 | 19.0 | **9.2** | 2.39× | 206× |
| Synthetic, 128³ (8) | 2,465 | 31.3 | 26.7 | 23.6 | **12.3** | 2.47× | 210× |
| Stanford 2M, 256³ (7) | 8,289 | 151.3 | 193.2 | 142.8 | **32.6** | 4.65× | 249× |

Plain OpenMP is not the fastest CPU version. Against the CPU version with AVX2, an adaptive grid and Morton order, shared neighbors is still 13–68× faster (35 cases). In all 236 reconstructions no validity bit differs from the CPU field, and the largest field difference is 7.5·10⁻⁷.

### Scalability

![Speedup against grid resolution, points, radius and queries](docs/figures/sweeps.png)

*One setting varies at a time. The solid line in the last panel is the Stanford dragon.*

- **Shared neighbors gains with the problem size**: 1.95× at 100k points to 4.60× at 2M points on 256³ grids, and 17.3× with 2²⁰ near-surface queries.
- **No method is best everywhere.** Very light queries (r = 0.01) or very few queries (4,096) favor 1 warp/query or adaptive lanes, extreme imbalance favors adaptive lanes, and dense workloads favor shared neighbors.

### CPU

Setup: Intel Core Ultra 7 255H laptop, 6 performance cores (T = 6), g++ 13.3 with `-O3 -ffp-contract=off` (AVX2 for S). **Speedup is relative to the serial run on the same input**, as the geometric mean over inputs.

| Schedule | near-surface (173) | near-surface, Morton order (173) | grid (187) |
|---|---:|---:|---:|
| static | 4.76× | 3.98× | 3.21× |
| dynamic | 5.00× | **5.18×** | **5.25×** |
| guided | **5.10×** | 4.35× | 4.13× |
| cost | 4.47× | 4.33× | 4.66× |
| dynamic + SIMD | **38.3×** | | **34.5×** |

- **Order, not density, decides when the schedule matters.** Near-surface queries are in random order, so every static block gets a mix of dense and sparse queries; even at a hot-spot Gini index of 0.93 static keeps 0.74–0.82 efficiency. Grid queries are in spatial order, so a dense region lands in one block: static falls from 0.67 to 0.25 efficiency as the hot spot grows, while dynamic stays at 0.85–0.92.
- **The rest is the clock.** Dynamic reaches a median efficiency of 0.89 with all threads equally busy. Six busy cores run at about 4.2 GHz instead of 4.7 GHz for one; adjusted for the measured clock the efficiency is 0.98. With the clock held low on all cores, T = 6 gives 6.2× (scalar) and 6.1× (SIMD) instead of 5.3× and 5.5×.
- **Cheaper queries.** SoA with AVX2 makes each query 4.9–5.4× cheaper. Skipping empty queries does not help, splitting crowded cells helps the scalar code (1.16–1.27×) but hardly SIMD, and Morton order adds 9% on near-surface queries. Over the 360 inputs dynamic + SIMD is 36.3× faster than serial.
- **Reconstruction.** Dynamic + SIMD needs a median of 164 ms (PCPNet 128³), 107 ms (synthetic 128³) and 582 ms (Stanford 2M, 256³), so shared neighbors on the RTX 2080 Ti is 8.7–17.9× faster than the six laptop cores.

## Data sources

- [PCPNet](https://geometry.cs.ucl.ac.uk/projects/2018/pcpnet/): Guerrero et al., *PCPNet: Learning Local Shape Properties from Raw Point Clouds*, 2018.
- [The Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/): armadillo, bunny, dragon, happy buddha, lucy, xyzrgb dragon and xyzrgb statuette.
