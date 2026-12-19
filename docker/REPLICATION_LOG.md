---
venue: IROS
year: 2025
repo: leggedrobotics__foci
url: https://github.com/leggedrobotics/foci
commit: 0e38d7e
paper: "FOCI: Trajectory Optimization on Gaussian Splats"
languages: Python
ros: none
upstream_docker: Dockerfile broken (COPY coinhsl needs the licensed HSL MA27 sources)
replication_files: docker/Dockerfile.demo, docker/demo/stonehenge_benchmark.py
base_image: python:3.10-slim-bookworm
gpu_required: optional
data: downloaded Stonehenge Gaussian splat from the repo's Git LFS (34 MB, 138,829 Gaussians)
demo: 6 Stonehenge crossings of demos/stonehenge.py, headless, Warp collision functor on the RTX 3090, warm-up + median of 3; success, time, normalised path length, clearance vs paper
run_command: docker build -f docker/Dockerfile.demo -t osrr/leggedrobotics__foci:demo . && docker run --rm --gpus all --cpus=3 osrr/leggedrobotics__foci:demo
result: partial
result_detail: "Stonehenge (138,829 Gaussians, RTX 3090, MUMPS): 6/6 queries solved in every run, IPOPT solve 0.53-0.99 s (paper 0.83 s), path length 0.835 (paper 0.88); RESULT FAIL on the fixed criterion: total time 5.5-6.8 s (paper 0.78 s) because the shipped RRT* initial guess takes 4.7-6.2 s (paper 0.55 s), and min clearance -0.035 to 0.010 m (paper 0.27 m); CPU-only path works, solve 77x slower"
fixes: upstream Dockerfile needs licensed HSL, replaced by pinned requirements.txt image with IPOPT MUMPS instead of MA27; editable urdf2casadi line points at an empty gitlink, installed from the same commit; Stonehenge splat is a Git LFS pointer, fetched from GitHub LFS media and sha256-checked; viser visualiser dropped (headless script); interpreter crash at exit (free() invalid pointer, exit 139) bypassed with os._exit after results are written
image_size: 3.65 GB
build_minutes: 5
work_minutes: 55
date: "2026-12-19"
---

# FOCI (IROS 2025) — replication log

## Summary

FOCI plans orientation-aware trajectories by optimising a B-spline with IPOPT, with a collision cost given by the
overlap integral between robot Gaussians and the scene's 3D Gaussian Splat, evaluated (value and Jacobian) by NVIDIA
Warp kernels. The only scene the repository distributes is Stonehenge (Git LFS, 138,829 Gaussians, the paper's
"138k"). I ran the six crossings of the authors' `demos/stonehenge.py` headless on the RTX 3090 with the authors'
planner settings and the paper's timing protocol (warm-up, then median of 3). The optimiser behaves as in the
paper: 6/6 queries converge, the IPOPT solve takes 0.53–0.99 s on average (paper 0.83 s), and the normalised path
length is 0.835 (paper 0.88). The pass criterion fixed before the first run still fails, on two counts. The total
planning time is 5.5–6.8 s against the paper's 0.78 s, because the RRT* initial guess the code ships takes 4.7–6.2 s
(the paper's Table II gives 0.55 s, with an A* initial guess in the IROS version). The minimum clearance is about 0 m
(−0.035 to +0.010 m), against 0.27 m in IROS Table III. Result: **partial**. The upstream Dockerfile cannot be built
without the licensed HSL MA27 sources, so IPOPT uses MUMPS. A CPU-only path exists and works, but it is about 77
times slower in the solve.

## Repository

- `src/`: robots (mobile / drone / manipulator as Gaussians), environment (`convolution.py`: Warp kernels wrapped
  as CasADi callbacks), optimisation (`problem.py`: NLP, IPOPT options in `solver.py`), planning (`Planner` caches the
  built NLP across `plan()` calls), initialisers (OMPL RRT*, straight line), and benchmark helpers and CHOMP/STOMP
  baselines (`src/benchmark/`).
- `demos/`: Stonehenge, Bonsai, Coffee Table, Forest, Barrel/Rock (all open a viser web viewer). All but Barrel/Rock
  request `linear_solver="ma27"` (Stonehenge: `demos/stonehenge.py:98`).
- `data/stonehenge.ply`: Git LFS pointer (133 B) in a plain clone. The Polycam scenes (Bonsai, Coffee Table, Forest,
  Barrel, Rock) are not distributed: they would have to be downloaded from poly.cam, which this run did not do.
- `docs/results.csv`: the authors' benchmark output for Bonsai, Coffee Table, Forest and Barrel/Rock (journal
  Table V). It has no Stonehenge rows.
- Paper: IROS 2025 version (arXiv 2505.08510) and the extended journal version (arXiv 2611.33380), which the code
  follows (CHOMP/STOMP baselines, UR5 and UAV experiments).
- `requirements.txt` pins Python 3.10-era packages (CasADi 3.7.2, warp-lang 1.10.0, ompl 1.7.0, open3d 0.19.0,
  numpy 1.26.4). The `-e git+…urdf2casadi` line points at `urdf2casadi/`, an empty gitlink with no `.gitmodules`.

## Steps

1. **Paper target.** Stonehenge, ANYmal, M = 3 robot Gaussians. Journal Table IV (= IROS Table II): initial guess
   0.55 s, solve 0.83 s, 138k Gaussians. Journal Table VI (= IROS Table III, "Ours"): total computation time 0.78 s,
   path length 0.88 (normalised by the scene's XY diagonal), mean over the start/goal pairs of Fig. 9. IROS
   Table III also gives a minimum safety distance of 0.27 m. Paper hardware: i7-8750H + RTX 2070 Max-Q, IPOPT with
   MA27. Protocol (journal §IV): one warm-up, then the median of 3 runs.
2. **Pass criterion, fixed at 16:45 before the first run** (also in the demo script's constants): on the 6 crossings
   of `demos/stonehenge.py` with the authors' settings, warm-up + median of 3:
   (a) 6/6 queries return IPOPT success; (b) mean normalised path length within 0.15 of 0.88;
   (c) mean total planning time ≤ 3 × 0.78 s = 2.34 s; (d) minimum clearance > 0 m on every query (the repo's own
   paper-style metric: `minimum_robot_environment_distance(..., opacities, include_robot_covariance=False)`).
3. **Triage.** Classic optimisation, no training and no network: in scope. The HSL MA27 solver is licensed, so I
   used MUMPS, which ships with the CasADi wheel. I did not obtain an HSL licence.
4. **Data.** `data/stonehenge.ply` is an LFS pointer (`oid sha256:b81e2505…`, size 34,431,123). Downloaded from
   `https://media.githubusercontent.com/media/leggedrobotics/foci/0e38d7e/data/stonehenge.ply`. The sha256 matches the
   pointer, and the header reads `element vertex 138829`. The Dockerfile fetches and checks it at build time.
5. **Upstream Dockerfile** (`nvidia/cuda:12.2.0-base-ubuntu20.04`, builds HSL, IPOPT and CasADi from source): fails
   at step 25/58 with `COPY coinhsl /ThirdParty-HSL/coinhsl` → `"/coinhsl": not found`.
   It cannot be built without the licensed sources. Left untouched.
6. **`docker/Dockerfile.demo`** (`python:3.10-slim-bookworm`): `pip install -r requirements.txt` without the `-e`
   line, then urdf2casadi from the same pinned commit (`36886aa`); LFS splat; non-root `USER foci`; `MAKEFLAGS=-j3`
   (no compilation is needed: everything is a wheel). It built at the first attempt (pip layer 245 s, 3.65 GB). All
   containers ran with `--cpus=3`; the CPU-only run also had `-e NVIDIA_VISIBLE_DEVICES=void`.
7. **`docker/demo/stonehenge_benchmark.py`**: the same queries (12 points on a circle 1.02 × the scene radius after
   the demo's ×20 scaling, crossings i → i+6, start yaw π/2), robot, `JointGroups`, `RRTStarInitializer(seed 10)`,
   12 control points, 25 samples, weights and vmax as `demos/stonehenge.py`. It uses the repo's
   `median_solve_time`, `task_path_length`, `scene_size` and `minimum_robot_environment_distance`, as in the
   authors' `src/benchmark/benchmark_bonsai.py`. Warp device chosen by `FOCI_DEVICE`. `FOCI_ROBOT=3g` adds a
   3-Gaussian robot (offsets ±0.35 m along the body axis, σ = 0.1 m; my choice, since the paper gives no offsets).
8. **Run 1** (GPU, 1 Gaussian, the authors' demo robot): FAIL on criteria (c) and (d). The script then crashed at
   interpreter exit with `free(): invalid pointer` (exit 139), after all results were printed.
   This happens during shutdown teardown of the CasADi callbacks that hold Warp arrays. Fix: `os._exit(code)` after
   flushing, so the exit code is 1 or 0 again.
9. **Run 2** (GPU, 3 Gaussians, the paper's M = 3) and **run 3** (GPU, 1 Gaussian, repeat of run 1): both FAIL on
   (c) and (d). Runs 1 and 3 give the same trajectories (same iteration counts and lengths); only the timings change.
10. **Run 4** (CPU only, `FOCI_DEVICE=cpu`, warm-up + 1): 6/6 solved; solve 40.7 s mean against 0.53 s on the GPU.
11. **Diagnosis of the time gap.** Every RRT* call prints `MobileRobot declares no finite limits for joints [0, 1];
    RRT* will sample start +- 50.0` (`rrtstar_initializer.py:221`), and OMPL reports `0 goal states in tree … Final
    solution cost inf`. RRT* samples a 100 m box around a 16 m scene and returns an approximate path after its
    stall/10 s budget. **Run 5** (deviation, not used for the result): `FOCI_XY_LIMITS=1` gives x and y bounds of
    ±1.1 × the query radius, as the warning suggests. The initial guess drops to 2.6 s and the total to 2.59 s, still
    above 2.34 s. Clearance stays ≈ 0. Two queries end 0.18 m from the goal (the goal is a soft cost, and the
    bounds are active).
12. **Clearance probe** (one query, a small probe script not included here): the closest opaque splat is at (3.13, −0.84, 0.40) m, with
    σ_max 0.13 m, and its centre is 0.12 m from the path centre at body height. With the robot's covariance included,
    the clearance is −0.076 m. The optimised paths therefore graze splats inside the stone circle. The planner's
    obstacle term is a weighted soft cost (weight 2 against goal 5), not a constraint.

## Result

Run 3 (default command, GPU):

```
[demo] Warp device: cuda:0  robot: 1g  IPOPT linear solver: mumps  repeats: 1 warm-up + 3
[demo] scene: 138829 Gaussians, XY diagonal 16.24 m, query circle radius 6.68 m
[demo] query 0->6: success=True (Solve_Succeeded, 186 it)  median total 4.321 s  (last: init 2.416 s, solve 0.841 s)  path 0.830 (RRT* 1.053)  clearance 0.038 m  goal err 0.000 m
[demo] query 1->7: success=True (Solve_Succeeded, 147 it)  median total 6.786 s  (last: init 9.428 s, solve 0.667 s)  path 0.826 (RRT* 1.385)  clearance -0.021 m  goal err 0.000 m
[demo] query 2->8: success=True (Solve_Succeeded, 37 it)  median total 4.199 s  (last: init 4.019 s, solve 0.179 s)  path 0.839 (RRT* 1.000)  clearance -0.006 m  goal err 0.001 m
[demo] query 3->9: success=True (Solve_Succeeded, 61 it)  median total 6.670 s  (last: init 6.424 s, solve 0.246 s)  path 0.851 (RRT* 0.983)  clearance -0.003 m  goal err 0.001 m
[demo] query 4->10: success=True (Solve_Succeeded, 143 it)  median total 6.679 s  (last: init 2.816 s, solve 0.632 s)  path 0.839 (RRT* 1.278)  clearance 0.043 m  goal err 0.000 m
[demo] query 5->11: success=True (Solve_Succeeded, 135 it)  median total 4.971 s  (last: init 3.017 s, solve 0.605 s)  path 0.824 (RRT* 1.016)  clearance 0.006 m  goal err 0.000 m
[demo] success                    6/6               -
[demo] initial guess time [s]     4.687             0.55 (Table II)
[demo] solve time [s]             0.528             0.83 (Table II)
[demo] total time, median [s]     5.604             0.78 (Table III/VI)
[demo] path length (-)            0.835             0.88 (Table III/VI)
[demo] min clearance [m]          0.010 (min -0.021)  0.27 (IROS Table III)
[demo] check FAIL mean total time 5.604 s <= 2.34 s
[demo] check FAIL min clearance -0.021 m > 0.0
[demo] RESULT: FAIL (1g, cuda, 6/6 solved, total 5.60 s vs 0.78 s, path 0.83 vs 0.88)
```

All runs (means over the 6 queries; "solve" and "init" are those of the last timed call):

| Run | Robot | Device | Success | Init guess (s) | Solve (s) | Total, median (s) | Path length (-) | Mean / min clearance (m) | Demo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper (Tables II/III; journal IV/VI) | ANYmal, M=3 | RTX 2070 Max-Q, MA27 | – | 0.55 | 0.83 | 0.78 | 0.88 | 0.27 | – |
| 1 | 1 Gaussian (demo) | RTX 3090 | 6/6 | 4.821 | 0.561 | 5.517 | 0.835 | 0.010 / −0.021 | FAIL (then exit 139) |
| 3 | 1 Gaussian (demo) | RTX 3090 | 6/6 | 4.687 | 0.528 | 5.604 | 0.835 | 0.010 / −0.021 | FAIL |
| 2 | 3 Gaussians (mine) | RTX 3090 | 6/6 | 6.156 | 0.991 | 6.775 | 0.835 | −0.014 / −0.035 | FAIL |
| 4 | 1 Gaussian (demo) | CPU, 3 cores | 6/6 | 3.651 | 40.659 | 44.310 (median of 1) | 0.843 | 0.009 / −0.015 | FAIL |
| 5 (deviation) | 1 Gaussian + x/y limits | RTX 3090 | 6/6 | 2.583 | 0.885 | 2.587 | 0.826 | 0.016 / −0.005 | FAIL |

The GPU stayed below 50 °C (35 °C before the first run, 48 °C at most after a run).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/leggedrobotics__foci.git
cd leggedrobotics__foci
docker build -f docker/Dockerfile.demo -t osrr/leggedrobotics__foci:demo .
# GPU (NVIDIA Container Toolkit): authors' demo robot, then the 3-Gaussian robot
docker run --rm --gpus all --cpus=3 osrr/leggedrobotics__foci:demo
docker run --rm --gpus all --cpus=3 -e FOCI_ROBOT=3g osrr/leggedrobotics__foci:demo
# deviation: bound RRT* sampling to the scene
docker run --rm --gpus all --cpus=3 -e FOCI_XY_LIMITS=1 osrr/leggedrobotics__foci:demo
# CPU only (about 5 min)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e FOCI_DEVICE=cpu -e FOCI_REPEATS=1 osrr/leggedrobotics__foci:demo
# keep the per-query CSV
docker run --rm --gpus all --cpus=3 -e FOCI_OUT_DIR=/out -v <outdir>:/out osrr/leggedrobotics__foci:demo
```

## Limitations / notes

- **IPOPT linear solver:** MUMPS instead of the paper's MA27 (HSL licence). The solve times are nevertheless at or
  below the paper's, on a faster GPU (RTX 3090 vs 2070 Max-Q). Does MA27 change the convergence path? Not tested.
- **Initial guess:** the code ships OMPL RRT* (budget 10 s, stall detection), while the IROS paper's Table II uses
  A* (0.55 s); A* is not in the repository. The authors' Stonehenge demo gives the mobile robot no x/y limits, so
  RRT* samples ±50 m and returns approximate paths. Total time is therefore dominated by the initialiser. Run 5
  shows that bounding the sampling roughly halves the total, but it still does not reach 0.78 s.
- **RRT* is time-budgeted:** its result depends on CPU speed and load. GPU runs 1 and 3 gave identical
  trajectories, but the CPU run (and the probe) gave different RRT* paths for the same seed.
- **Robot model:** the demo robot is one Gaussian (σ = 0.1 m), while the paper's Stonehenge numbers use a
  3-Gaussian ANYmal whose geometry is not released. My 3-Gaussian variant (±0.35 m, σ = 0.1 m) is a stand-in.
- **Queries:** the paper's Fig. 9 start/goal pairs are not released. I used the 6 crossings of `demos/stonehenge.py`
  (×20 scene scaling from the demo). The paper's scale and pairs may differ, which affects clearance and path length.
- **Clearance metric:** the repo's `minimum_robot_environment_distance` (1σ surface, opacity > 0.5, robot extent not
  subtracted), which its docstring says replicates the paper eval. I could not validate it against an authors'
  Stonehenge output, because `docs/results.csv` has no Stonehenge rows and its other scenes are not distributed.
  Is the paper's 0.27 m measured the same way? Not confirmed.
- **Not run:** the Bonsai, Coffee Table, Forest and Barrel/Rock experiments (Polycam scenes not distributed), the
  CHOMP/STOMP baselines, and the Splat-Nav and RRT* baselines of Table VI.
- `os._exit` in the demo script only skips interpreter finalisers after all output is written. The underlying
  double free at shutdown (CasADi callback and Warp array teardown) is not investigated further.

## Reviewer note (2026-12-19)
Checked against the run logs and the paper (IROS Table II: Stonehenge initial guess 0.55 s; Table III, Ours: total 0.78 s, path 0.88, safety 0.27 m).

- **Result lines:** all runs print `[demo] RESULT: FAIL` with 6/6 solved (e.g. run 1: total 5.52 s vs 0.78 s, path 0.83 vs 0.88).
- **Why partial:** the optimiser's solve time (0.53-0.99 s vs 0.83 s) and path length match the paper. The total time is dominated by the shipped RRT* initial guess, whereas the paper used A*, which is not released. Clearance is negative on some queries (vs 0.27 m in the paper). The robot geometry, the queries and the licensed MA27 solver are stand-ins or unavailable.
- **Criterion:** fixed before the runs and kept.
- **Run 5:** x/y sampling bounds are a deviation and are not used for the result.
