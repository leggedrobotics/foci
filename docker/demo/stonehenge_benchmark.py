"""Headless FOCI benchmark on the authors' Stonehenge Gaussian splat.

Replays the start/goal queries of demos/stonehenge.py (12 points on a circle
around the stones, 6 crossings i -> i + 6) with the authors' planner settings,
but without the viser visualiser. For each query, the planner is run once as an
untimed warm-up and then 3 more times; the reported time is the median of the
timed runs (src/benchmark/utils.py median_solve_time, the paper's protocol).

Metrics, computed with the repository's own helpers (src/benchmark/utils.py):
  * success      IPOPT return status of the last timed run
  * total time   median wall time of planner.plan() (initial guess + solve)
  * path length  task-space length / XY diagonal of the scene (paper's "Path Length (-)")
  * clearance    minimum distance robot centre -> 1-sigma obstacle surface,
                 opacity > 0.5 splats only (paper eval's settings)

Prints one line "[demo] RESULT: PASS|FAIL" against the criterion fixed before the
first run (see the replication log) and exits 0|1.

Environment variables:
  FOCI_SPLAT          path of stonehenge.ply (Git LFS file, not the pointer)
  FOCI_DEVICE         Warp device for the collision functor: cuda (default) or cpu
  FOCI_ROBOT          1g = the demo's single-Gaussian robot (default),
                      3g = 3 Gaussians along the body axis (paper: M = 3)
  FOCI_XY_LIMITS      0 = no x/y limits, as in demos/stonehenge.py (default);
                      1 = x, y in +-1.1 x query radius (RRT* samples the scene only)
  FOCI_REPEATS        timed runs per query after the warm-up (default 3)
  FOCI_LINEAR_SOLVER  IPOPT linear solver (default mumps; the paper used ma27)
  FOCI_OUT_DIR        where results.csv is written (default: a new tempfile dir)
"""

import csv
import os
import sys
import tempfile

import numpy as np
import warp as wp

from src.benchmark.utils import (
    median_solve_time,
    minimum_robot_environment_distance,
    scene_size,
    task_path_length,
)
from src.environment.environment import GaussianEnvironment
from src.initialize.rrtstar_initializer import RRTStarInitializer
from src.planning.joints import JointGroups
from src.planning.planner import Planner
from src.robots.mobile import MobileGaussian, MobileRobot
from src.utils.ply import extract_splat_data_2

# Settings copied from demos/stonehenge.py.
SCALE_FACTOR = 20.0
BODY_HEIGHT = 0.5
NUM_POINTS = 12
NUM_PATHS = NUM_POINTS // 2

# Paper values (IROS 2025 Table II / III; journal Tables IV and VI), Stonehenge, ANYmal, M = 3.
PAPER = {
    "n_gaussians": "138k",
    "init_time_s": 0.55,
    "solve_time_s": 0.83,
    "total_time_s": 0.78,
    "path_length_norm": 0.88,
    "min_safety_dist_m": 0.27,
}

# Pass criterion (fixed before the first run).
CRIT_MIN_SUCCESS = NUM_PATHS          # every query converges
CRIT_PATH_NORM_TOL = 0.15             # |mean path length - 0.88| <= 0.15
CRIT_MAX_MEAN_TIME_S = 3.0 * PAPER["total_time_s"]  # mean total time <= 2.34 s
CRIT_MIN_CLEARANCE_M = 0.0            # no query ends in collision


def make_robot(kind, xy_limits=None):
    cov = np.eye(3) * 0.1**2
    if kind == "1g":
        offsets = [(0.0, 0.0, 0.0)]
    elif kind == "3g":
        # Front / middle / rear Gaussians of a ~1 m long body (replication choice:
        # the paper gives no offsets for its 3-Gaussian ANYmal model).
        offsets = [(0.35, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.35, 0.0, 0.0)]
    else:
        raise ValueError(f"FOCI_ROBOT must be 1g or 3g, got {kind!r}")
    specs = [MobileGaussian(np.array(o, dtype=float), cov) for o in offsets]
    kwargs = {} if xy_limits is None else {"xy_limits": xy_limits}
    return MobileRobot(urdf_path=None, body_center_height=BODY_HEIGHT, gaussian_specs=specs, **kwargs)


def main():
    splat = os.environ.get("FOCI_SPLAT", "data/stonehenge.ply")
    device = os.environ.get("FOCI_DEVICE", "cuda")
    robot_kind = os.environ.get("FOCI_ROBOT", "1g")
    repeats = int(os.environ.get("FOCI_REPEATS", "3"))
    linear_solver = os.environ.get("FOCI_LINEAR_SOLVER", "mumps")
    out_dir = os.environ.get("FOCI_OUT_DIR") or tempfile.mkdtemp(prefix="foci_demo_")
    os.makedirs(out_dir, exist_ok=True)

    with open(splat, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            print(f"[demo] {splat} is a Git LFS pointer, not the splat")
            print("[demo] RESULT: FAIL")
            return 1

    wp.init()
    if device == "cuda" and not wp.is_cuda_available():
        print("[demo] FOCI_DEVICE=cuda but Warp sees no CUDA device; use --gpus all or FOCI_DEVICE=cpu")
        print("[demo] RESULT: FAIL")
        return 1
    wp.set_device("cuda:0" if device == "cuda" else "cpu")
    print(f"[demo] Warp device: {wp.get_device()}  robot: {robot_kind}  "
          f"IPOPT linear solver: {linear_solver}  repeats: 1 warm-up + {repeats}")

    means, covs, _colors, opacities = extract_splat_data_2(splat)
    means = means * SCALE_FACTOR
    covs = covs * SCALE_FACTOR**2
    radius = max(np.linalg.norm(means[:, :2], axis=1)) * 1.02
    diag = scene_size(means)
    print(f"[demo] scene: {len(means)} Gaussians, XY diagonal {diag:.2f} m, query circle radius {radius:.2f} m")

    xy_limits = None
    if os.environ.get("FOCI_XY_LIMITS", "0") == "1":
        half = 1.1 * radius
        xy_limits = [(-half, half), (-half, half)]
    print(f"[demo] x/y limits: {xy_limits if xy_limits is not None else 'none (as in demos/stonehenge.py)'}")
    robot = make_robot(robot_kind, xy_limits)
    joint_groups = JointGroups(
        virtual_indices=[0, 1], virtual_wmax=6.0, virtual_amax=3.5, real_wmax=2.0, real_amax=1.5,
    )
    environment = GaussianEnvironment(obstacle_means=means, obstacle_covariances=covs)
    initializer = RRTStarInitializer(voxel_size=0.1, goal_threshold=0.1, random_seed=10, max_time=None)
    planner = Planner(
        robot=robot,
        environment=environment,
        joint_groups=joint_groups,
        initializer=initializer,
        num_control_points=12,
        num_samples=25,
        weights={"goal": 5.0, "obstacle": 2.0, "jerk": 0.001, "virtual_jerk": 0.001},
        vmax=5.0,
        linear_solver=linear_solver,
    )

    points = [
        (radius * np.cos(i * 2 * np.pi / NUM_POINTS), radius * np.sin(i * 2 * np.pi / NUM_POINTS))
        for i in range(NUM_POINTS)
    ]

    rows = []
    for i in range(NUM_PATHS):
        sx, sy = points[i]
        gx, gy = points[i + NUM_PATHS]
        start = np.array([sx, sy, np.pi / 2])
        goal = np.array([gx, gy, BODY_HEIGHT])

        result, median_total = median_solve_time(
            lambda s=start, g=goal: planner.plan(start=s, goal=g), repeats=repeats
        )
        length = task_path_length(robot, result.trajectory)
        clearance, _ = minimum_robot_environment_distance(
            robot, environment, result.trajectory, opacities=opacities, include_robot_covariance=False
        )
        init_len = task_path_length(robot, result.initial_trajectory)
        goal_err = float(np.linalg.norm(result.trajectory[-1][:2] - goal[:2]))
        row = {
            "query": f"{i}->{i + NUM_PATHS}",
            "success": bool(result.success),
            "return_status": result.solver_stats.get("return_status", "-"),
            "iterations": result.solver_stats.get("iter_count", -1),
            "median_total_s": median_total,
            "last_init_s": result.timings["initializer"],
            "last_solve_s": result.timings["solve"],
            "path_length_m": length,
            "path_length_norm": length / diag,
            "init_path_length_norm": init_len / diag,
            "min_clearance_m": clearance,
            "goal_error_m": goal_err,
        }
        rows.append(row)
        print(
            f"[demo] query {row['query']}: success={row['success']} ({row['return_status']}, "
            f"{row['iterations']} it)  median total {median_total:.3f} s  "
            f"(last: init {row['last_init_s']:.3f} s, solve {row['last_solve_s']:.3f} s)  "
            f"path {row['path_length_norm']:.3f} (RRT* {row['init_path_length_norm']:.3f})  "
            f"clearance {clearance:.3f} m  goal err {goal_err:.3f} m"
        )

    csv_path = os.path.join(out_dir, f"stonehenge_{robot_kind}_{device}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_ok = sum(r["success"] for r in rows)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in
            ("median_total_s", "last_init_s", "last_solve_s", "path_length_norm",
             "init_path_length_norm", "min_clearance_m")}
    min_clear = min(r["min_clearance_m"] for r in rows)

    print("[demo] ---------------- Stonehenge summary ----------------")
    print(f"[demo] metric                     ours (mean of {NUM_PATHS})   paper")
    print(f"[demo] success                    {n_ok}/{NUM_PATHS}               -")
    print(f"[demo] initial guess time [s]     {mean['last_init_s']:.3f}             {PAPER['init_time_s']} (Table II)")
    print(f"[demo] solve time [s]             {mean['last_solve_s']:.3f}             {PAPER['solve_time_s']} (Table II)")
    print(f"[demo] total time, median [s]     {mean['median_total_s']:.3f}             {PAPER['total_time_s']} (Table III/VI)")
    print(f"[demo] path length (-)            {mean['path_length_norm']:.3f}             {PAPER['path_length_norm']} (Table III/VI)")
    print(f"[demo] RRT* init path length (-)  {mean['init_path_length_norm']:.3f}             -")
    print(f"[demo] min clearance [m]          {mean['min_clearance_m']:.3f} (min {min_clear:.3f})  {PAPER['min_safety_dist_m']} (IROS Table III)")
    print(f"[demo] results: {csv_path}")

    checks = {
        f"success {n_ok}/{NUM_PATHS} >= {CRIT_MIN_SUCCESS}": n_ok >= CRIT_MIN_SUCCESS,
        f"|path {mean['path_length_norm']:.3f} - {PAPER['path_length_norm']}| <= {CRIT_PATH_NORM_TOL}":
            abs(mean["path_length_norm"] - PAPER["path_length_norm"]) <= CRIT_PATH_NORM_TOL,
        f"mean total time {mean['median_total_s']:.3f} s <= {CRIT_MAX_MEAN_TIME_S:.2f} s":
            mean["median_total_s"] <= CRIT_MAX_MEAN_TIME_S,
        f"min clearance {min_clear:.3f} m > {CRIT_MIN_CLEARANCE_M}": min_clear > CRIT_MIN_CLEARANCE_M,
    }
    for name, ok in checks.items():
        print(f"[demo] check {'ok  ' if ok else 'FAIL'} {name}")
    passed = all(checks.values())
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'} ({robot_kind}, {device}, {n_ok}/{NUM_PATHS} solved, "
          f"total {mean['median_total_s']:.2f} s vs {PAPER['total_time_s']} s, "
          f"path {mean['path_length_norm']:.2f} vs {PAPER['path_length_norm']})")
    return 0 if passed else 1


if __name__ == "__main__":
    EXIT_CODE = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # The CasADi callbacks holding Warp arrays crash the interpreter during normal
    # shutdown ("free(): invalid pointer", SIGSEGV), which would hide the exit code;
    # skip the finalisers once the results are printed and written.
    os._exit(EXIT_CODE)
