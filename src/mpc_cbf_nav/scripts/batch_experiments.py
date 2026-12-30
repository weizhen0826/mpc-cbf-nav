#!/usr/bin/env python3
"""有無 CBF 的離線批次實驗（運動學模擬，不需 roscore / Gazebo）。

沿用 mpc_cbf_node.py 的同一個 MPC 求解器與 params.yaml 的權重。
  gamma   : γ 掃描（large_obs），另含 dist 與「完全不避障」對照
  horizon : 預測步數 N 掃描（large_obs）
  random  : 隨機場景，兩種方法跑相同場景
  noise   : 定位雜訊（multi_obs），控制器看到量測值，指標以真實位置計算
  shape   : 不規則障礙物，單一外接圓 vs 多個小圓（10 個不同起始位姿）
  --scene corridor_irregular 可把 gamma / horizon / noise 換到不規則場景
用法: python3 batch_experiments.py [--only gamma noise] [--jobs 10] [--plot-only]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import csv
import math
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rospy
import yaml

import obstacle_shapes
from mpc_cbf_node import MpcCbfNode

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PKG, "config", "params.yaml")) as _f:
    CFG = yaml.safe_load(_f)
rospy.logwarn_throttle = lambda *a, **k: None  # 離線執行沒有 ROS 時鐘；失敗次數改記在 solver_fail

TOL = 1e-3            # 越界判定容差 [m]，排除求解器數值誤差
HEADING_PER_M = 1.0   # 航向雜訊 [rad] = 此係數 * 位置雜訊 [m]（1 cm 約對應 0.57 度）
CBF_GAMMA = 0.05      # 與 compare.launch 預設一致
FIELDS = ["exp", "method", "gamma", "N", "sigma", "scene", "seed", "reached", "time_s", "min_clearance",
          "min_surface", "violated", "collided", "violation_ratio", "omega_step_rms", "omega_max",
          "path_length", "solve_mean_ms", "solve_p95_ms", "max_slack", "solver_fail"]


def make_controller(method, gamma, N, goal, obstacles, extra_margin, max_active=0):
    c = object.__new__(MpcCbfNode)  # 略過 ROS 初始化，只用求解器
    for k in ("Ts", "v_min", "v_max", "omega_max", "robot_radius"):
        setattr(c, k, float(CFG[k]))
    for k, v in CFG["weights"].items():
        setattr(c, "w_" + k, float(v))
    c.N, c.gamma, c.max_active = N, gamma, max_active
    c.mode = "cbf" if method == "cbf" else "dist"
    c.goal = np.array(goal, float)
    d = c.robot_radius + CFG["safety_margin"] + extra_margin
    c.obstacles = [] if method == "none" else [(x, y, r, r + d) for x, y, r in obstacles]
    c.u_prev, c.last_X, c.last_U = np.zeros(2), None, None
    c._build_mpc_solver()
    return c


def simulate(job):
    """跑一次閉迴路模擬，回傳 (指標列, 軌跡)。"""
    method, N, sigma, seed = job["method"], job.get("N", 20), job.get("sigma", 0.0), job.get("seed", 0)
    gamma, obs = job.get("gamma", CBF_GAMMA), job["obstacles"]
    c = make_controller(method, gamma, N, job["goal"], obs, job.get("extra_margin", 0.0),
                        job.get("max_active", 0))
    rng = np.random.RandomState(seed)  # 同 seed 時各方法遇到相同的雜訊序列
    o = np.array(obs, float)
    base = c.robot_radius + CFG["safety_margin"]
    x, traj, om, ms, slack, fail, reached = np.array(job["start"], float), [], [], [], [], 0, False
    steps = int(job["t_max"] / c.Ts)
    for _ in range(steps + 1):
        traj.append(x.copy())
        if math.hypot(x[0] - c.goal[0], x[1] - c.goal[1]) <= CFG["goal_tol"]:
            reached = True
            break
        meas = x + rng.randn(3) * sigma * np.array([1.0, 1.0, HEADING_PER_M])
        v, w, _, t, s, ok = c._solve_mpc(meas)
        c.u_prev = np.array([v, w])
        om.append(w); ms.append(t); slack.append(s); fail += not ok
        x = x + c.Ts * np.array([v * math.cos(x[2]), v * math.sin(x[2]), w])
    P = np.array(traj)
    surf = (np.hypot(P[:, None, 0] - o[:, 0], P[:, None, 1] - o[:, 1]) - o[:, 2] - c.robot_radius).min(axis=1)
    if job.get("shapes") is not None:  # 不規則場景：以真實形狀評分
        surf = obstacle_shapes.surface_distance(P[:, 0], P[:, 1], job["shapes"]) - c.robot_radius
    clr = surf - (base - c.robot_radius)
    ms = np.array(ms[1:])  # 首次求解含初始化，不計
    row = dict(exp=job["exp"], method=job.get("label", method), gamma=gamma if method == "cbf" else "",
               N=N, sigma=sigma, scene=job["scene"], seed=seed, reached=int(reached),
               time_s=(len(P) - 1) * c.Ts, min_clearance=clr.min(), min_surface=surf.min(),
               violated=int(clr.min() < -TOL), collided=int(surf.min() < 0),
               violation_ratio=float((clr < -TOL).mean()), omega_step_rms=float(np.sqrt(np.mean(np.diff(om) ** 2))),
               omega_max=float(np.abs(om).max()), path_length=float(np.hypot(*np.diff(P[:, :2], axis=0).T).sum()),
               solve_mean_ms=float(ms.mean()), solve_p95_ms=float(np.percentile(ms, 95)),
               max_slack=float(np.nanmax(slack)) if not np.all(np.isnan(slack)) else float("nan"), solver_fail=fail)
    return row, P


def scenario(name, approx="multi"):
    s = CFG["scenarios"][name]
    if "objects" in s:
        return dict(scene=name, start=s["start"], goal=s["goal"], obstacles=obstacle_shapes.to_circles(s["objects"], approx),
                    shapes=obstacle_shapes.shapes_array(s["objects"]), max_active=12, t_max=90.0)
    return dict(scene=name, start=s["start"], goal=s["goal"], obstacles=s["obstacles"], t_max=90.0)


def random_scene(i):
    """隨機場景；只檢查幾何條件（通道夠寬、直線被擋住），不看任何方法的結果。"""
    rng = np.random.RandomState(1000 + i)
    d = CFG["robot_radius"] + CFG["safety_margin"]
    while True:
        obs = []
        for _ in range(400):
            q = (rng.uniform(1.0, 5.0), rng.uniform(-1.2, 1.2), rng.uniform(0.2, 0.4))
            ends_ok = min(math.hypot(q[0], q[1]), math.hypot(q[0] - 6.0, q[1])) > q[2] + d + 0.3
            if ends_ok and all(math.hypot(q[0] - p[0], q[1] - p[1]) > q[2] + p[2] + 2 * d + 0.1 for p in obs):
                obs.append(q)
            if len(obs) == 5:
                break
        if len(obs) == 5 and any(abs(p[1]) < p[2] + d for p in obs):
            return dict(scene="rand%02d" % i, start=[0, 0, 0], goal=[6.0, 0, 0],
                        obstacles=[[round(float(v), 3) for v in p] for p in obs], t_max=60.0)


def build_jobs(exp, trials, scenes, scene=""):
    if exp == "shape":
        rng, jobs = np.random.RandomState(7), []
        for k in range(10):
            start = [0.0, 0.0, 0.0] if k == 0 else [0.0, float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3))]
            jobs += [dict(scenario("corridor_irregular", a), exp=exp, method=m, label="%s-%s" % (m, a), start=start, seed=k)
                     for m in ("cbf", "dist") for a in ("single", "multi")]
        return jobs
    L = scenario(scene or "large_obs")
    if exp == "gamma":
        return ([dict(L, exp=exp, method="cbf", gamma=g) for g in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)]
                + [dict(L, exp=exp, method=m) for m in ("dist", "none")])
    if exp == "horizon":
        return [dict(L, exp=exp, method=m, N=n) for n in (40, 30, 20, 10) for m in ("cbf", "dist")]
    if exp == "random":
        return [dict(random_scene(i), exp=exp, method=m) for i in range(scenes) for m in ("cbf", "dist")]
    M = scenario(scene or "multi_obs")
    # 對照組：無 CBF 但加大安全裕度，加大量 = 無雜訊時 CBF 的最小淨空
    extra = max(0.0, simulate(dict(M, exp=exp, method="cbf"))[0]["min_clearance"])
    print("noise: 加大裕度對照組 extra_margin = %.4f m" % extra)
    methods = [dict(method="cbf"), dict(method="dist"), dict(method="dist", label="dist+margin", extra_margin=extra)]
    return [dict(M, exp=exp, sigma=s, seed=k, **m) for s in (0.0, 0.01, 0.02, 0.03, 0.05)
            for k in range(1 if s == 0 else trials) for m in methods]


# ---------- 圖表 ----------
COLOR = {"cbf": "#257de0", "dist": "#f47230", "dist+margin": "#00b894"}
NAME = {"cbf": "CBF", "dist": "No CBF (distance)", "dist+margin": "No CBF + larger margin"}
MARK = {"cbf": "o", "dist": "s", "dist+margin": "^"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 11})


def line(ax, x, y, m, **k):
    ax.plot(x, y, color=COLOR[m], marker=MARK[m], ms=8, lw=2, mec="white", mew=1.5, label=NAME[m], **k)


def finish(fig, axes, out, name, title, ncol=3):
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=12, y=0.985)
    fig.legend(h, l, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.945))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


def sel(rows, **k):
    return [r for r in rows if all(r[a] == b for a, b in k.items())]


def col(rows, key, scale=1.0):
    return np.array([float(r[key]) for r in rows]) * scale


def plot_gamma(rows, out):
    c, d = sorted(sel(rows, method="cbf"), key=lambda r: float(r["gamma"])), sel(rows, method="dist")[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, key, sc, t in zip(axes, ("min_clearance", "omega_step_rms", "time_s"), (100, 1, 1),
                              ("Min clearance to d_safe [cm]", "RMS change of omega per step [rad/s]", "Time to goal [s]")):
        line(ax, col(c, "gamma"), col(c, key, sc), "cbf")
        ax.axhline(float(d[key]) * sc, color=INK2, lw=1.5, ls=(0, (6, 4)), label="No CBF (distance)")
        ax.set_xscale("log"); ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1]); ax.minorticks_off()
        ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
        ax.set_title(t); ax.set_xlabel("gamma (smaller = more conservative)")
    finish(fig, axes, out, "fig_gamma.png", "Effect of gamma (%s, N=20)" % rows[0]["scene"])


def plot_horizon(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, key, sc, t in zip(axes, ("min_clearance", "omega_step_rms", "solve_mean_ms"), (100, 1, 1),
                              ("Min clearance to d_safe [cm]", "RMS change of omega per step [rad/s]", "Mean solve time [ms]")):
        for m in ("cbf", "dist"):
            r = sorted(sel(rows, method=m), key=lambda q: int(q["N"]))
            line(ax, col(r, "N"), col(r, key, sc), m)
            for q in r:
                if not int(q["reached"]):  # 未到達的點不能只看指標數值
                    ax.plot(int(q["N"]), float(q[key]) * sc, ls="none", marker=MARK[m], ms=9, mfc="white",
                            mec=COLOR[m], mew=2, zorder=5, label="Hollow: never reached goal")
        ax.set_xticks([10, 20, 30, 40]); ax.set_title(t); ax.set_xlabel("Prediction horizon N (0.1 s per step)")
    finish(fig, axes, out, "fig_horizon.png", "Effect of prediction horizon (%s, gamma=%g)" % (rows[0]["scene"], CBF_GAMMA))


def plot_random(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    a, b = (sorted(sel(rows, method=m), key=lambda r: r["scene"]) for m in ("cbf", "dist"))
    for ax, key, sc, t in zip(axes, ("min_clearance", "omega_step_rms", "time_s"), (100, 1, 1),
                              ("Min clearance to d_safe [cm]", "RMS change of omega per step [rad/s]", "Run time [s] (60 = timeout)")):
        ya, yb = col(a, key, sc), col(b, key, sc)
        ax.plot([np.zeros(len(ya)), np.ones(len(yb))], [ya, yb], color="#cccccc", lw=1, zorder=1)
        for i, (y, m) in enumerate(((ya, "cbf"), (yb, "dist"))):
            ax.scatter(np.full(len(y), i), y, s=60, color=COLOR[m], marker=MARK[m], edgecolor="white", linewidth=1, zorder=3, label=NAME[m])
            ax.plot([i - 0.16, i + 0.16], [np.median(y)] * 2, color=INK, lw=2, zorder=4, label="Median" if i else None)
        ax.set_xlim(-0.5, 1.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["CBF", "No CBF"]); ax.set_title(t)
    finish(fig, axes, out, "fig_random.png", "%d random scenes, one line per scene (gamma=%g, N=20)" % (len(a), CBF_GAMMA))


def plot_noise(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    sig = sorted({float(r["sigma"]) for r in rows})
    for j, m in enumerate(("cbf", "dist", "dist+margin")):
        g = [[r for r in rows if r["method"] == m and float(r["sigma"]) == s] for s in sig]
        xs = np.array(sig) * 100 + (j - 1) * 0.07
        line(axes[0], xs, [100 * col(q, "violated").mean() for q in g], m)
        for ax, key, sc in ((axes[1], "min_clearance", 100), (axes[2], "omega_step_rms", 1)):
            line(ax, xs, [col(q, key, sc).mean() for q in g], m)
            ax.errorbar(xs, [col(q, key, sc).mean() for q in g], [col(q, key, sc).std() for q in g], fmt="none", ecolor=COLOR[m], elinewidth=1.5)
    axes[1].axhline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
    axes[0].set_ylim(-4, 104)
    n = max(len(sel(rows, method="cbf", sigma=s)) for s in {r["sigma"] for r in rows})
    for ax, t in zip(axes, ("Runs crossing d_safe [%]", "Min clearance to d_safe [cm], mean +/- SD", "RMS change of omega per step [rad/s]")):
        ax.set_title(t); ax.set_xlabel("Position noise sigma [cm]")
    finish(fig, axes, out, "fig_noise.png", "Localization noise (%s, %d runs per point, gamma=%g)" % (rows[0]["scene"], n, CBF_GAMMA))


def plot_shape(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, key, sc, t in zip(axes, ("path_length", "min_clearance", "solve_mean_ms"), (1, 100, 1),
                              ("Path length [m] (reached runs only)", "Min clearance (true shape) [cm]", "Mean solve time [ms]")):
        for j, m in enumerate(("cbf", "dist")):
            a, b = (sorted(sel(rows, method="%s-%s" % (m, q)), key=lambda r: int(r["seed"])) for q in ("single", "multi"))
            if key == "path_length":  # 沒走到終點的路徑長度沒有比較意義
                keep = [i for i in range(len(a)) if int(a[i]["reached"]) and int(b[i]["reached"])]
                a, b = [a[i] for i in keep], [b[i] for i in keep]
            ya, yb, x0 = col(a, key, sc), col(b, key, sc), 2.5 * j
            ax.plot([np.full(len(ya), x0), np.full(len(yb), x0 + 1)], [ya, yb], color="#cccccc", lw=1, zorder=1)
            for i, (y, q) in enumerate(((ya, a), (yb, b))):
                ok = np.array([int(r["reached"]) for r in q], bool)
                ax.scatter(np.full(ok.sum(), x0 + i), y[ok], s=60, color=COLOR[m], marker=MARK[m], edgecolor="white", linewidth=1, zorder=3, label=None if i else NAME[m])
                if (~ok).any():
                    ax.scatter(np.full((~ok).sum(), x0 + i), y[~ok], s=60, facecolor="white", edgecolor=COLOR[m], linewidth=2, marker=MARK[m], zorder=3)
                ax.plot([x0 + i - 0.2, x0 + i + 0.2], [np.median(y)] * 2, color=INK, lw=2, zorder=4, label="Median" if i and j else None)
        ax.set_xlim(-0.6, 4.1); ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(["1 circle", "small\ncircles"] * 2); ax.set_title(t)
    finish(fig, axes, out, "fig_shape.png", "Obstacle model: one enclosing circle vs. small circles (10 start poses; hollow = never reached goal)")


PLOTS = dict(shape=plot_shape, gamma=plot_gamma, horizon=plot_horizon, random=plot_random, noise=plot_noise)


def summarize(exp, rows):
    print("\n=== %s ===" % exp)
    print("%-12s %5s %3s %6s %4s %7s %7s %7s %9s %8s %8s %8s" % ("method", "gamma", "N", "sigma", "runs", "reach%", "viol%", "coll%", "clr(cm)", "dw_rms", "time(s)", "ms"))
    key = lambda r: (r["method"], r["gamma"], r["N"], r["sigma"])
    for k in sorted({key(r) for r in rows}, key=str):
        q = [r for r in rows if key(r) == k]
        p = lambda f: 100 * col(q, f).mean()
        print("%-12s %5s %3s %6s %4d %7.0f %7.0f %7.0f %9.2f %8.3f %8.1f %8.1f" % (
            *k, len(q), p("reached"), p("violated"), p("collided"), p("min_clearance"),
            col(q, "omega_step_rms").mean(), col(q, "time_s").mean(), col(q, "solve_mean_ms").mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(PLOTS), default=["gamma", "horizon", "random", "noise", "shape"])
    ap.add_argument("--jobs", type=int, default=10, help="平行程序數（horizon 固定最多 4，避免影響求解時間量測）")
    ap.add_argument("--trials", type=int, default=20, help="每個雜訊等級的重複次數")
    ap.add_argument("--scenes", type=int, default=30, help="隨機場景數")
    ap.add_argument("--scene", default="", choices=["", "large_obs", "corridor_irregular"], help="gamma / horizon / noise 使用的場景")
    ap.add_argument("--out", default="", help="預設 results/batch；--scene corridor_irregular 時為 results/batch_irregular")
    ap.add_argument("--plot-only", action="store_true", help="只用既有 CSV 重新出圖")
    a = ap.parse_args()
    a.out = a.out or os.path.join(PKG, "results", "batch_irregular" if a.scene == "corridor_irregular" else "batch")
    os.makedirs(a.out, exist_ok=True)
    for exp in a.only:
        path = os.path.join(a.out, exp + ".csv")
        if not a.plot_only:
            t0, jobs = time.time(), build_jobs(exp, a.trials, a.scenes, a.scene)
            with Pool(min(a.jobs, 4) if exp == "horizon" else a.jobs) as pool:
                res = pool.map(simulate, jobs, chunksize=1)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(r for r, _ in res)
            np.savez_compressed(os.path.join(a.out, exp + "_traj.npz"), **{
                "%s_g%s_N%d_s%g_%s_%d" % (r["method"], r["gamma"], r["N"], r["sigma"], r["scene"], r["seed"]): P for r, P in res})
            print("%s: %d 次模擬，%.0f 秒" % (exp, len(jobs), time.time() - t0), flush=True)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        summarize(exp, rows)
        PLOTS[exp](rows, a.out)


if __name__ == "__main__":
    main()
