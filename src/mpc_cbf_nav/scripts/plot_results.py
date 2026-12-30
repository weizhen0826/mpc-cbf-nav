#!/usr/bin/env python3
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon


def default_results_dir():
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(pkg_dir, "results")


def make_label(d):
    mode = str(d["mode"])
    gamma = float(d["gamma"])
    N = int(d["horizon_N"])
    if mode == "dist":
        return f"Method A (dist), N={N}"
    return f"Method B (CBF), g={gamma:g}, N={N}"


def draw_shapes(ax, d):
    """不規則場景：淺色為 MPC 的安全區聯集，實色為真實形狀。"""
    for i, (ox, oy, _r, d_safe) in enumerate(d["obstacles"]):
        ax.add_patch(Circle((ox, oy), d_safe, facecolor="#fdecc8", edgecolor="none", zorder=0.5, label="d_safe (MPC circles)" if i == 0 else None))
    for i, (x, y, yaw, lx, ly) in enumerate(d["shapes"]):
        lbl, kw = "Obstacle (true shape)" if i == 0 else None, dict(facecolor="#d94033", edgecolor="#7f1d1d", zorder=1.5)
        if lx < 0:
            ax.add_patch(Circle((x, y), ly, label=lbl, **kw))
        else:
            c, s = np.cos(yaw), np.sin(yaw)
            ax.add_patch(Polygon([(x + c * u - s * v, y + s * u + c * v) for u, v in
                                  ((-lx / 2, -ly / 2), (lx / 2, -ly / 2), (lx / 2, ly / 2), (-lx / 2, ly / 2))], label=lbl, **kw))


def draw_obstacles(ax, d):
    if "shapes" in d and len(d["shapes"]):
        draw_shapes(ax, d)
        return
    obs_arr = d["obstacles"]
    for i, (ox, oy, r_obs, d_safe) in enumerate(obs_arr):
        solid = Circle((ox, oy), r_obs, facecolor="#d94033", edgecolor="#7f1d1d", alpha=0.9, label="Obstacle" if i == 0 else None)
        safe = Circle((ox, oy), d_safe, facecolor="none", edgecolor="#f59e0b", linestyle="--", linewidth=1.5, label="d_safe" if i == 0 else None)
        ax.add_patch(safe)
        ax.add_patch(solid)


def print_summary(runs):
    print("\n=== 實驗指標比較 ===")
    header = (
        f"{'檔案名稱':<28} {'場景':<11} {'模式':<6} {'γ':<5} {'N':<4} {'到達':<4} "
        f"{'時間(s)':>7} {'最小淨空(m)':>10} {'表面距(m)':>9} {'RMSE偏移(m)':>11} {'平均/最大求解(ms)':>17} {'最大slack':>10}"
    )
    print(header)
    print("-" * len(header))
    for path, d in runs:
        name = os.path.basename(path)
        world = str(d["world"])
        mode = str(d["mode"])
        gamma = "-" if mode == "dist" else f"{float(d['gamma']):g}"
        N = int(d["horizon_N"])
        arrived = "Y" if bool(d["arrived"]) else "N"
        t_end = float(d["sim_time"][-1])
        min_clr = float(np.min(d["min_clearance"]))
        min_surf = float(np.min(d["min_surface_dist"]))
        rmse_cte = float(np.sqrt(np.mean(d["cross_track_err"] ** 2)))
        avg_ms = float(np.mean(d["solve_time_ms"]))
        max_ms = float(np.max(d["solve_time_ms"]))
        max_slack = float(np.nanmax(d["max_slack"]))
        print(
            f"{name:<28} {world:<11} {mode:<6} {gamma:<5} {N:<4} {arrived:<4} "
            f"{t_end:>7.2f} {min_clr:>10.3f} {min_surf:>9.3f} {rmse_cte:>11.3f} "
            f"{avg_ms:>7.2f} / {max_ms:<7.2f} {max_slack:>10.4f}"
        )
    print()


def plot_world_comparisons(world, world_runs, out_dir, show):
    # 1. 2D 俯視軌跡疊圖
    fig_traj, ax = plt.subplots(figsize=(9, 4.8))
    d0 = world_runs[0][1]
    start = d0["start"]
    goal = d0["goal"]
    draw_obstacles(ax, d0)
    ax.plot([start[0], goal[0]], [start[1], goal[1]], "k:", linewidth=1.2, label="Nominal line")
    ax.plot(start[0], start[1], "ko", markersize=7, label="Start")
    ax.plot(goal[0], goal[1], "g*", markersize=13, label="Goal")

    for _path, d in world_runs:
        ax.plot(d["x"], d["y"], linewidth=2.0, label=make_label(d))

    ax.set_title(f"2D Trajectories Comparison ({world})")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig_traj.tight_layout()
    traj_out = os.path.join(out_dir, f"comparison_traj_{world}.png")
    fig_traj.savefig(traj_out, dpi=150)
    print(f"已輸出軌跡比較圖: {traj_out}")

    # 2. 四項時序指標比較圖
    fig_m, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ax_h, ax_v, ax_w, ax_s = axes.flat

    for _path, d in world_runs:
        t = d["sim_time"]
        lbl = make_label(d)
        ax_h.plot(t, d["min_h"], linewidth=1.6, label=lbl)
        ax_v.plot(t, d["v"], linewidth=1.6, label=lbl)
        ax_w.plot(t, d["omega"], linewidth=1.6, label=lbl)
        ax_s.plot(t, d["solve_time_ms"], linewidth=1.4, label=lbl)

    ax_h.axhline(0.0, color="k", linestyle="--", linewidth=1.0, label="h(x)=0")
    ax_h.set_title("Min Safety Function h(x)")
    ax_h.set_xlabel("Time [s]")
    ax_h.set_ylabel("min h(x) [m^2]")
    ax_h.grid(True, alpha=0.35)
    ax_h.legend(fontsize=7)

    ax_v.set_title("Linear Velocity v(t)")
    ax_v.set_xlabel("Time [s]")
    ax_v.set_ylabel("v [m/s]")
    ax_v.grid(True, alpha=0.35)

    ax_w.set_title("Angular Velocity omega(t)")
    ax_w.set_xlabel("Time [s]")
    ax_w.set_ylabel("omega [rad/s]")
    ax_w.grid(True, alpha=0.35)

    ax_s.set_title("MPC Solve Time")
    ax_s.set_xlabel("Time [s]")
    ax_s.set_ylabel("Solve time [ms]")
    ax_s.grid(True, alpha=0.35)

    fig_m.suptitle(f"Metrics Over Time ({world})", fontsize=13)
    fig_m.tight_layout()
    metrics_out = os.path.join(out_dir, f"comparison_metrics_{world}.png")
    fig_m.savefig(metrics_out, dpi=150)
    print(f"已輸出時序指標圖: {metrics_out}")

    if show:
        plt.show()
    else:
        plt.close(fig_traj)
        plt.close(fig_m)


def animate_run(path, d, save_gif, show):
    x = d["x"]
    y = d["y"]
    theta = d["theta"]
    t = d["sim_time"]
    pred_x = d["pred_x"]
    pred_y = d["pred_y"]
    start = d["start"]
    goal = d["goal"]
    Ts = float(d["Ts"])
    robot_r = 0.11

    fig, ax = plt.subplots(figsize=(9, 4.8))
    draw_obstacles(ax, d)
    ax.plot([start[0], goal[0]], [start[1], goal[1]], "k:", linewidth=1.2, label="Nominal line")
    ax.plot(start[0], start[1], "ko", markersize=6)
    ax.plot(goal[0], goal[1], "g*", markersize=12, label="Goal")

    (trail_line,) = ax.plot([], [], "b-", linewidth=2.0, label="Actual trajectory")
    (pred_line,) = ax.plot([], [], "r--", linewidth=2.0, label="MPC predicted path")
    (heading_line,) = ax.plot([], [], "k-", linewidth=2.0)
    robot_patch = Circle((x[0], y[0]), robot_r, facecolor="#2563eb", edgecolor="k", alpha=0.85, zorder=5)
    ax.add_patch(robot_patch)
    info_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=9,
                        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    pad = 0.6
    xs = [start[0], goal[0]] + list(d["obstacles"][:, 0]) if len(d["obstacles"]) else [start[0], goal[0]]
    ys = [start[1], goal[1]] + list(d["obstacles"][:, 1]) if len(d["obstacles"]) else [start[1], goal[1]]
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - 1.1, max(ys) + 1.1)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_title(f"{str(d['world'])} | {make_label(d)}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="lower right", fontsize=8)

    def update(frame):
        trail_line.set_data(x[: frame + 1], y[: frame + 1])
        pred_line.set_data(pred_x[frame], pred_y[frame])
        robot_patch.center = (x[frame], y[frame])
        hx = x[frame] + robot_r * 1.6 * np.cos(theta[frame])
        hy = y[frame] + robot_r * 1.6 * np.sin(theta[frame])
        heading_line.set_data([x[frame], hx], [y[frame], hy])
        info_text.set_text(
            f"t = {t[frame]:.2f} s\n"
            f"v = {d['v'][frame]:.2f} m/s, w = {d['omega'][frame]:.2f} rad/s\n"
            f"min h = {d['min_h'][frame]:.3f} m^2\n"
            f"solve = {d['solve_time_ms'][frame]:.1f} ms"
        )
        return trail_line, pred_line, heading_line, robot_patch, info_text

    interval_ms = max(20, int(Ts * 1000))
    anim = FuncAnimation(fig, update, frames=len(t), interval=interval_ms, blit=False)

    if save_gif:
        gif_path = os.path.splitext(path)[0] + ".gif"
        try:
            fps = max(1, int(round(1.0 / Ts)))
            anim.save(gif_path, writer="pillow", fps=fps)
            print(f"已輸出動畫 GIF: {gif_path}")
        except Exception as exc:
            print(f"輸出 GIF 失敗（請確認已安裝 pillow: pip3 install pillow）: {exc}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze and plot MPC-CBF ROS/Gazebo logs.")
    parser.add_argument("--dir", default=default_results_dir(), help="Results directory containing .npz files")
    parser.add_argument("--world", default="", help="Filter by world name (single_obs / multi_obs)")
    parser.add_argument("--animate", default="", help="Animate a run by filename substring or 'latest'")
    parser.add_argument("--save-gif", action="store_true", help="Save animation as .gif")
    parser.add_argument("--no-show", action="store_true", help="Save images without opening windows")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.npz")))
    if not files:
        print(f"在 {args.dir} 找不到任何 .npz 實驗紀錄，請先執行 roslaunch mpc_cbf_nav sim.launch。")
        return

    runs = []
    for f in files:
        d = np.load(f, allow_pickle=False)
        if args.world and str(d["world"]) != args.world:
            continue
        runs.append((f, d))

    if not runs:
        print(f"找不到符合 world={args.world} 的紀錄。")
        return

    print_summary(runs)

    by_world = {}
    for item in runs:
        w = str(item[1]["world"])
        by_world.setdefault(w, []).append(item)

    if args.animate:
        target = None
        if args.animate == "latest":
            target = max(runs, key=lambda x: os.path.getmtime(x[0]))
        else:
            for item in runs:
                if args.animate in os.path.basename(item[0]):
                    target = item
                    break
        if target is None:
            print(f"找不到符合 --animate {args.animate} 的紀錄。")
            return
        animate_run(target[0], target[1], save_gif=args.save_gif, show=not args.no_show)
    else:
        for world, world_runs in by_world.items():
            plot_world_comparisons(world, world_runs, args.dir, show=not args.no_show)


if __name__ == "__main__":
    main()
