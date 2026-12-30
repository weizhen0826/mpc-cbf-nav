#!/usr/bin/env python3
import csv
import math
import os
import time

import casadi as ca
import numpy as np
import rospy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

import obstacle_shapes


def quat_to_yaw(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def yaw_to_quat_components(yaw):
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


class MpcCbfNode:
    def __init__(self):
        rospy.init_node("mpc_cbf_node", anonymous=False)

        # 讀取參數
        self.Ts = float(rospy.get_param("~Ts", 0.1))
        self.N = int(rospy.get_param("~horizon_N", 20))
        self.mode = str(rospy.get_param("~mode", "cbf")).strip().lower()
        self.gamma = float(rospy.get_param("~gamma", 0.1))

        if self.mode not in ("dist", "cbf"):
            raise ValueError(f"Unsupported mode: {self.mode}. Use 'dist' or 'cbf'.")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}.")

        self.v_min = float(rospy.get_param("~v_min", -0.22))
        self.v_max = float(rospy.get_param("~v_max", 0.22))
        self.omega_max = float(rospy.get_param("~omega_max", 2.84))

        self.robot_radius = float(rospy.get_param("~robot_radius", 0.11))
        self.safety_margin = float(rospy.get_param("~safety_margin", 0.09))
        self.goal_tol = float(rospy.get_param("~goal_tol", 0.08))
        self.max_sim_time = float(rospy.get_param("~max_sim_time", 90.0))

        # 同步起跑（多機比較用）：等所有模型都出現且模擬時間到達 start_time 才開始
        self.start_time = float(rospy.get_param("~start_time", 0.0))
        self.wait_for_models = str(rospy.get_param("~wait_for_models", "")).split()
        self.seen_models = set()

        # 定位雜訊測試：只影響控制器看到的狀態，指標仍以真實狀態計算
        self.pos_noise_std = float(rospy.get_param("~pos_noise_std", 0.0))      # [m]
        self.theta_noise_std = float(rospy.get_param("~theta_noise_std", 0.0))  # [rad]
        self.noise_rng = np.random.RandomState(int(rospy.get_param("~noise_seed", 0)))

        self.frame_id = str(rospy.get_param("~frame_id", "odom"))
        self.state_source = str(rospy.get_param("~state_source", "gazebo")).strip().lower()
        self.robot_model_name = str(rospy.get_param("~robot_model_name", "turtlebot3_burger"))
        self.world_name = str(rospy.get_param("~world_name", "single_obs"))
        self.run_tag = str(rospy.get_param("~run_tag", "")).strip()
        self.output_dir = str(rospy.get_param("~output_dir", os.path.expanduser("~/mpc_results")))

        w_cfg = rospy.get_param("~weights", {})
        self.w_pos = float(w_cfg.get("pos", 10.0))
        self.w_theta = float(w_cfg.get("theta", 0.1))
        self.w_pos_term = float(w_cfg.get("pos_term", 50.0))
        self.w_theta_term = float(w_cfg.get("theta_term", 1.0))
        self.w_v = float(w_cfg.get("v", 1.0))
        self.w_omega = float(w_cfg.get("omega", 0.5))
        self.w_dv = float(w_cfg.get("dv", 2.0))
        self.w_domega = float(w_cfg.get("domega", 1.0))
        self.w_slack_quad = float(w_cfg.get("slack_quad", 1e5))
        self.w_slack_lin = float(w_cfg.get("slack_lin", 1e4))

        scenarios = rospy.get_param("~scenarios", {})
        if self.world_name not in scenarios:
            raise KeyError(f"Scenario '{self.world_name}' not found in params.yaml.")
        sc = scenarios[self.world_name]
        self.start = np.array(sc.get("start", [0.0, 0.0, 0.0]), dtype=float)
        self.goal = np.array(sc.get("goal", [3.0, 0.0, 0.0]), dtype=float)

        # 不規則障礙物：objects 為真實形狀，MPC 使用自動產生的圓；指標以真實形狀計算
        self.approx = str(rospy.get_param("~approx", "multi")).strip().lower()
        self.max_active = int(rospy.get_param("~max_active_obstacles", 12))
        self.shapes = None
        raw_obs = sc.get("obstacles", [])
        if "objects" in sc:
            raw_obs = obstacle_shapes.to_circles(sc["objects"], self.approx)
            self.shapes = obstacle_shapes.shapes_array(sc["objects"])
        self.obstacles = []
        for item in raw_obs:
            ox, oy, r_obs = float(item[0]), float(item[1]), float(item[2])
            d_safe = self.robot_radius + r_obs + self.safety_margin
            self.obstacles.append((ox, oy, r_obs, d_safe))

        # 狀態變數
        self.state = None
        self.u_prev = np.zeros(2, dtype=float)
        self.last_X = None
        self.last_U = None
        self.saved = False
        self.arrived = False
        self.records = []
        self.pred_x_hist = []
        self.pred_y_hist = []

        # 建立 CasADi NLP 求解器
        self._build_mpc_solver()

        # ROS Publishers & Subscribers
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.pred_path_pub = rospy.Publisher("/mpc_predicted_path", Path, queue_size=1)
        self.actual_path_pub = rospy.Publisher("/actual_path", Path, queue_size=1)
        self.ref_path_pub = rospy.Publisher("/reference_path", Path, queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher("/obstacle_markers", MarkerArray, queue_size=1, latch=True)

        self.actual_path_msg = Path()
        self.actual_path_msg.header.frame_id = self.frame_id

        if self.state_source == "gazebo":
            rospy.Subscriber("/gazebo/model_states", ModelStates, self._model_states_cb, queue_size=1)
        elif self.state_source == "odom":
            rospy.Subscriber("/odom", Odometry, self._odom_cb, queue_size=1)
        else:
            raise ValueError(f"Unsupported state_source: {self.state_source}. Use 'gazebo' or 'odom'.")

        rospy.on_shutdown(self._on_shutdown)

        rospy.loginfo(
            "MPC-CBF node ready | world=%s | mode=%s | gamma=%.3f | N=%d | Ts=%.2f | obs=%d | src=%s",
            self.world_name, self.mode, self.gamma, self.N, self.Ts, len(self.obstacles), self.state_source,
        )

    def _build_mpc_solver(self):
        self.opti = ca.Opti()
        N = self.N
        # 圓的數量超過 max_active 時，每步只把最近的 max_active 個放進 NLP（以參數傳入）
        num_obs = len(self.obstacles)
        self.P_obs = None
        obstacles = self.obstacles
        if 0 < self.max_active < num_obs:
            num_obs = self.max_active
            self.P_obs = self.opti.parameter(3, num_obs)
            obstacles = [(self.P_obs[0, i], self.P_obs[1, i], None, self.P_obs[2, i]) for i in range(num_obs)]

        self.X = self.opti.variable(3, N + 1)
        self.U = self.opti.variable(2, N)
        self.S = self.opti.variable(num_obs, N) if num_obs > 0 else None

        self.P_x0 = self.opti.parameter(3)
        self.P_ref = self.opti.parameter(3)
        self.P_u_prev = self.opti.parameter(2)

        # 初始狀態限制
        self.opti.subject_to(self.X[:, 0] == self.P_x0)

        # 輸入上下界
        self.opti.subject_to(self.opti.bounded(self.v_min, self.U[0, :], self.v_max))
        self.opti.subject_to(self.opti.bounded(-self.omega_max, self.U[1, :], self.omega_max))

        if num_obs > 0:
            self.opti.subject_to(ca.vec(self.S) >= 0.0)

        cost = 0.0
        for k in range(N):
            # 離散單輪車運動學模型
            x_next = self.X[0, k] + self.Ts * self.U[0, k] * ca.cos(self.X[2, k])
            y_next = self.X[1, k] + self.Ts * self.U[0, k] * ca.sin(self.X[2, k])
            th_next = self.X[2, k] + self.Ts * self.U[1, k]
            self.opti.subject_to(self.X[:, k + 1] == ca.vertcat(x_next, y_next, th_next))

            # 安全限制（方法 A: 距離限制 / 方法 B: 離散 CBF）
            for i, (ox, oy, _r_obs, d_safe) in enumerate(obstacles):
                h_k = (self.X[0, k] - ox) ** 2 + (self.X[1, k] - oy) ** 2 - d_safe ** 2
                h_next = (self.X[0, k + 1] - ox) ** 2 + (self.X[1, k + 1] - oy) ** 2 - d_safe ** 2
                if self.mode == "dist":
                    self.opti.subject_to(h_next + self.S[i, k] >= 0.0)
                else:
                    self.opti.subject_to(h_next + self.S[i, k] >= (1.0 - self.gamma) * h_k)

            # 追蹤與控制代價
            pos_err_sq = (self.X[0, k] - self.P_ref[0]) ** 2 + (self.X[1, k] - self.P_ref[1]) ** 2
            th_err = 1.0 - ca.cos(self.X[2, k] - self.P_ref[2])
            cost += self.w_pos * pos_err_sq + self.w_theta * th_err
            cost += self.w_v * (self.U[0, k] ** 2) + self.w_omega * (self.U[1, k] ** 2)

            du = (self.U[:, 0] - self.P_u_prev) if k == 0 else (self.U[:, k] - self.U[:, k - 1])
            cost += self.w_dv * (du[0] ** 2) + self.w_domega * (du[1] ** 2)

        # 終端代價
        pos_err_N = (self.X[0, N] - self.P_ref[0]) ** 2 + (self.X[1, N] - self.P_ref[1]) ** 2
        th_err_N = 1.0 - ca.cos(self.X[2, N] - self.P_ref[2])
        cost += self.w_pos_term * pos_err_N + self.w_theta_term * th_err_N

        # 軟限制懲罰（L2 + L1，在 S >= 0 下平滑）
        if num_obs > 0:
            cost += self.w_slack_quad * ca.sumsqr(self.S) + self.w_slack_lin * ca.sum1(ca.vec(self.S))

        self.opti.minimize(cost)
        p_opts = {"expand": True, "print_time": 0}
        s_opts = {
            "print_level": 0,
            "sb": "yes",
            "max_iter": 100,
            "tol": 1e-4,
            "acceptable_tol": 1e-3,
            # slack 懲罰很大，自動縮放會把目標函數壓得過小而收斂緩慢（跑滿 max_iter 失敗）
            "nlp_scaling_method": "none",
        }
        self.opti.solver("ipopt", p_opts, s_opts)

    def _model_states_cb(self, msg):
        self.seen_models = set(msg.name)
        if self.robot_model_name not in msg.name:
            return
        idx = msg.name.index(self.robot_model_name)
        pose = msg.pose[idx]
        self.state = np.array(
            [pose.position.x, pose.position.y, quat_to_yaw(pose.orientation)],
            dtype=float,
        )

    def _odom_cb(self, msg):
        pose = msg.pose.pose
        self.state = np.array(
            [pose.position.x, pose.position.y, quat_to_yaw(pose.orientation)],
            dtype=float,
        )

    def _publish_cmd(self, v, omega):
        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(omega)
        self.cmd_pub.publish(twist)

    def _publish_static_visuals(self):
        now = rospy.Time.now()

        # 發布直線參考路徑（start -> goal）
        ref_path = Path()
        ref_path.header.stamp = now
        ref_path.header.frame_id = self.frame_id
        for s in np.linspace(0.0, 1.0, 20):
            ps = PoseStamped()
            ps.header.stamp = now
            ps.header.frame_id = self.frame_id
            ps.pose.position.x = float((1.0 - s) * self.start[0] + s * self.goal[0])
            ps.pose.position.y = float((1.0 - s) * self.start[1] + s * self.goal[1])
            ps.pose.orientation.w = 1.0
            ref_path.poses.append(ps)
        self.ref_path_pub.publish(ref_path)

        # 發布障礙物實體、安全範圍圈與終點標記
        ma = MarkerArray()
        for i, (ox, oy, r_obs, d_safe) in enumerate(self.obstacles):
            # 實體圓柱
            m_obs = Marker()
            m_obs.header.stamp = now
            m_obs.header.frame_id = self.frame_id
            m_obs.ns = "obs_solid"
            m_obs.id = i
            m_obs.type = Marker.CYLINDER
            m_obs.action = Marker.ADD
            m_obs.pose.position.x = ox
            m_obs.pose.position.y = oy
            m_obs.pose.position.z = 0.3
            m_obs.pose.orientation.w = 1.0
            m_obs.scale.x = 2.0 * r_obs
            m_obs.scale.y = 2.0 * r_obs
            m_obs.scale.z = 0.6
            m_obs.color = ColorRGBA(0.85, 0.25, 0.20, 0.9)
            if self.shapes is not None:  # 近似圓畫成薄片，真實形狀另外畫
                m_obs.pose.position.z, m_obs.scale.z = 0.01, 0.01
            ma.markers.append(m_obs)

            # 安全區半透明圓盤（d_safe）
            m_fill = Marker()
            m_fill.header.stamp = now
            m_fill.header.frame_id = self.frame_id
            m_fill.ns = "obs_safe_fill"
            m_fill.id = i
            m_fill.type = Marker.CYLINDER
            m_fill.action = Marker.ADD
            m_fill.pose.position.x = ox
            m_fill.pose.position.y = oy
            m_fill.pose.position.z = 0.005
            m_fill.pose.orientation.w = 1.0
            m_fill.scale.x = 2.0 * d_safe
            m_fill.scale.y = 2.0 * d_safe
            m_fill.scale.z = 0.01
            m_fill.color = ColorRGBA(1.0, 0.65, 0.0, 0.20)
            ma.markers.append(m_fill)
            if self.shapes is not None:  # 圓很多，改用不透明底色呈現安全區聯集，不逐一畫圈
                m_fill.color = ColorRGBA(0.55, 0.40, 0.12, 1.0)
                continue

            # 安全邊界線圈（d_safe）
            m_ring = Marker()
            m_ring.header.stamp = now
            m_ring.header.frame_id = self.frame_id
            m_ring.ns = "obs_safe_ring"
            m_ring.id = i
            m_ring.type = Marker.LINE_STRIP
            m_ring.action = Marker.ADD
            m_ring.pose.orientation.w = 1.0
            m_ring.scale.x = 0.02
            m_ring.color = ColorRGBA(1.0, 0.65, 0.0, 0.95)
            for ang in np.linspace(0.0, 2.0 * math.pi, 49):
                m_ring.points.append(Point(ox + d_safe * math.cos(ang), oy + d_safe * math.sin(ang), 0.02))
            ma.markers.append(m_ring)

        # 真實形狀
        for i, (x, y, yaw, lx, ly) in enumerate(self.shapes if self.shapes is not None else []):
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = self.frame_id
            m.ns = "obs_true_shape"
            m.id = i
            m.type = Marker.CYLINDER if lx < 0 else Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.15
            _, _, m.pose.orientation.z, m.pose.orientation.w = yaw_to_quat_components(yaw)
            m.scale.x, m.scale.y = (2.0 * ly, 2.0 * ly) if lx < 0 else (lx, ly)
            m.scale.z = 0.3
            m.color = ColorRGBA(0.80, 0.68, 0.48, 1.0)
            ma.markers.append(m)

        # 終點圓盤
        m_goal = Marker()
        m_goal.header.stamp = now
        m_goal.header.frame_id = self.frame_id
        m_goal.ns = "goal_marker"
        m_goal.id = 0
        m_goal.type = Marker.CYLINDER
        m_goal.action = Marker.ADD
        m_goal.pose.position.x = float(self.goal[0])
        m_goal.pose.position.y = float(self.goal[1])
        m_goal.pose.position.z = 0.01
        m_goal.pose.orientation.w = 1.0
        m_goal.scale.x = 2.0 * self.goal_tol
        m_goal.scale.y = 2.0 * self.goal_tol
        m_goal.scale.z = 0.02
        m_goal.color = ColorRGBA(0.15, 0.85, 0.25, 0.9)
        ma.markers.append(m_goal)

        self.marker_pub.publish(ma)

    def _publish_paths(self, x_state, pred_X):
        now = rospy.Time.now()

        # 累積實際軌跡
        ps_act = PoseStamped()
        ps_act.header.stamp = now
        ps_act.header.frame_id = self.frame_id
        ps_act.pose.position.x = float(x_state[0])
        ps_act.pose.position.y = float(x_state[1])
        qx, qy, qz, qw = yaw_to_quat_components(x_state[2])
        ps_act.pose.orientation.x = qx
        ps_act.pose.orientation.y = qy
        ps_act.pose.orientation.z = qz
        ps_act.pose.orientation.w = qw
        self.actual_path_msg.header.stamp = now
        self.actual_path_msg.poses.append(ps_act)
        self.actual_path_pub.publish(self.actual_path_msg)

        # 發布未來預測路徑
        pred_msg = Path()
        pred_msg.header.stamp = now
        pred_msg.header.frame_id = self.frame_id
        for k in range(pred_X.shape[1]):
            ps = PoseStamped()
            ps.header.stamp = now
            ps.header.frame_id = self.frame_id
            ps.pose.position.x = float(pred_X[0, k])
            ps.pose.position.y = float(pred_X[1, k])
            qx, qy, qz, qw = yaw_to_quat_components(pred_X[2, k])
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            pred_msg.poses.append(ps)
        self.pred_path_pub.publish(pred_msg)

    def _compute_metrics(self, x_state):
        x, y = x_state[0], x_state[1]
        goal_dist = math.hypot(x - self.goal[0], y - self.goal[1])

        dx = self.goal[0] - self.start[0]
        dy = self.goal[1] - self.start[1]
        seg_len = math.hypot(dx, dy)
        if seg_len > 1e-6:
            cross_track_err = abs(dy * (x - self.start[0]) - dx * (y - self.start[1])) / seg_len
        else:
            cross_track_err = goal_dist

        if not self.obstacles:
            return goal_dist, cross_track_err, float("inf"), float("inf"), float("inf"), float("inf")

        min_center = float("inf")
        min_surface = float("inf")
        min_clear = float("inf")
        min_h = float("inf")
        for ox, oy, r_obs, d_safe in self.obstacles:
            dist = math.hypot(x - ox, y - oy)
            min_center = min(min_center, dist)
            min_surface = min(min_surface, dist - r_obs - self.robot_radius)
            min_clear = min(min_clear, dist - d_safe)
            min_h = min(min_h, dist ** 2 - d_safe ** 2)
        if self.shapes is not None:  # 淨空以真實形狀評分；min_h 仍是控制器所見的 h
            min_surface = float(obstacle_shapes.surface_distance(x, y, self.shapes)[0]) - self.robot_radius
            min_clear = min_surface - self.safety_margin
        return goal_dist, cross_track_err, min_center, min_surface, min_clear, min_h

    def _solve_mpc(self, x0):
        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_ref, self.goal)
        self.opti.set_value(self.P_u_prev, self.u_prev)
        if self.P_obs is not None:
            near = sorted(self.obstacles, key=lambda o: math.hypot(x0[0] - o[0], x0[1] - o[1]) - o[3])
            self.opti.set_value(self.P_obs, np.array([(o[0], o[1], o[3]) for o in near[: self.max_active]]).T)

        # Warm-start（沿用上一步平移後的解）
        if self.last_X is not None and self.last_U is not None:
            x_guess = np.hstack([self.last_X[:, 1:], self.last_X[:, -1:]])
            u_guess = np.hstack([self.last_U[:, 1:], self.last_U[:, -1:]])
        else:
            x_guess = np.tile(x0.reshape(3, 1), (1, self.N + 1))
            u_guess = np.zeros((2, self.N), dtype=float)

        self.opti.set_initial(self.X, x_guess)
        self.opti.set_initial(self.U, u_guess)
        if self.S is not None:
            self.opti.set_initial(self.S, 0.0)

        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            solve_ms = (time.perf_counter() - t0) * 1000.0
            X_opt = np.array(sol.value(self.X), dtype=float).reshape(3, self.N + 1)
            U_opt = np.array(sol.value(self.U), dtype=float).reshape(2, self.N)
            max_slack = float(np.max(sol.value(self.S))) if self.S is not None else 0.0
            self.last_X = X_opt
            self.last_U = U_opt
            return float(U_opt[0, 0]), float(U_opt[1, 0]), X_opt, solve_ms, max_slack, True
        except Exception as exc:
            solve_ms = (time.perf_counter() - t0) * 1000.0
            rospy.logwarn_throttle(1.0, "MPC solve failed: %s", str(exc).splitlines()[0])
            self.last_X = None
            self.last_U = None
            fallback_X = np.tile(x0.reshape(3, 1), (1, self.N + 1))
            return 0.0, 0.0, fallback_X, solve_ms, float("nan"), False

    def _save_results(self):
        if self.saved:
            return
        self.saved = True
        if not self.records:
            rospy.logwarn("No data recorded, skipping file save.")
            return

        os.makedirs(self.output_dir, exist_ok=True)
        if self.mode == "dist":
            stem = f"{self.world_name}_dist_N{self.N}"
        else:
            stem = f"{self.world_name}_cbf_g{self.gamma:g}_N{self.N}"
        if self.shapes is not None and self.approx == "single":
            stem = f"{stem}_single"
        if self.pos_noise_std > 0.0 or self.theta_noise_std > 0.0:
            stem = f"{stem}_noise{self.pos_noise_std:g}"
        if self.run_tag:
            stem = f"{stem}_{self.run_tag}"

        csv_path = os.path.join(self.output_dir, f"{stem}.csv")
        npz_path = os.path.join(self.output_dir, f"{stem}.npz")

        headers = [
            "sim_time", "x", "y", "theta", "v", "omega",
            "goal_dist", "cross_track_err", "min_center_dist",
            "min_surface_dist", "min_clearance", "min_h",
            "solve_time_ms", "max_slack", "solve_ok",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(self.records)

        arr = np.array(self.records, dtype=float)
        obs_arr = np.array(self.obstacles, dtype=float).reshape(-1, 4) if self.obstacles else np.zeros((0, 4))
        np.savez(
            npz_path,
            world=self.world_name,
            mode=self.mode,
            gamma=self.gamma,
            horizon_N=self.N,
            Ts=self.Ts,
            arrived=self.arrived,
            start=self.start,
            goal=self.goal,
            obstacles=obs_arr,
            shapes=self.shapes if self.shapes is not None else np.zeros((0, 5)),
            sim_time=arr[:, 0],
            x=arr[:, 1],
            y=arr[:, 2],
            theta=arr[:, 3],
            v=arr[:, 4],
            omega=arr[:, 5],
            goal_dist=arr[:, 6],
            cross_track_err=arr[:, 7],
            min_center_dist=arr[:, 8],
            min_surface_dist=arr[:, 9],
            min_clearance=arr[:, 10],
            min_h=arr[:, 11],
            solve_time_ms=arr[:, 12],
            max_slack=arr[:, 13],
            solve_ok=arr[:, 14],
            pred_x=np.array(self.pred_x_hist, dtype=float),
            pred_y=np.array(self.pred_y_hist, dtype=float),
        )

        rmse_cte = float(np.sqrt(np.mean(arr[:, 7] ** 2)))
        rospy.loginfo(
            "Saved %s | arrived=%s | T=%.2fs | min_clear=%.3fm | min_surf=%.3fm | RMSE_cte=%.3fm | solve=%.2f/%.2f ms | max_slack=%.4f",
            csv_path,
            self.arrived,
            arr[-1, 0],
            float(np.min(arr[:, 10])),
            float(np.min(arr[:, 9])),
            rmse_cte,
            float(np.mean(arr[:, 12])),
            float(np.max(arr[:, 12])),
            float(np.nanmax(arr[:, 13])),
        )

    def _on_shutdown(self):
        self._publish_cmd(0.0, 0.0)
        self._save_results()

    def run(self):
        rospy.loginfo("Waiting for simulation clock and robot state...")
        while not rospy.is_shutdown() and (rospy.Time.now().to_sec() <= 0.0 or self.state is None):
            rospy.sleep(0.05)
        if rospy.is_shutdown():
            return

        # 防呆：車不在起點，通常是舊的 Gazebo 還沒關。直接結束，避免覆蓋既有結果。
        offset = math.hypot(self.state[0] - self.start[0], self.state[1] - self.start[1])
        if self.state_source == "gazebo" and offset > 0.3:
            rospy.logfatal("Robot is %.2f m away from the start. An old Gazebo is probably still running: "
                           "close it (Ctrl+C in its terminal) and launch again. Nothing was saved.", offset)
            return

        self._publish_static_visuals()
        while not rospy.is_shutdown() and (
            rospy.Time.now().to_sec() < self.start_time
            or (self.state_source == "gazebo" and not set(self.wait_for_models) <= self.seen_models)
        ):
            rospy.sleep(0.02)
        if rospy.is_shutdown():
            return

        t_start = rospy.Time.now()
        rate = rospy.Rate(1.0 / self.Ts)

        while not rospy.is_shutdown():
            x0 = self.state.copy()
            sim_time = (rospy.Time.now() - t_start).to_sec()
            goal_dist, cte, min_ctr, min_surf, min_clr, min_h = self._compute_metrics(x0)

            if goal_dist <= self.goal_tol:
                self.arrived = True
                self._publish_cmd(0.0, 0.0)
                self.records.append([
                    sim_time, x0[0], x0[1], x0[2], 0.0, 0.0,
                    goal_dist, cte, min_ctr, min_surf, min_clr, min_h,
                    0.0, 0.0, 1.0,
                ])
                self.pred_x_hist.append(np.full(self.N + 1, x0[0]))
                self.pred_y_hist.append(np.full(self.N + 1, x0[1]))
                rospy.loginfo("Goal reached at t=%.2fs (dist=%.3fm).", sim_time, goal_dist)
                break

            if sim_time >= self.max_sim_time:
                self._publish_cmd(0.0, 0.0)
                rospy.logwarn("Reached max_sim_time (%.1fs) before goal.", self.max_sim_time)
                break

            x_meas = x0 + self.noise_rng.randn(3) * np.array(
                [self.pos_noise_std, self.pos_noise_std, self.theta_noise_std])
            v, omega, pred_X, solve_ms, max_slack, solve_ok = self._solve_mpc(x_meas)
            self.u_prev = np.array([v, omega], dtype=float)
            self._publish_cmd(v, omega)
            self._publish_paths(x0, pred_X)

            self.records.append([
                sim_time, x0[0], x0[1], x0[2], v, omega,
                goal_dist, cte, min_ctr, min_surf, min_clr, min_h,
                solve_ms, max_slack, 1.0 if solve_ok else 0.0,
            ])
            self.pred_x_hist.append(pred_X[0, :].copy())
            self.pred_y_hist.append(pred_X[1, :].copy())

            rate.sleep()

        self._publish_cmd(0.0, 0.0)
        self._save_results()


if __name__ == "__main__":
    try:
        MpcCbfNode().run()
    except rospy.ROSInterruptException:
        pass
