from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def _resolve_project_root(explicit_root: str = "") -> Path:
    candidates: list[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("HYBRID_NAV_ROOT", "")
    if env_root:
        candidates.append(Path(env_root))

    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        candidates.append(base)
        candidates.extend(base.parents)

    for candidate in candidates:
        if (candidate / "control" / "game_theoretic_mpc.py").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate control/game_theoretic_mpc.py. Set project_root parameter or HYBRID_NAV_ROOT."
    )


def _quat_msg_to_yaw(z: float, w: float) -> float:
    return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


class _NumpyActorPolicy:
    # numpy inference wrapper for exported PPO actor weights

    def __init__(self, npz_path: Path) -> None:
        data = np.load(str(npz_path))
        self.w0 = data["w0"]
        self.b0 = data["b0"]
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w_out = data["w_out"]
        self.b_out = data["b_out"]
        self.low = data["act_low"]
        self.high = data["act_high"]

    def predict(self, obs: np.ndarray) -> np.ndarray:
        h = np.tanh(obs @ self.w0.T + self.b0)
        h = np.tanh(h @ self.w1.T + self.b1)
        act = h @ self.w_out.T + self.b_out
        return np.clip(act, self.low, self.high)


class HybridNavNode(Node):
    # ROS 2 GT-LMPC node: tactical PPO + GameTheoreticMPC for 7 robots

    NUM_ROBOTS = 7

    def __init__(self) -> None:
        super().__init__("hybrid_nav_node")
        self.declare_parameter("project_root", "")
        self.declare_parameter("model_path", "")
        self.declare_parameter("control_dt", 0.05)

        explicit_root = str(self.get_parameter("project_root").value)
        project_root = _resolve_project_root(explicit_root)
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from control.game_theoretic_mpc import GameTheoreticMPC

        self.control_dt = float(self.get_parameter("control_dt").value)
        self.mpc = GameTheoreticMPC()

        explicit_model = str(self.get_parameter("model_path").value)
        zip_path = Path(explicit_model) if explicit_model else project_root / "assets" / "models" / "gt_lmpc_ppo.zip"
        npz_path = zip_path.with_name(zip_path.stem + "_actor.npz")

        self._sb3_model = None
        self._np_policy = None
        try:
            from stable_baselines3 import PPO

            self._sb3_model = PPO.load(str(zip_path), device="cpu")
            self.get_logger().info(f"Loaded SB3 GT-LMPC policy from {zip_path}")
        except Exception as exc:
            if not npz_path.is_file():
                raise RuntimeError(
                    f"Failed to load SB3 policy ({exc}) and fallback {npz_path} not found."
                ) from exc
            self._np_policy = _NumpyActorPolicy(npz_path)
            self.get_logger().info(f"Loaded exported NumPy GT-LMPC actor from {npz_path}")

        self.odom_poses: list[tuple[float, float, float] | None] = [None] * self.NUM_ROBOTS
        self.odom_twists: list[tuple[float, float]] = [(0.0, 0.0)] * self.NUM_ROBOTS
        self.scans: list[np.ndarray | None] = [None] * self.NUM_ROBOTS

        angles = np.linspace(0.0, 2.0 * math.pi, self.NUM_ROBOTS, endpoint=False)
        self.goals = [(-4.2 * math.cos(float(a)), -4.2 * math.sin(float(a))) for a in angles]

        self.cmd_pubs = []
        for i in range(self.NUM_ROBOTS):
            self.create_subscription(Odometry, f"/robot_{i}/odom", self._make_odom_cb(i), 10)
            self.create_subscription(LaserScan, f"/robot_{i}/scan", self._make_scan_cb(i), 10)
            self.create_subscription(Point, f"/robot_{i}/goal", self._make_goal_cb(i), 10)
            self.cmd_pubs.append(self.create_publisher(Twist, f"/robot_{i}/cmd_vel", 10))

        self.timer = self.create_timer(self.control_dt, self._control_loop)

    def _make_odom_cb(self, robot_idx: int):
        def _callback(msg: Odometry) -> None:
            pos = msg.pose.pose.position
            ori = msg.pose.pose.orientation
            self.odom_poses[robot_idx] = (float(pos.x), float(pos.y), _quat_msg_to_yaw(ori.z, ori.w))
            self.odom_twists[robot_idx] = (
                float(msg.twist.twist.linear.x),
                float(msg.twist.twist.angular.z),
            )

        return _callback

    def _make_scan_cb(self, robot_idx: int):
        def _callback(msg: LaserScan) -> None:
            if msg.ranges:
                self.scans[robot_idx] = np.clip(np.asarray(msg.ranges, dtype=np.float32), 0.05, 8.0)

        return _callback

    def _make_goal_cb(self, robot_idx: int):
        def _callback(msg: Point) -> None:
            self.goals[robot_idx] = (float(msg.x), float(msg.y))

        return _callback

    def _predict_tactical(self, obs_batch: np.ndarray) -> np.ndarray:
        if self._sb3_model is not None:
            actions, _ = self._sb3_model.predict(obs_batch, deterministic=True)
            return np.asarray(actions, dtype=np.float32)
        assert self._np_policy is not None
        return self._np_policy.predict(obs_batch)

    def _control_loop(self) -> None:
        ready_indices = [
            i for i in range(self.NUM_ROBOTS)
            if self.odom_poses[i] is not None and self.scans[i] is not None and len(self.scans[i]) == 36
        ]
        if not ready_indices:
            return

        obs_batch = np.zeros((len(ready_indices), 61), dtype=np.float32)
        goal_dists = []

        for row, i in enumerate(ready_indices):
            ox, oy, oyaw = self.odom_poses[i]
            gx, gy = self.goals[i]
            dx_w, dy_w = gx - ox, gy - oy
            goal_dists.append(math.hypot(dx_w, dy_w))
            cos_y, sin_y = math.cos(oyaw), math.sin(oyaw)
            rel_gx = cos_y * dx_w + sin_y * dy_w
            rel_gy = -sin_y * dx_w + cos_y * dy_w
            ego_v = float(self.odom_twists[i][0])

            obs_batch[row, :36] = self.scans[i]
            obs_batch[row, 36:38] = [rel_gx, rel_gy]
            obs_batch[row, 38:40] = self.odom_twists[i]
            obs_batch[row, 40:43] = [ox, oy, oyaw]

            nbr_list: list[tuple[float, float, float, float, float, float, float]] = []
            for j in range(self.NUM_ROBOTS):
                if j == i or self.odom_poses[j] is None:
                    continue
                jx, jy, jyaw = self.odom_poses[j]
                jv, _ = self.odom_twists[j]
                jvx_w, jvy_w = jv * math.cos(jyaw), jv * math.sin(jyaw)
                ndx, ndy = jx - ox, jy - oy
                dist = math.hypot(ndx, ndy)
                bx = cos_y * ndx + sin_y * ndy
                by = -sin_y * ndx + cos_y * ndy
                bvx = cos_y * jvx_w + sin_y * jvy_w
                bvy = -sin_y * jvx_w + cos_y * jvy_w
                dvx = bvx - ego_v
                dvy = bvy
                closing_spd = -(bx * dvx + by * dvy) / max(dist, 0.1)
                dv2 = dvx * dvx + dvy * dvy
                t_cpa = min(1.5, max(0.0, -(bx * dvx + by * dvy) / (dv2 + 1e-6))) if dv2 > 1e-6 else 0.0
                d_cpa = math.hypot(bx + dvx * t_cpa, by + dvy * t_cpa)
                nbr_list.append((dist, bx, by, dvx, dvy, closing_spd, d_cpa))
            nbr_list.sort(key=lambda item: item[0])

            for k in range(3):
                s_idx = 43 + k * 6
                if k < len(nbr_list):
                    _, bx, by, dvx, dvy, closing_spd, d_cpa = nbr_list[k]
                    obs_batch[row, s_idx : s_idx + 6] = [bx, by, dvx, dvy, closing_spd, d_cpa]
                else:
                    obs_batch[row, s_idx : s_idx + 6] = [8.0, 0.0, 0.0, 0.0, 0.0, 8.0]

        tactical_batch = self._predict_tactical(obs_batch)

        for row, i in enumerate(ready_indices):
            cmd = Twist()
            if goal_dists[row] < 0.45:
                self.cmd_pubs[i].publish(cmd)
                continue

            v_safe, w_safe = self.mpc.solve(obs_batch[row], tactical_params=tactical_batch[row], game_theoretic=True)
            cmd.linear.x = float(v_safe)
            cmd.angular.z = float(w_safe)
            self.cmd_pubs[i].publish(cmd)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = HybridNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
