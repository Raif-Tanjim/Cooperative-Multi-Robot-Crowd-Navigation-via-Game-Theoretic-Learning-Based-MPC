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
        if (candidate / "sim" / "envs" / "multi_robot_env.py").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate sim/envs/multi_robot_env.py. Set project_root parameter or HYBRID_NAV_ROOT."
    )


class MuJoCoBridgeNode(Node):
    # ROS 2 bridge stepping the 7-robot Waffle Pi MuJoCo env

    def __init__(self) -> None:
        super().__init__("mujoco_bridge_node")
        self.declare_parameter("project_root", "")
        self.declare_parameter("control_dt", 0.05)

        explicit_root = str(self.get_parameter("project_root").value)
        project_root = _resolve_project_root(explicit_root)
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from sim.envs.multi_robot_env import MultiRobotCrowdEnv

        control_dt = float(self.get_parameter("control_dt").value)
        self.env = MultiRobotCrowdEnv(control_dt=control_dt, seed=42)
        self.num_robots = self.env.NUM_ROBOTS
        self.cmd_actions = np.zeros((self.num_robots, 2), dtype=np.float32)

        self.odom_pubs = []
        self.scan_pubs = []
        self.goal_pubs = []
        self.cmd_subs = []

        for i in range(self.num_robots):
            self.odom_pubs.append(self.create_publisher(Odometry, f"/robot_{i}/odom", 10))
            self.scan_pubs.append(self.create_publisher(LaserScan, f"/robot_{i}/scan", 10))
            self.goal_pubs.append(self.create_publisher(Point, f"/robot_{i}/goal", 10))
            self.cmd_subs.append(
                self.create_subscription(
                    Twist,
                    f"/robot_{i}/cmd_vel",
                    self._make_cmd_cb(i),
                    10,
                )
            )

        self._last_obs, _ = self.env.reset(seed=42)
        self.timer = self.create_timer(control_dt, self._on_timer)
        self.get_logger().info(
            f"MuJoCoBridgeNode initialized for {self.num_robots} Waffle Pi robots (dt={control_dt:.3f}s)."
        )

    def _make_cmd_cb(self, robot_idx: int):
        def _callback(msg: Twist) -> None:
            self.cmd_actions[robot_idx, 0] = float(msg.linear.x)
            self.cmd_actions[robot_idx, 1] = float(msg.angular.z)

        return _callback

    def _on_timer(self) -> None:
        obs, _reward, terminated, truncated, _info = self.env.step(self.cmd_actions)
        self._last_obs = obs
        now = self.get_clock().now().to_msg()
        num_rays = self.env.NUM_LIDAR_RAYS
        angle_inc = 2.0 * math.pi / num_rays

        for i in range(self.num_robots):
            scan_arr = obs[i, :num_rays]
            v, omega = float(obs[i, num_rays + 2]), float(obs[i, num_rays + 3])
            ox, oy, oyaw = float(obs[i, num_rays + 4]), float(obs[i, num_rays + 5]), float(obs[i, num_rays + 6])

            odom_msg = Odometry()
            odom_msg.header.stamp = now
            odom_msg.header.frame_id = "odom"
            odom_msg.child_frame_id = f"robot_{i}/base_link"
            odom_msg.pose.pose.position.x = ox
            odom_msg.pose.pose.position.y = oy
            odom_msg.pose.pose.position.z = 0.0
            odom_msg.pose.pose.orientation.z = math.sin(0.5 * oyaw)
            odom_msg.pose.pose.orientation.w = math.cos(0.5 * oyaw)
            odom_msg.twist.twist.linear.x = v
            odom_msg.twist.twist.angular.z = omega
            self.odom_pubs[i].publish(odom_msg)

            scan_msg = LaserScan()
            scan_msg.header.stamp = now
            scan_msg.header.frame_id = f"robot_{i}/lidar_link"
            scan_msg.angle_min = -math.pi
            scan_msg.angle_max = math.pi - angle_inc
            scan_msg.angle_increment = angle_inc
            scan_msg.range_min = 0.05
            scan_msg.range_max = float(self.env.LIDAR_MAX_RANGE)
            scan_msg.ranges = [float(r) for r in scan_arr]
            self.scan_pubs[i].publish(scan_msg)

            goal_msg = Point()
            goal_msg.x = float(self.env.goals[i, 0])
            goal_msg.y = float(self.env.goals[i, 1])
            goal_msg.z = 0.0
            self.goal_pubs[i].publish(goal_msg)

        if terminated or truncated:
            self.get_logger().info("Episode complete; resetting MuJoCo environment.")
            self._last_obs, _ = self.env.reset()

    def destroy_node(self) -> bool:
        self.env.close()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MuJoCoBridgeNode()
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
