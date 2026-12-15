from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def _quat_msg_to_yaw(z: float, w: float) -> float:
    return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class BaselineNavNode(Node):
    # proportional goal + lidar obstacle avoidance for 7 robots

    NUM_ROBOTS = 7

    def __init__(self) -> None:
        super().__init__("baseline_nav_node")
        self.odom_states: list[tuple[float, float, float] | None] = [None] * self.NUM_ROBOTS
        self.scans: list[np.ndarray | None] = [None] * self.NUM_ROBOTS

        angles = np.linspace(0.0, 2.0 * math.pi, self.NUM_ROBOTS, endpoint=False)
        self.goals = [(-5.8 * math.cos(float(a)), -5.8 * math.sin(float(a))) for a in angles]

        self.cmd_pubs = []
        for i in range(self.NUM_ROBOTS):
            self.create_subscription(Odometry, f"/robot_{i}/odom", self._make_odom_cb(i), 10)
            self.create_subscription(LaserScan, f"/robot_{i}/scan", self._make_scan_cb(i), 10)
            self.create_subscription(Point, f"/robot_{i}/goal", self._make_goal_cb(i), 10)
            self.cmd_pubs.append(self.create_publisher(Twist, f"/robot_{i}/cmd_vel", 10))

        self.timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info(f"BaselineNavNode started for {self.NUM_ROBOTS} robots.")

    def _make_odom_cb(self, robot_idx: int):
        def _callback(msg: Odometry) -> None:
            pos = msg.pose.pose.position
            ori = msg.pose.pose.orientation
            self.odom_states[robot_idx] = (float(pos.x), float(pos.y), _quat_msg_to_yaw(ori.z, ori.w))

        return _callback

    def _make_scan_cb(self, robot_idx: int):
        def _callback(msg: LaserScan) -> None:
            if msg.ranges:
                self.scans[robot_idx] = np.asarray(msg.ranges, dtype=np.float32)

        return _callback

    def _make_goal_cb(self, robot_idx: int):
        def _callback(msg: Point) -> None:
            self.goals[robot_idx] = (float(msg.x), float(msg.y))

        return _callback

    def _control_loop(self) -> None:
        for i in range(self.NUM_ROBOTS):
            odom = self.odom_states[i]
            scan = self.scans[i]
            if odom is None or scan is None or len(scan) < 8:
                continue

            x, y, yaw = odom
            gx, gy = self.goals[i]
            dx, dy = gx - x, gy - y
            dist = math.hypot(dx, dy)

            cmd = Twist()
            if dist < 0.40:
                self.cmd_pubs[i].publish(cmd)
                continue

            heading_err = _wrap_angle(math.atan2(dy, dx) - yaw)
            v = max(0.0, min(0.55, 0.45 * dist * max(0.0, math.cos(heading_err))))
            omega = max(-2.0, min(2.0, 2.0 * heading_err))

            n = len(scan)
            front_idx = [n // 2 - 2, n // 2 - 1, n // 2, n // 2 + 1]
            min_front = float(np.min(scan[front_idx]))
            if min_front < 0.75:
                v *= max(0.0, (min_front - 0.30) / 0.45)
                left_clear = float(np.mean(scan[n // 2 + 1 : min(n, n // 2 + 5)]))
                right_clear = float(np.mean(scan[max(0, n // 2 - 4) : n // 2]))
                omega += 1.4 if left_clear > right_clear else -1.4

            cmd.linear.x = float(max(-0.15, min(0.55, v)))
            cmd.angular.z = float(max(-2.2, min(2.2, omega)))
            self.cmd_pubs[i].publish(cmd)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = BaselineNavNode()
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
