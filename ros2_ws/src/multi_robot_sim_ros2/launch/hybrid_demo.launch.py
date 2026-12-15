from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


def _find_project_root() -> str:
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (base, *base.parents):
            if (candidate / "sim" / "envs" / "multi_robot_env.py").is_file():
                return str(candidate)
    return ""


def generate_launch_description() -> LaunchDescription:
    project_root = _find_project_root()
    return LaunchDescription(
        [
            Node(
                package="multi_robot_sim_ros2",
                executable="mujoco_bridge_node",
                name="mujoco_bridge_node",
                output="screen",
                parameters=[{"project_root": project_root, "control_dt": 0.05}],
            ),
            Node(
                package="multi_robot_sim_ros2",
                executable="hybrid_nav_node",
                name="hybrid_nav_node",
                output="screen",
                parameters=[{"project_root": project_root, "control_dt": 0.05}],
            ),
        ]
    )
