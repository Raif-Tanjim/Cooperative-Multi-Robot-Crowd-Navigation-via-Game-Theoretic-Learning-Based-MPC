from glob import glob
import os
from setuptools import find_packages, setup

package_name = "multi_robot_sim_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob(os.path.join("launch", "*launch.[pxy][yma]*"))),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hybrid Multi-Robot Nav",
    maintainer_email="dev@example.com",
    description="Starter ROS 2 bridge and baseline navigation nodes for the MuJoCo multi-robot crowd simulation.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "mujoco_bridge_node = multi_robot_sim_ros2.mujoco_bridge_node:main",
            "baseline_nav_node = multi_robot_sim_ros2.baseline_nav_node:main",
            "hybrid_nav_node = multi_robot_sim_ros2.hybrid_nav_node:main",
        ],
    },
)
