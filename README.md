# Multi Robot Crowd Navigation with Hybrid RL and MPC

![Simulation Showcase](assets/screenshots/showcase.png)

![TurtleBot3 Waffle Pi Close-Up](assets/screenshots/closeup.png)

## Description

This repository contains a 7 robot crowd navigation simulation and ROS 2 Jazzy control stack built in MuJoCo using ROBOTIS TurtleBot3 Waffle Pi models. Seven differential drive robots move continuously between randomized waypoints inside a 12m x 12m enclosed arena populated with static obstacles and moving dynamic obstacles.

In shared workspaces, purely end to end reinforcement learning policies often move fast but struggle to keep safe spacing when several robots cross paths at the same time. Standard reactive planners treat nearby robots as passive obstacles, which can cause hesitation or symmetric deadlocks when paths intersect. To study how learned high level tactics and physics based trajectory optimization work together, I implemented and tested three controllers under the same arena and sensor setup:

1. Pure End to End PPO: A model free neural policy that maps local sensor readings directly to linear and angular velocity commands.
2. Standard MPC: A receding horizon differential drive controller that scores kinematic rollouts using fixed obstacle and neighbor safety buffers without learned adaptation.
3. Game Theoretic Learning Based MPC (GT LMPC): A hybrid controller where a parameter shared PPO policy outputs tactical weights into a 14 step game theoretic MPC.

## How It Is Done

### Simulation Arena and Local Sensing

The simulation runs in MuJoCo at a 20 Hz control frequency using TurtleBot3 Waffle Pi kinematics (wheel radius 0.033 m, track width 0.287 m, footprint radius 0.21 m, and maximum linear speed 0.55 m/s). When a robot gets within 0.35 m of its target waypoint, it collects a completion reward and immediately receives a new valid waypoint at least 2.8 m away.

Each robot receives a 61 dimensional decentralized observation vector built strictly from local sensor and neighbor data:
* 36 planar LiDAR range readings spaced at 10 degree intervals around the robot
* Relative target waypoint coordinates, distance, and heading error
* Current robot pose and linear and angular velocity from odometry
* Relative position, relative velocity, closing speed, and predicted closest approach distance for the 3 nearest neighboring robots

### Two Level Hybrid Controller (GT LMPC)

Instead of asking reinforcement learning to output raw wheel commands, the parameter shared PPO policy outputs three high level tactical parameters at every control step:
* Cruise speed scaling to adjust forward speed in open versus crowded areas
* Lateral passing bias to encourage early lane selection
* Cooperative yielding weight to balance personal waypoint progress against neighbor clearance

These three parameters feed into a vectorized 14 step (0.7 s lookahead) receding horizon MPC. The MPC scores candidate differential drive trajectories along with reverse escape arcs (`v = -0.15 m/s`) and in place evasive turns. Its cost function combines goal tracking, control smoothness, a time to closest approach (TTCA) interaction cost, right hand passing symmetry breaking, and distance decreasing clearance barriers so robots yield early and avoid getting stuck in close encounters.

### ROS 2 Jazzy Deployment Architecture

To mirror real multi robot software separation, physics and control run in separate ROS 2 Jazzy nodes:
* `mujoco_bridge_node`: Steps the MuJoCo physics world and publishes `/odom` and `/scan` while subscribing to `/cmd_vel` for `/robot_0` through `/robot_6`.
* `hybrid_nav_node`: Loads the exported NumPy tactical actor weights (`gt_lmpc_ppo_actor.npz`) and runs `GameTheoreticMPC` to publish velocity commands at 20 Hz.

## Benchmark Results (20 Episodes, 7 Robots)

Each method was evaluated across 20 randomized episodes (140 robot episodes total, 800 steps per episode) in the 12m x 12m arena:

| Method | Waypoints per Robot | Active Moving | Robot Collisions | Obstacle Collisions | Wall Collisions | Min Clearance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure End to End PPO | 0.05 | 60.6% | 57.9% | 29.3% | 1.4% | 0.287 m |
| Standard MPC | 1.00 | 88.6% | 1.4% | 15.0% | 0.0% | 0.325 m |
| GT LMPC | 1.04 | 89.3% | 0.0% | 17.9% | 0.0% | 0.311 m |

## Repository Structure

* `control/`: Vectorized `GameTheoreticMPC` and standard MPC trajectory rollout controllers.
* `sim/envs/`: Multi robot MuJoCo Gymnasium environment (`multi_robot_env.py`), 36 ray LiDAR sensing, and reward shaping.
* `sim/training/`: CUDA PPO training scripts and multi episode ablation evaluation (`evaluate_ablation.py`).
* `sim/scene.xml`: 12m x 12m MuJoCo arena and 7 TurtleBot3 Waffle Pi scene setup.
* `ros2_ws/src/multi_robot_sim_ros2/`: ROS 2 Jazzy package containing `mujoco_bridge_node`, `hybrid_nav_node`, and `hybrid_demo.launch.py`.
* `assets/`: Saved model checkpoints, evaluation plots, and screenshots.

## How to Run

### 1. Run the Interactive 3D MuJoCo Viewer

From the repository root in PowerShell:

```powershell
cd E:\Robot\hybrid-multi-robot-nav
.\.venv\Scripts\python.exe sim/training/evaluate_ablation.py --mode gt_lmpc --max-steps 800 --render
```

### 2. Run the 20 Episode Ablation Benchmark

```powershell
.\.venv\Scripts\python.exe sim/training/evaluate_ablation.py --episodes 20 --max-steps 800
```

### 3. Run the ROS 2 Jazzy Simulation (`C:\pixi_ws`)

```powershell
cd E:\Robot\hybrid-multi-robot-nav\ros2_ws
pixi run --manifest-path C:\pixi_ws\pixi.toml colcon build
pixi run --manifest-path C:\pixi_ws\pixi.toml powershell -ExecutionPolicy Bypass -Command ". .\install\setup.ps1; ros2 launch multi_robot_sim_ros2 hybrid_demo.launch.py"
```
