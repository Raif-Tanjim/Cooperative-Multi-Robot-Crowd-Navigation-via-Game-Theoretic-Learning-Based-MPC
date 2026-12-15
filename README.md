# hybrid-multi-robot-nav

Multi-robot crowd navigation in MuJoCo (`12m x 12m` arena) with 7 ROBOTIS TurtleBot3 Waffle Pi rovers using Game-Theoretic Learning-Based MPC (`GT-LMPC`) and ROS 2 Jazzy.

## Structure
- `control/game_theoretic_mpc.py` — 14-step receding-horizon differential-drive MPC with TTCA neighbor yielding and tactical RL parameters
- `sim/envs/multi_robot_env.py` — 7-robot Waffle Pi MuJoCo environment (36-ray LiDAR, 61-dim obs, continuous waypoints)
- `sim/training/train_ppo.py` — parameter-shared PPO training (`gt_lmpc` and `pure_ppo`)
- `sim/training/evaluate_ablation.py` — 3-way benchmark, 3D viewer (`--render`), and video export
- `ros2_ws/src/multi_robot_sim_ros2/` — ROS 2 bridge, baseline, and GT-LMPC nodes

## Run Simulation & Viewer
```powershell
.\.venv\Scripts\python.exe sim/training/evaluate_ablation.py --mode gt_lmpc --max-steps 800 --render
.\.venv\Scripts\python.exe sim/training/evaluate_ablation.py --episodes 20 --max-steps 800
```

## Train PPO (CUDA)
```powershell
.\.venv\Scripts\python.exe sim/training/train_ppo.py --mode gt_lmpc --timesteps 600000 --arenas 4
```

## ROS 2 Launch (`C:\pixi_ws`)
```powershell
cd ros2_ws
pixi run --manifest-path C:\pixi_ws\pixi.toml colcon build
pixi run --manifest-path C:\pixi_ws\pixi.toml powershell -ExecutionPolicy Bypass -Command ". .\install\setup.ps1; ros2 launch multi_robot_sim_ros2 hybrid_demo.launch.py"
```

## Benchmark (20 Episodes x 7 Robots, `max_steps=800`)
| Method | Avg Waypoints | Moving % | Total Col % | Robot Col % | Obs Col % | Wall Col % | Min Clear (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard MPC | 1.00 | 88.6 | 15.7 | 1.4 | 15.0 | 0.0 | 0.325 |
| Pure End-to-End PPO | 0.05 | 60.6 | 68.6 | 57.9 | 29.3 | 1.4 | 0.287 |
| GT-LMPC | 1.04 | 89.3 | 17.9 | 0.0 | 17.9 | 0.0 | 0.311 |
