from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


def _quat_to_yaw(quat: np.ndarray) -> float:
    # extract planar yaw from [w, x, y, z] quaternion
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _yaw_to_quat(yaw: float) -> np.ndarray:
    # build [w, x, y, z] quaternion from planar yaw
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _wrap_angle(angle: float) -> float:
    # wrap angle into [-pi, pi]
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class MultiRobotCrowdEnv(gym.Env):
    # 7-robot TurtleBot3 Waffle Pi MuJoCo navigation environment

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    NUM_ROBOTS = 7
    NUM_STATIC_OBS = 4
    NUM_DYN_OBS = 3
    NUM_LIDAR_RAYS = 36
    NUM_NEAREST_NEIGHBORS = 3
    NEIGHBOR_FEAT_DIM = 6
    LIDAR_MAX_RANGE = 8.0
    WHEEL_RADIUS = 0.033
    WHEEL_TRACK = 0.287
    ROBOT_RADIUS = 0.21
    MAX_LIN_VEL = 0.55
    MAX_ANG_VEL = 2.20
    ARENA_HALF_SIZE = 6.0
    RING_RADIUS = 4.2

    ROBOT_ACCENT_COLORS = (
        (0.24, 0.45, 0.68, 1.0),  # robot_0: steel blue
        (0.24, 0.54, 0.48, 1.0),  # robot_1: sage teal
        (0.70, 0.34, 0.28, 1.0),  # robot_2: muted terracotta
        (0.72, 0.56, 0.24, 1.0),  # robot_3: warm ochre
        (0.46, 0.40, 0.62, 1.0),  # robot_4: slate violet
        (0.45, 0.54, 0.32, 1.0),  # robot_5: olive moss
        (0.36, 0.56, 0.64, 1.0),  # robot_6: brushed silver-cyan
    )

    def __init__(
        self,
        scene_xml_path: str | Path | None = None,
        tb3_xml_path: str | Path | None = None,
        render_mode: str | None = None,
        control_dt: float = 0.05,
        max_episode_steps: int = 800,
        lidar_noise_std: float = 0.015,
        odom_pos_drift_std: float = 0.0015,
        odom_yaw_drift_std: float = 0.0008,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        project_root = Path(__file__).resolve().parents[2]
        if scene_xml_path is None:
            scene_xml_path = project_root / "sim" / "scene.xml"
        if tb3_xml_path is None:
            tb3_xml_path = (
                project_root / "assets" / "menagerie" / "turtlebot3_waffle_pi" / "turtlebot3_waffle_pi.xml"
            )
        self.scene_xml_path = Path(scene_xml_path)
        self.tb3_xml_path = Path(tb3_xml_path)
        self.render_mode = render_mode
        self.control_dt = float(control_dt)
        self.max_episode_steps = int(max_episode_steps)
        self.lidar_noise_std = float(lidar_noise_std)
        self.odom_pos_drift_std = float(odom_pos_drift_std)
        self.odom_yaw_drift_std = float(odom_yaw_drift_std)

        self.model = self._build_compiled_model()
        self.data = mujoco.MjData(self.model)

        self.sim_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
        self._rng = np.random.default_rng(seed)

        # Cache robot IDs
        self.robot_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"robot_{i}_base")
            for i in range(self.NUM_ROBOTS)
        ]
        self.robot_joint_qpos_adr = []
        self.robot_joint_qvel_adr = []
        self.left_act_ids = []
        self.right_act_ids = []
        self.lidar_site_ids = []
        for i in range(self.NUM_ROBOTS):
            j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot_{i}_base_joint")
            self.robot_joint_qpos_adr.append(int(self.model.jnt_qposadr[j_id]))
            self.robot_joint_qvel_adr.append(int(self.model.jnt_dofadr[j_id]))
            self.left_act_ids.append(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot_{i}_wheel_left")
            )
            self.right_act_ids.append(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot_{i}_wheel_right")
            )
            self.lidar_site_ids.append(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"robot_{i}_lidar_site")
            )

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        # Map body IDs and geom IDs to robot index or obstacle/wall category
        self._geom_to_robot = np.full(self.model.ngeom, -1, dtype=np.int32)
        self.wheel_geom_ids: list[int] = []
        robot_body_set: dict[int, int] = {}
        wheel_body_set: set[int] = set()
        for i in range(self.NUM_ROBOTS):
            for b_name in (f"robot_{i}_base", f"robot_{i}_wheel_left", f"robot_{i}_wheel_right"):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b_name)
                if bid >= 0:
                    robot_body_set[bid] = i
                    if "wheel" in b_name:
                        wheel_body_set.add(bid)

        self._wall_geom_ids: set[int] = set()
        self._obs_geom_ids: set[int] = set()
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            if bid in robot_body_set:
                self._geom_to_robot[gid] = robot_body_set[bid]
                if bid in wheel_body_set and int(self.model.geom_group[gid]) == 3:
                    self.wheel_geom_ids.append(gid)
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("wall_"):
                self._wall_geom_ids.add(gid)
            elif gname.startswith("obs_"):
                self._obs_geom_ids.add(gid)

        self.base_floor_friction = self.model.geom_friction[self.floor_geom_id].copy()
        self.base_wheel_frictions = {
            gid: self.model.geom_friction[gid].copy() for gid in self.wheel_geom_ids
        }

        # Cache mocap obstacle IDs
        self.static_obs_mocap_ids = [
            int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_static_{k}")])
            for k in range(self.NUM_STATIC_OBS)
        ]
        self.dyn_obs_mocap_ids = [
            int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_dyn_{k}")])
            for k in range(self.NUM_DYN_OBS)
        ]

        # Raycast only collision geoms (groups 0, 1, 3)
        self._lidar_geomgroup = np.array([1, 1, 0, 1, 0, 0], dtype=np.uint8)
        self._lidar_angles = np.linspace(-math.pi, math.pi, self.NUM_LIDAR_RAYS, endpoint=False)

        # Action: (NUM_ROBOTS, 2) -> [v, omega] per robot
        low_act = np.tile([-self.MAX_LIN_VEL, -self.MAX_ANG_VEL], (self.NUM_ROBOTS, 1)).astype(np.float32)
        high_act = np.tile([self.MAX_LIN_VEL, self.MAX_ANG_VEL], (self.NUM_ROBOTS, 1)).astype(np.float32)
        self.action_space = spaces.Box(low=low_act, high=high_act, dtype=np.float32)

        # Per-robot obs: 36 LiDAR + 2 rel_goal_body + 2 odom twist + 3 odom pose + 3*6 neighbor states = 61
        self.obs_dim_per_robot = self.NUM_LIDAR_RAYS + 7 + self.NUM_NEAREST_NEIGHBORS * self.NEIGHBOR_FEAT_DIM
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.NUM_ROBOTS, self.obs_dim_per_robot),
            dtype=np.float32,
        )

        # Dynamic state buffers
        self.wheel_gain_mismatch = np.ones((self.NUM_ROBOTS, 2), dtype=np.float64)
        self.goals = np.zeros((self.NUM_ROBOTS, 2), dtype=np.float64)
        self.odom_poses = np.zeros((self.NUM_ROBOTS, 3), dtype=np.float64)
        self.odom_twists = np.zeros((self.NUM_ROBOTS, 2), dtype=np.float64)
        self._prev_true_poses = np.zeros((self.NUM_ROBOTS, 3), dtype=np.float64)
        self.static_obs_positions = np.zeros((self.NUM_STATIC_OBS, 2), dtype=np.float64)
        self.dyn_obs_positions = np.zeros((self.NUM_DYN_OBS, 2), dtype=np.float64)
        self.dyn_obs_velocities = np.zeros((self.NUM_DYN_OBS, 2), dtype=np.float64)
        self.dyn_obs_waypoints = np.zeros((self.NUM_DYN_OBS, 2), dtype=np.float64)
        self.dyn_obs_speeds = np.full(self.NUM_DYN_OBS, 0.45, dtype=np.float64)

        self.step_count = 0
        self._prev_goal_dists = np.zeros(self.NUM_ROBOTS, dtype=np.float64)
        self._prev_mean_goal_dist = 0.0
        self.waypoints_completed = np.zeros(self.NUM_ROBOTS, dtype=np.int32)
        self._renderer: mujoco.Renderer | None = None

    def _build_compiled_model(self) -> mujoco.MjModel:
        # attach 7 Waffle Pi models into the 12m x 12m arena via MjSpec
        scene_spec = mujoco.MjSpec.from_file(str(self.scene_xml_path))
        angles = np.linspace(0.0, 2.0 * math.pi, self.NUM_ROBOTS, endpoint=False)

        for i in range(self.NUM_ROBOTS):
            tb3 = mujoco.MjSpec.from_file(str(self.tb3_xml_path))
            # Tune wheel velocity actuators for crisp tracking up to 0.55 m/s (18 rad/s)
            for act in tb3.actuators:
                act.gainprm[0] = 0.35
                act.biasprm[2] = -0.35
                act.ctrlrange = [-18.0, 18.0]
                act.ctrllimited = True

            root_body = tb3.worldbody.first_body()
            accent = self.ROBOT_ACCENT_COLORS[i]

            # Distinct muted accent ID plate on rear deck + turret beacon cap
            root_body.add_geom(
                name="accent_plate",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[-0.064, 0.0, 0.112],
                size=[0.062, 0.062, 0.004],
                rgba=list(accent),
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
            )
            root_body.add_geom(
                name="beacon_cap",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[-0.049, 0.0, 0.156],
                size=[0.024, 0.006, 0.0],
                rgba=list(accent),
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
            )
            root_body.add_site(
                name="lidar_site",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[-0.049, 0.0, 0.138],
                size=[0.012, 0.012, 0.012],
                rgba=[0.15, 0.80, 0.85, 0.35],
                group=4,
            )

            ang = float(angles[i])
            sx = self.RING_RADIUS * math.cos(ang)
            sy = self.RING_RADIUS * math.sin(ang)
            syaw = _wrap_angle(ang + math.pi)
            frame = scene_spec.worldbody.add_frame(pos=[sx, sy, 0.0], quat=_yaw_to_quat(syaw).tolist())
            scene_spec.attach(tb3, frame=frame, prefix=f"robot_{i}_")

        return scene_spec.compile()

    def _apply_domain_randomization(self) -> None:
        floor_scale = float(self._rng.uniform(0.80, 1.15))
        self.model.geom_friction[self.floor_geom_id] = self.base_floor_friction * floor_scale
        for gid in self.wheel_geom_ids:
            wheel_scale = float(self._rng.uniform(0.85, 1.15))
            self.model.geom_friction[gid] = self.base_wheel_frictions[gid] * wheel_scale
        self.wheel_gain_mismatch = self._rng.uniform(0.95, 1.05, size=(self.NUM_ROBOTS, 2))

    def _is_clear_of_points(self, x: float, y: float, points: np.ndarray, min_dist: float) -> bool:
        if len(points) == 0:
            return True
        dists = np.linalg.norm(points - np.array([x, y]), axis=1)
        return bool(np.all(dists >= min_dist))

    def _init_obstacles(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> None:
        placed: list[np.ndarray] = []
        # 4 sparse static obstacles inside [-3.6, 3.6] with guaranteed clearance
        for k in range(self.NUM_STATIC_OBS):
            chosen = np.array([2.0 * math.cos(k * 1.57 + 0.78), 2.0 * math.sin(k * 1.57 + 0.78)], dtype=np.float64)
            for _ in range(80):
                cx = float(self._rng.uniform(-3.6, 3.6))
                cy = float(self._rng.uniform(-3.6, 3.6))
                if not self._is_clear_of_points(cx, cy, start_xy, 1.25):
                    continue
                if not self._is_clear_of_points(cx, cy, goal_xy, 1.25):
                    continue
                if placed and not self._is_clear_of_points(cx, cy, np.array(placed), 1.60):
                    continue
                chosen = np.array([cx, cy], dtype=np.float64)
                break
            placed.append(chosen)
            self.static_obs_positions[k] = chosen
            mid = self.static_obs_mocap_ids[k]
            z_h = 0.28 if k < 2 else 0.26
            self.data.mocap_pos[mid] = [chosen[0], chosen[1], z_h]
            self.data.mocap_quat[mid] = _yaw_to_quat(float(self._rng.uniform(-math.pi, math.pi)))

        # 3 dynamic moving obstacles patrolling smoothly in inner arena
        for k in range(self.NUM_DYN_OBS):
            chosen = np.array([1.2 * math.cos(k * 2.09), 1.2 * math.sin(k * 2.09)], dtype=np.float64)
            for _ in range(80):
                cx = float(self._rng.uniform(-3.2, 3.2))
                cy = float(self._rng.uniform(-3.2, 3.2))
                if not self._is_clear_of_points(cx, cy, start_xy, 1.25):
                    continue
                if not self._is_clear_of_points(cx, cy, self.static_obs_positions, 1.15):
                    continue
                if k > 0 and not self._is_clear_of_points(cx, cy, self.dyn_obs_positions[:k], 1.30):
                    continue
                chosen = np.array([cx, cy], dtype=np.float64)
                break
            self.dyn_obs_positions[k] = chosen
            self.dyn_obs_velocities[k] = np.zeros(2, dtype=np.float64)
            self.dyn_obs_waypoints[k] = self._sample_dyn_waypoint()
            self.dyn_obs_speeds[k] = float(self._rng.uniform(0.32, 0.50))
            mid = self.dyn_obs_mocap_ids[k]
            self.data.mocap_pos[mid] = [chosen[0], chosen[1], 0.36]
            self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

    def _sample_dyn_waypoint(self) -> np.ndarray:
        for _ in range(40):
            wx = float(self._rng.uniform(-4.0, 4.0))
            wy = float(self._rng.uniform(-4.0, 4.0))
            if self._is_clear_of_points(wx, wy, self.static_obs_positions, 1.0):
                return np.array([wx, wy], dtype=np.float64)
        return np.array([0.0, 0.0], dtype=np.float64)

    def _update_dynamic_obstacles(self) -> None:
        dt = self.control_dt
        for k in range(self.NUM_DYN_OBS):
            pos = self.dyn_obs_positions[k]
            to_wp = self.dyn_obs_waypoints[k] - pos
            dist_wp = float(np.linalg.norm(to_wp))
            if dist_wp < 0.50:
                self.dyn_obs_waypoints[k] = self._sample_dyn_waypoint()
                to_wp = self.dyn_obs_waypoints[k] - pos
                dist_wp = max(float(np.linalg.norm(to_wp)), 1e-6)

            desired = (to_wp / max(dist_wp, 1e-6)) * self.dyn_obs_speeds[k]
            repulsion = np.zeros(2, dtype=np.float64)

            for j in range(self.NUM_DYN_OBS):
                if j == k:
                    continue
                diff = pos - self.dyn_obs_positions[j]
                d = float(np.linalg.norm(diff))
                if 1e-4 < d < 1.35:
                    repulsion += (diff / d) * (1.35 - d) * 1.6

            for s_pos in self.static_obs_positions:
                diff = pos - s_pos
                d = float(np.linalg.norm(diff))
                if 1e-4 < d < 1.15:
                    repulsion += (diff / d) * (1.15 - d) * 2.5

            margin = self.ARENA_HALF_SIZE - 0.85
            if pos[0] > margin:
                repulsion[0] -= (pos[0] - margin) * 3.5
            elif pos[0] < -margin:
                repulsion[0] += (-margin - pos[0]) * 3.5
            if pos[1] > margin:
                repulsion[1] -= (pos[1] - margin) * 3.5
            elif pos[1] < -margin:
                repulsion[1] += (-margin - pos[1]) * 3.5

            target_vel = desired + repulsion
            spd = float(np.linalg.norm(target_vel))
            if spd > self.dyn_obs_speeds[k] * 1.25:
                target_vel *= (self.dyn_obs_speeds[k] * 1.25) / spd

            self.dyn_obs_velocities[k] = 0.80 * self.dyn_obs_velocities[k] + 0.20 * target_vel
            new_pos = np.clip(pos + self.dyn_obs_velocities[k] * dt, -5.2, 5.2)
            self.dyn_obs_positions[k] = new_pos
            mid = self.dyn_obs_mocap_ids[k]
            self.data.mocap_pos[mid] = [new_pos[0], new_pos[1], 0.36]

    def get_true_pose(self, robot_idx: int) -> np.ndarray:
        adr = self.robot_joint_qpos_adr[robot_idx]
        pos = self.data.qpos[adr : adr + 3]
        quat = self.data.qpos[adr + 3 : adr + 7]
        return np.array([float(pos[0]), float(pos[1]), _quat_to_yaw(quat)], dtype=np.float64)

    def get_true_twist(self, robot_idx: int) -> np.ndarray:
        v_adr = self.robot_joint_qvel_adr[robot_idx]
        vx, vy = float(self.data.qvel[v_adr]), float(self.data.qvel[v_adr + 1])
        omega = float(self.data.qvel[v_adr + 5])
        yaw = self.get_true_pose(robot_idx)[2]
        v_forward = vx * math.cos(yaw) + vy * math.sin(yaw)
        return np.array([v_forward, omega], dtype=np.float64)

    def get_lidar_scan(self, robot_idx: int, add_noise: bool = True) -> np.ndarray:
        site_id = self.lidar_site_ids[robot_idx]
        origin = self.data.site_xpos[site_id].copy()
        yaw = self.get_true_pose(robot_idx)[2]
        body_exclude = self.robot_body_ids[robot_idx]

        ranges = np.empty(self.NUM_LIDAR_RAYS, dtype=np.float64)
        geomid_out = np.zeros(1, dtype=np.int32)
        for k, rel_ang in enumerate(self._lidar_angles):
            world_ang = yaw + rel_ang
            direction = np.array([math.cos(world_ang), math.sin(world_ang), 0.0], dtype=np.float64)
            dist = mujoco.mj_ray(
                self.model,
                self.data,
                origin,
                direction,
                self._lidar_geomgroup,
                1,
                body_exclude,
                geomid_out,
            )
            if dist < 0.0 or dist > self.LIDAR_MAX_RANGE:
                ranges[k] = self.LIDAR_MAX_RANGE
            else:
                ranges[k] = dist

        if add_noise and self.lidar_noise_std > 0.0:
            ranges += self._rng.normal(0.0, self.lidar_noise_std, size=self.NUM_LIDAR_RAYS)
        return np.clip(ranges, 0.05, self.LIDAR_MAX_RANGE).astype(np.float32)

    def _update_odometry(self) -> None:
        for i in range(self.NUM_ROBOTS):
            curr = self.get_true_pose(i)
            prev = self._prev_true_poses[i]

            dx = curr[0] - prev[0]
            dy = curr[1] - prev[1]
            dyaw = _wrap_angle(curr[2] - prev[2])
            step_dist = math.hypot(dx, dy)

            self.odom_poses[i, 0] += dx + float(self._rng.normal(0.0, self.odom_pos_drift_std * (0.2 + step_dist * 4.0)))
            self.odom_poses[i, 1] += dy + float(self._rng.normal(0.0, self.odom_pos_drift_std * (0.2 + step_dist * 4.0)))
            self.odom_poses[i, 2] = _wrap_angle(
                self.odom_poses[i, 2] + dyaw + float(self._rng.normal(0.0, self.odom_yaw_drift_std * (0.2 + abs(dyaw) * 4.0)))
            )

            twist = self.get_true_twist(i)
            self.odom_twists[i, 0] = twist[0] + float(self._rng.normal(0.0, 0.01))
            self.odom_twists[i, 1] = twist[1] + float(self._rng.normal(0.0, 0.02))
            self._prev_true_poses[i] = curr

    def _get_observations(self) -> np.ndarray:
        obs = np.zeros((self.NUM_ROBOTS, self.obs_dim_per_robot), dtype=np.float32)
        poses = np.array([self.get_true_pose(i) for i in range(self.NUM_ROBOTS)], dtype=np.float64)
        world_vels = np.zeros((self.NUM_ROBOTS, 2), dtype=np.float64)
        for i in range(self.NUM_ROBOTS):
            v_adr = self.robot_joint_qvel_adr[i]
            world_vels[i] = [float(self.data.qvel[v_adr]), float(self.data.qvel[v_adr + 1])]

        for i in range(self.NUM_ROBOTS):
            scan = self.get_lidar_scan(i, add_noise=True)
            ox, oy, oyaw = self.odom_poses[i]
            gx, gy = self.goals[i]
            dx_w, dy_w = gx - ox, gy - oy
            cos_y, sin_y = math.cos(oyaw), math.sin(oyaw)
            rel_gx = cos_y * dx_w + sin_y * dy_w
            rel_gy = -sin_y * dx_w + cos_y * dy_w

            obs[i, : self.NUM_LIDAR_RAYS] = scan
            obs[i, self.NUM_LIDAR_RAYS : self.NUM_LIDAR_RAYS + 2] = [rel_gx, rel_gy]
            obs[i, self.NUM_LIDAR_RAYS + 2 : self.NUM_LIDAR_RAYS + 4] = self.odom_twists[i]
            obs[i, self.NUM_LIDAR_RAYS + 4 : self.NUM_LIDAR_RAYS + 7] = [ox, oy, oyaw]

            # Nearest 3 neighbors in robot_i's body frame: (bx, by, dvx, dvy, closing_speed, d_cpa)
            px, py, pyaw = poses[i]
            c_t, s_t = math.cos(pyaw), math.sin(pyaw)
            ego_v = float(self.odom_twists[i, 0])
            nbr_list: list[tuple[float, float, float, float, float, float, float]] = []
            for j in range(self.NUM_ROBOTS):
                if j == i:
                    continue
                ndx = poses[j, 0] - px
                ndy = poses[j, 1] - py
                dist = math.hypot(ndx, ndy)
                bx = c_t * ndx + s_t * ndy
                by = -s_t * ndx + c_t * ndy
                bvx = c_t * world_vels[j, 0] + s_t * world_vels[j, 1]
                bvy = -s_t * world_vels[j, 0] + c_t * world_vels[j, 1]
                dvx = bvx - ego_v
                dvy = bvy
                closing_speed = -(bx * dvx + by * dvy) / max(dist, 0.1)
                dv2 = dvx * dvx + dvy * dvy
                t_cpa = min(1.5, max(0.0, -(bx * dvx + by * dvy) / (dv2 + 1e-6))) if dv2 > 1e-6 else 0.0
                d_cpa = math.hypot(bx + dvx * t_cpa, by + dvy * t_cpa)
                nbr_list.append((dist, bx, by, dvx, dvy, closing_speed, d_cpa))
            nbr_list.sort(key=lambda item: item[0])

            base_idx = self.NUM_LIDAR_RAYS + 7
            for k in range(self.NUM_NEAREST_NEIGHBORS):
                s_idx = base_idx + k * self.NEIGHBOR_FEAT_DIM
                e_idx = s_idx + self.NEIGHBOR_FEAT_DIM
                if k < len(nbr_list):
                    _, bx, by, dvx, dvy, closing_speed, d_cpa = nbr_list[k]
                    obs[i, s_idx:e_idx] = [bx, by, dvx, dvy, closing_speed, d_cpa]
                else:
                    obs[i, s_idx:e_idx] = [8.0, 0.0, 0.0, 0.0, 0.0, 8.0]

        return obs

    def _apply_diff_drive_commands(self, actions: np.ndarray) -> None:
        cmds = np.asarray(actions, dtype=np.float64).reshape(self.NUM_ROBOTS, 2)
        half_track = 0.5 * self.WHEEL_TRACK
        for i in range(self.NUM_ROBOTS):
            v = float(np.clip(cmds[i, 0], -self.MAX_LIN_VEL, self.MAX_LIN_VEL))
            omega = float(np.clip(cmds[i, 1], -self.MAX_ANG_VEL, self.MAX_ANG_VEL))

            w_left = ((v - half_track * omega) / self.WHEEL_RADIUS) * self.wheel_gain_mismatch[i, 0]
            w_right = ((v + half_track * omega) / self.WHEEL_RADIUS) * self.wheel_gain_mismatch[i, 1]

            self.data.ctrl[self.left_act_ids[i]] = np.clip(w_left, -18.0, 18.0)
            self.data.ctrl[self.right_act_ids[i]] = np.clip(w_right, -18.0, 18.0)

    def _sample_valid_point(
        self,
        existing_points: np.ndarray | None = None,
        min_point_dist: float = 1.2,
        min_obs_dist: float = 0.9,
        anchor_xy: np.ndarray | None = None,
        min_anchor_dist: float = 0.0,
    ) -> np.ndarray:
        # sample collision-free point in [-5, 5]
        for _ in range(120):
            x = float(self._rng.uniform(-5.0, 5.0))
            y = float(self._rng.uniform(-5.0, 5.0))
            pt = np.array([x, y], dtype=np.float64)
            if anchor_xy is not None and float(np.linalg.norm(pt - anchor_xy)) < min_anchor_dist:
                continue
            if not self._is_clear_of_points(x, y, self.static_obs_positions, min_obs_dist):
                continue
            if existing_points is not None and len(existing_points) > 0:
                if not self._is_clear_of_points(x, y, existing_points, min_point_dist):
                    continue
            return pt
        return np.array([float(self._rng.uniform(-4.8, 4.8)), float(self._rng.uniform(-4.8, 4.8))], dtype=np.float64)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self._apply_domain_randomization()

        # First place static & dynamic obstacles cleanly, then sample diverse starts & goals
        self._init_obstacles(np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64))

        start_list: list[np.ndarray] = []
        goal_list: list[np.ndarray] = []
        for i in range(self.NUM_ROBOTS):
            existing_starts = np.array(start_list) if start_list else None
            s_xy = self._sample_valid_point(existing_starts, min_point_dist=1.20, min_obs_dist=0.90)
            start_list.append(s_xy)

            g_xy = self._sample_valid_point(
                existing_points=np.array(goal_list) if goal_list else None,
                min_point_dist=1.0,
                min_obs_dist=0.90,
                anchor_xy=s_xy,
                min_anchor_dist=2.8,
            )
            goal_list.append(g_xy)

            syaw = math.atan2(float(g_xy[1] - s_xy[1]), float(g_xy[0] - s_xy[0])) + float(
                self._rng.uniform(-0.35, 0.35)
            )
            syaw = _wrap_angle(syaw)

            adr = self.robot_joint_qpos_adr[i]
            self.data.qpos[adr : adr + 3] = [float(s_xy[0]), float(s_xy[1]), 0.0]
            self.data.qpos[adr + 3 : adr + 7] = _yaw_to_quat(syaw)

            self.goals[i] = g_xy
            self._prev_true_poses[i] = np.array([float(s_xy[0]), float(s_xy[1]), syaw], dtype=np.float64)
            self.odom_poses[i] = np.array([float(s_xy[0]), float(s_xy[1]), syaw], dtype=np.float64)
            self.odom_twists[i] = np.zeros(2, dtype=np.float64)

        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        true_poses = np.array([self.get_true_pose(i) for i in range(self.NUM_ROBOTS)], dtype=np.float64)
        self._prev_goal_dists = np.linalg.norm(true_poses[:, :2] - self.goals, axis=1)
        self._prev_mean_goal_dist = float(np.mean(self._prev_goal_dists))
        self.waypoints_completed = np.zeros(self.NUM_ROBOTS, dtype=np.int32)

        obs = self._get_observations()
        info = self._build_info()
        return obs, info

    def _compute_collisions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # split non-floor contacts into robot, obstacle, and wall collisions
        robot_col = np.zeros(self.NUM_ROBOTS, dtype=bool)
        obs_col = np.zeros(self.NUM_ROBOTS, dtype=bool)
        wall_col = np.zeros(self.NUM_ROBOTS, dtype=bool)

        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            if con.dist > 0.004:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self.floor_geom_id or g2 == self.floor_geom_id:
                continue

            r1 = int(self._geom_to_robot[g1])
            r2 = int(self._geom_to_robot[g2])
            if r1 >= 0 and r2 >= 0 and r1 != r2:
                robot_col[r1] = True
                robot_col[r2] = True
            elif r1 >= 0 and r2 < 0:
                if g2 in self._wall_geom_ids:
                    wall_col[r1] = True
                elif g2 in self._obs_geom_ids:
                    obs_col[r1] = True
            elif r2 >= 0 and r1 < 0:
                if g1 in self._wall_geom_ids:
                    wall_col[r2] = True
                elif g1 in self._obs_geom_ids:
                    obs_col[r2] = True

        return robot_col, obs_col, wall_col

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        cmds = np.asarray(action, dtype=np.float64).reshape(self.NUM_ROBOTS, 2).copy()

        self._apply_diff_drive_commands(cmds)
        self._update_dynamic_obstacles()

        for _ in range(self.sim_substeps):
            mujoco.mj_step(self.model, self.data)

        self._update_odometry()
        self.step_count += 1

        robot_col, obs_col, wall_col = self._compute_collisions()
        any_col = robot_col | obs_col | wall_col
        min_lidars = np.array(
            [float(np.min(self.get_lidar_scan(i, add_noise=False))) for i in range(self.NUM_ROBOTS)],
            dtype=np.float64,
        )

        true_poses = np.array([self.get_true_pose(i) for i in range(self.NUM_ROBOTS)], dtype=np.float64)
        true_twists = np.array([self.get_true_twist(i) for i in range(self.NUM_ROBOTS)], dtype=np.float64)
        active_moving = np.abs(true_twists[:, 0]) >= 0.08
        goal_dists = np.linalg.norm(true_poses[:, :2] - self.goals, axis=1)
        curr_mean_goal_dist = float(np.mean(goal_dists))
        team_progress = self._prev_mean_goal_dist - curr_mean_goal_dist

        per_robot_rewards = np.zeros(self.NUM_ROBOTS, dtype=np.float32)
        for i in range(self.NUM_ROBOTS):
            indiv_progress = float(self._prev_goal_dists[i] - goal_dists[i])
            r = 4.0 * indiv_progress + 1.0 * team_progress - 0.015 - 0.005 * abs(float(cmds[i, 1]))
            if abs(float(true_twists[i, 0])) < 0.08 and goal_dists[i] > 0.45:
                r -= 0.06
            if min_lidars[i] < 0.45:
                r -= 0.35 * (0.45 - float(min_lidars[i]))
            if robot_col[i]:
                r -= 8.0
            elif obs_col[i] or wall_col[i]:
                r -= 5.0
            if goal_dists[i] < 0.35:
                r += 15.0
                self.waypoints_completed[i] += 1
                new_goal = self._sample_valid_point(
                    min_obs_dist=0.90,
                    anchor_xy=true_poses[i, :2],
                    min_anchor_dist=2.8,
                )
                self.goals[i] = new_goal
                goal_dists[i] = float(np.linalg.norm(true_poses[i, :2] - new_goal))
            per_robot_rewards[i] = float(r)

        self._prev_goal_dists = goal_dists
        self._prev_mean_goal_dist = float(np.mean(goal_dists))

        obs = self._get_observations()
        info = self._build_info(
            per_robot_rewards=per_robot_rewards,
            robot_collisions=robot_col,
            obstacle_collisions=obs_col,
            wall_collisions=wall_col,
            min_lidars=min_lidars,
            active_moving=active_moving,
        )
        reward = float(np.mean(per_robot_rewards))
        terminated = False
        truncated = bool(self.step_count >= self.max_episode_steps)
        return obs, reward, terminated, truncated, info

    def _build_info(
        self,
        per_robot_rewards: np.ndarray | None = None,
        robot_collisions: np.ndarray | None = None,
        obstacle_collisions: np.ndarray | None = None,
        wall_collisions: np.ndarray | None = None,
        min_lidars: np.ndarray | None = None,
        active_moving: np.ndarray | None = None,
    ) -> dict[str, Any]:
        true_poses = np.array([self.get_true_pose(i) for i in range(self.NUM_ROBOTS)], dtype=np.float64)
        goal_dists = np.linalg.norm(true_poses[:, :2] - self.goals, axis=1)
        if per_robot_rewards is None:
            per_robot_rewards = np.zeros(self.NUM_ROBOTS, dtype=np.float32)
        if robot_collisions is None:
            robot_collisions = np.zeros(self.NUM_ROBOTS, dtype=bool)
        if obstacle_collisions is None:
            obstacle_collisions = np.zeros(self.NUM_ROBOTS, dtype=bool)
        if wall_collisions is None:
            wall_collisions = np.zeros(self.NUM_ROBOTS, dtype=bool)
        if min_lidars is None:
            min_lidars = np.array(
                [float(np.min(self.get_lidar_scan(i, add_noise=False))) for i in range(self.NUM_ROBOTS)],
                dtype=np.float64,
            )
        if active_moving is None:
            active_moving = np.ones(self.NUM_ROBOTS, dtype=bool)
        any_col = robot_collisions | obstacle_collisions | wall_collisions
        return {
            "true_poses": true_poses,
            "odom_poses": self.odom_poses.copy(),
            "goals": self.goals.copy(),
            "goal_distances": goal_dists,
            "static_obs_positions": self.static_obs_positions.copy(),
            "dyn_obs_positions": self.dyn_obs_positions.copy(),
            "step_count": self.step_count,
            "per_robot_rewards": per_robot_rewards,
            "per_robot_collisions": any_col,
            "per_robot_robot_collisions": robot_collisions,
            "per_robot_obstacle_collisions": obstacle_collisions,
            "per_robot_wall_collisions": wall_collisions,
            "per_robot_waypoints": self.waypoints_completed.copy(),
            "per_robot_active_moving": active_moving,
            "per_robot_min_lidar": min_lidars,
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=720, width=960)
            self._renderer.update_scene(self.data, camera="angled_overview")
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
