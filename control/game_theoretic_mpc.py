from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class MPCConfig:
    # receding-horizon MPC parameters for TurtleBot3 Waffle Pi

    horizon_steps: int = 14
    dt_mpc: float = 0.05
    dt_control: float = 0.05
    max_lin_vel: float = 0.55
    min_lin_vel: float = -0.15
    max_ang_vel: float = 2.20
    max_lin_accel: float = 1.80
    max_ang_accel: float = 5.50
    arena_half_size: float = 6.0
    wall_margin: float = 0.42
    robot_radius: float = 0.21
    obs_buffer: float = 0.48
    obs_hard_dist: float = 0.30
    nbr_buffer: float = 0.85
    nbr_hard_dist: float = 0.44
    num_lidar_rays: int = 36
    lidar_max_range: float = 8.0


class GameTheoreticMPC:
    # 14-step differential-drive MPC with TTCA neighbor yielding and RL tactical weights

    def __init__(self, config: MPCConfig | None = None, **kwargs: float) -> None:
        self.cfg = config if config is not None else MPCConfig(**kwargs)
        self._lidar_angles = np.linspace(-math.pi, math.pi, self.cfg.num_lidar_rays, endpoint=False)
        self._cos_lidar = np.cos(self._lidar_angles)
        self._sin_lidar = np.sin(self._lidar_angles)

        v_fracs = np.array([0.0, 0.22, 0.48, 0.75, 1.0], dtype=np.float64)
        w_fracs = np.array([-1.0, -0.82, -0.60, -0.38, -0.18, 0.0, 0.18, 0.38, 0.60, 0.82, 1.0], dtype=np.float64)
        vv, ww = np.meshgrid(v_fracs * self.cfg.max_lin_vel, w_fracs * self.cfg.max_ang_vel, indexing="ij")
        rev_v = np.array([-0.15, -0.15, -0.15], dtype=np.float64)
        rev_w = np.array([-1.5, 0.0, 1.5], dtype=np.float64)
        self._cand_v = np.concatenate([vv.reshape(-1), rev_v])
        self._cand_w = np.concatenate([ww.reshape(-1), rev_w])
        self._n_cand = len(self._cand_v)

    def solve(
        self,
        obs_row: np.ndarray,
        tactical_params: np.ndarray | None = None,
        game_theoretic: bool = True,
        return_trajectory: bool = False,
    ) -> tuple[float, float] | tuple[float, float, np.ndarray]:
        # solve for (v_cmd, omega_cmd) from a 61-dim robot observation
        cfg = self.cfg
        obs = np.asarray(obs_row, dtype=np.float64)
        n_rays = cfg.num_lidar_rays

        scan = obs[:n_rays]
        rel_gx, rel_gy = float(obs[n_rays]), float(obs[n_rays + 1])
        v_curr, w_curr = float(obs[n_rays + 2]), float(obs[n_rays + 3])
        ox, oy, oyaw = float(obs[n_rays + 4]), float(obs[n_rays + 5]), float(obs[n_rays + 6])
        nbr_flat = obs[n_rays + 7 : n_rays + 25].reshape(3, 6)

        goal_dist = math.hypot(rel_gx, rel_gy)
        if goal_dist < 0.35:
            if return_trajectory:
                return 0.0, 0.0, np.tile([ox, oy], (cfg.horizon_steps + 1, 1))
            return 0.0, 0.0

        if tactical_params is not None and game_theoretic:
            tp = np.clip(np.asarray(tactical_params, dtype=np.float64), -1.0, 1.0)
            cruise_scale = 0.675 + 0.325 * float(tp[0])   # [0.35, 1.00]
            passing_bias = float(tp[1])                    # [-1.0, 1.0]
            coop_weight = 1.35 + 1.15 * float(tp[2])      # [0.20, 2.50]
        elif game_theoretic:
            cruise_scale = 0.88
            passing_bias = 0.25
            coop_weight = 1.35
        else:
            cruise_scale = 0.85
            passing_bias = 0.0
            coop_weight = 0.65

        v_lo = max(cfg.min_lin_vel, v_curr - cfg.max_lin_accel * cfg.dt_control)
        v_hi = min(cfg.max_lin_vel, v_curr + cfg.max_lin_accel * cfg.dt_control)
        w_lo = max(-cfg.max_ang_vel, w_curr - cfg.max_ang_accel * cfg.dt_control)
        w_hi = min(cfg.max_ang_vel, w_curr + cfg.max_ang_accel * cfg.dt_control)

        cmd_v0 = np.clip(self._cand_v, v_lo, v_hi)
        cmd_w0 = np.clip(self._cand_w, w_lo, w_hi)

        # rollout N=14 steps at 20 Hz
        N = cfg.horizon_steps
        dt = cfg.dt_mpc
        x = np.zeros((self._n_cand, N), dtype=np.float64)
        y = np.zeros((self._n_cand, N), dtype=np.float64)
        th = np.zeros((self._n_cand, N), dtype=np.float64)

        cur_x = np.zeros(self._n_cand, dtype=np.float64)
        cur_y = np.zeros(self._n_cand, dtype=np.float64)
        cur_th = np.zeros(self._n_cand, dtype=np.float64)
        cur_v = cmd_v0.copy()
        cur_w = cmd_w0.copy()
        dv_step = cfg.max_lin_accel * dt
        dw_step = cfg.max_ang_accel * dt

        for k in range(N):
            if k > 0:
                cur_v = np.clip(self._cand_v, cur_v - dv_step, cur_v + dv_step)
                cur_w = np.clip(self._cand_w, cur_w - dw_step, cur_w + dw_step)
            cur_x = cur_x + cur_v * np.cos(cur_th) * dt
            cur_y = cur_y + cur_v * np.sin(cur_th) * dt
            cur_th = cur_th + cur_w * dt
            x[:, k] = cur_x
            y[:, k] = cur_y
            th[:, k] = cur_th

        cand_v = self._cand_v
        cand_w = self._cand_w

        # goal tracking, speed preference, and anti-stagnation cost
        dx_goal = rel_gx - x[:, -1]
        dy_goal = rel_gy - y[:, -1]
        term_dist = np.hypot(dx_goal, dy_goal)

        goal_heading = math.atan2(rel_gy, rel_gx)
        heading_err = np.arctan2(np.sin(goal_heading - th[:, -1]), np.cos(goal_heading - th[:, -1]))
        target_v = min(cfg.max_lin_vel * cruise_scale, goal_dist / (N * dt))

        cost = (
            4.2 * term_dist
            + 0.60 * np.abs(heading_err)
            + 0.70 * (cand_v - target_v) ** 2
            + 0.05 * (cand_v - v_curr) ** 2
            + 0.015 * (cand_w - w_curr) ** 2
            + 0.008 * (cand_w ** 2)
        )
        if goal_dist > 0.45:
            # exempt in-place turns; penalize near-stationary non-evasive commands
            near_stat = (np.abs(cmd_v0) < 0.06) & (np.abs(cmd_w0) < 0.25)
            slow_non_turn = (np.abs(cmd_v0) < 0.12) & (np.abs(cmd_w0) < 0.50)
            cost += 1.50 * near_stat + 1.00 * slow_non_turn

        # perimeter wall barrier in world frame
        cos_o, sin_o = math.cos(oyaw), math.sin(oyaw)
        wx = ox + cos_o * x - sin_o * y
        wy = oy + sin_o * x + cos_o * y
        wall_limit = cfg.arena_half_size - cfg.wall_margin
        wall_pen = np.maximum(0.0, np.abs(wx) - wall_limit) + np.maximum(0.0, np.abs(wy) - wall_limit)
        cost += 45.0 * np.sum(wall_pen ** 2 + 0.6 * wall_pen, axis=1)

        # lidar obstacle barrier in body frame
        hit_mask = scan < (cfg.lidar_max_range - 0.15)
        front_mask = self._cos_lidar > 0.25
        min_front_lidar = float(np.min(scan[front_mask])) if np.any(front_mask) else cfg.lidar_max_range
        if min_front_lidar < 0.65:
            straight_factor = np.maximum(0.0, 1.0 - np.abs(cand_w) / (0.65 * cfg.max_ang_vel))
            cost += 4.0 * (0.65 - min_front_lidar) * straight_factor * np.maximum(0.0, cand_v / max(cfg.max_lin_vel, 1e-4))

        if np.any(hit_mask):
            obs_x = scan[hit_mask] * self._cos_lidar[hit_mask]
            obs_y = scan[hit_mask] * self._sin_lidar[hit_mask]
            d2 = (x[:, :, None] - obs_x[None, None, :]) ** 2 + (y[:, :, None] - obs_y[None, None, :]) ** 2
            min_d = np.sqrt(np.min(d2, axis=2))
            d_init_obs = float(np.min(scan[hit_mask]))
            soft_pen = np.maximum(0.0, cfg.obs_buffer - min_d)
            hard_pen = np.maximum(0.0, cfg.obs_hard_dist - min_d)
            if d_init_obs < cfg.obs_hard_dist:
                dec_mask = min_d < (d_init_obs - 0.005)
                hard_active = (hard_pen > 0.0) & dec_mask
            else:
                hard_active = hard_pen > 0.0
            cost += 8.0 * np.sum(soft_pen ** 2, axis=1) + 120.0 * np.sum(hard_active, axis=1) + 45.0 * np.sum(hard_pen * hard_active, axis=1)

        # neighbor interaction cost with TTCA and right-hand symmetry breaking
        t_steps = (np.arange(1, N + 1, dtype=np.float64) * dt)[None, :]
        for j in range(3):
            nx, ny = float(nbr_flat[j, 0]), float(nbr_flat[j, 1])
            dvx, dvy = float(nbr_flat[j, 2]), float(nbr_flat[j, 3])
            closing_spd, d_cpa = float(nbr_flat[j, 4]), float(nbr_flat[j, 5])
            ndist = math.hypot(nx, ny)
            if ndist > 5.0:
                continue

            # reconstruct neighbor velocity in body frame
            nvx = dvx + v_curr
            nvy = dvy

            if game_theoretic:
                inv_d = 1.0 / max(ndist, 0.35)
                yield_speed = 0.24 * min(1.5, inv_d)
                yield_vx = (nx * inv_d) * yield_speed
                yield_vy = (ny * inv_d) * yield_speed
                pred_nx = nx + (nvx + yield_vx) * t_steps
                pred_ny = ny + (nvy + yield_vy) * t_steps
            else:
                pred_nx = nx + nvx * t_steps
                pred_ny = ny + nvy * t_steps

            nbr_d = np.hypot(x - pred_nx, y - pred_ny)
            soft_nbr = np.maximum(0.0, cfg.nbr_buffer - nbr_d)
            hard_nbr = np.maximum(0.0, cfg.nbr_hard_dist - nbr_d)
            if ndist < cfg.nbr_hard_dist:
                dec_nbr = nbr_d < (ndist - 0.005)
                hard_nbr_active = (hard_nbr > 0.0) & dec_nbr
            else:
                hard_nbr_active = hard_nbr > 0.0

            # scale cost by closing speed and predicted closest approach
            ttca_mult = 1.0
            if game_theoretic and closing_spd > 0.05 and d_cpa < 1.1:
                ttca_mult = 1.0 + min(1.5, closing_spd * (1.1 - d_cpa))

            cost += coop_weight * ttca_mult * (
                7.5 * np.sum(soft_nbr ** 2, axis=1) + 110.0 * np.sum(hard_nbr_active, axis=1) + 40.0 * np.sum(hard_nbr * hard_nbr_active, axis=1)
            )

            if game_theoretic and 0.0 < nx < 2.6 and abs(ny) < 1.2:
                cost -= 0.35 * passing_bias * np.sign(y[:, -1] - ny)
                # keep right when passing oncoming robots
                cost += 0.32 * np.maximum(0.0, y[:, -1] + 0.15)

        best_idx = int(np.argmin(cost))
        best_v = float(cmd_v0[best_idx])
        best_w = float(cmd_w0[best_idx])

        if return_trajectory:
            traj_world = np.zeros((N + 1, 2), dtype=np.float64)
            traj_world[0] = [ox, oy]
            traj_world[1:, 0] = wx[best_idx]
            traj_world[1:, 1] = wy[best_idx]
            return best_v, best_w, traj_world

        return best_v, best_w
