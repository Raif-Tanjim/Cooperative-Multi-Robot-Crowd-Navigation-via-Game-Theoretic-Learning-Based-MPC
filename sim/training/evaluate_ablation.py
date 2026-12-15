from __future__ import annotations

import argparse
from collections import deque
import sys
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from stable_baselines3 import PPO

from control.game_theoretic_mpc import GameTheoreticMPC
from sim.envs.multi_robot_env import MultiRobotCrowdEnv


ROBOT_COLORS_RGBA = (
    np.array([0.24, 0.45, 0.68, 0.55], dtype=np.float32),
    np.array([0.24, 0.54, 0.48, 0.55], dtype=np.float32),
    np.array([0.70, 0.34, 0.28, 0.55], dtype=np.float32),
    np.array([0.72, 0.56, 0.24, 0.55], dtype=np.float32),
    np.array([0.46, 0.40, 0.62, 0.55], dtype=np.float32),
    np.array([0.45, 0.54, 0.32, 0.55], dtype=np.float32),
    np.array([0.36, 0.56, 0.64, 0.55], dtype=np.float32),
)


class _NumpyActorPolicy:
    # fallback numpy inference for exported PPO weights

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

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        h = np.tanh(obs @ self.w0.T + self.b0)
        h = np.tanh(h @ self.w1.T + self.b1)
        act = np.clip(h @ self.w_out.T + self.b_out, self.low, self.high)
        return act.astype(np.float32), None


def _load_policy(model_path: Path) -> Any:
    if model_path.is_file():
        return PPO.load(str(model_path), device="cpu")
    npz_path = model_path.with_name(model_path.stem + "_actor.npz")
    if npz_path.is_file():
        return _NumpyActorPolicy(npz_path)
    raise FileNotFoundError(f"Could not find trained model at {model_path} or {npz_path}")


def _save_frames_as_video(frames: list[np.ndarray], out_base: Path, fps: int = 20) -> Path | None:
    if not frames:
        return None
    out_base.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v3 as iio

        mp4_path = out_base.with_suffix(".mp4")
        iio.imwrite(str(mp4_path), np.stack(frames, axis=0), fps=fps)
        return mp4_path
    except Exception:
        pass
    try:
        from PIL import Image

        gif_path = out_base.with_suffix(".gif")
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(1000.0 / fps)),
            loop=0,
        )
        return gif_path
    except Exception as exc:
        print(f"[evaluate_ablation] Warning: could not save video ({exc}).")
        return None


def _configure_viewer_camera(viewer: Any) -> None:
    viewer.cam.lookat[:] = [0.0, 0.0, 0.1]
    viewer.cam.distance = 16.5
    viewer.cam.elevation = -42.0
    viewer.cam.azimuth = 115.0


def _update_user_overlays(
    viewer: Any,
    env: MultiRobotCrowdEnv,
    trails: list[deque[tuple[float, float]]],
    mpc_arcs: list[np.ndarray | None],
) -> None:
    # draw trajectory trails, goal markers, and predicted MPC arcs in viewer
    scn = viewer.user_scn
    scn.ngeom = 0
    identity_mat = np.eye(3, dtype=np.float64).flatten()
    num_robots = MultiRobotCrowdEnv.NUM_ROBOTS

    # 1. Subtle floor target markers
    for i in range(num_robots):
        if scn.ngeom >= scn.maxgeom:
            return
        gx, gy = float(env.goals[i, 0]), float(env.goals[i, 1])
        goal_rgba = ROBOT_COLORS_RGBA[i].copy()
        goal_rgba[3] = 0.35
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.16, 0.002, 0.0], dtype=np.float64),
            np.array([gx, gy, 0.006], dtype=np.float64),
            identity_mat,
            goal_rgba,
        )
        scn.ngeom += 1

    # 2. Trajectory trails
    for i in range(num_robots):
        pts = list(trails[i])
        if len(pts) < 2:
            continue
        rgba = ROBOT_COLORS_RGBA[i]
        for k in range(len(pts) - 1):
            if scn.ngeom >= scn.maxgeom:
                return
            p0 = np.array([pts[k][0], pts[k][1], 0.02], dtype=np.float64)
            p1 = np.array([pts[k + 1][0], pts[k + 1][1], 0.02], dtype=np.float64)
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), identity_mat, rgba
            )
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 1.8, p0, p1)
            scn.ngeom += 1

    # 3. Predicted MPC horizon arcs
    arc_rgba_base = np.array([0.85, 0.90, 0.96, 0.45], dtype=np.float32)
    for i in range(num_robots):
        arc = mpc_arcs[i]
        if arc is None or len(arc) < 2:
            continue
        for k in range(len(arc) - 1):
            if scn.ngeom >= scn.maxgeom:
                return
            p0 = np.array([arc[k, 0], arc[k, 1], 0.05], dtype=np.float64)
            p1 = np.array([arc[k + 1, 0], arc[k + 1, 1], 0.05], dtype=np.float64)
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), identity_mat, arc_rgba_base
            )
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 1.5, p0, p1)
            scn.ngeom += 1


def _evaluate_method(
    method_name: str,
    mode_key: str,
    model: Any | None,
    mpc: GameTheoreticMPC | None,
    game_theoretic: bool,
    n_episodes: int = 20,
    max_steps: int = 800,
    base_seed: int = 42,
    render: bool = False,
    loop: bool = False,
    slowmo: float = 1.0,
    hold_open_on_finish: bool = True,
    save_video: bool = False,
    video_dir: Path | None = None,
) -> dict[str, float]:
    env = MultiRobotCrowdEnv(
        render_mode="rgb_array" if save_video else None,
        max_episode_steps=max_steps,
        seed=base_seed,
    )
    num_robots = MultiRobotCrowdEnv.NUM_ROBOTS

    total_robot_episodes = n_episodes * num_robots
    total_waypoints = 0
    total_moving_steps = 0
    total_robot_steps = 0
    robot_col_any = 0
    robot_col_robot = 0
    robot_col_obs = 0
    robot_col_wall = 0
    min_clearances: list[float] = []
    video_frames: list[np.ndarray] = []

    viewer_ctx = None
    if render:
        try:
            import mujoco.viewer

            viewer_ctx = mujoco.viewer.launch_passive(env.model, env.data)
            _configure_viewer_camera(viewer_ctx)
            print(f"[evaluate_ablation] Opened MuJoCo 3D viewer for '{method_name}' (slowmo={slowmo:.2f}x).")
        except Exception as exc:
            print(f"[evaluate_ablation] Could not open 3D viewer ({exc}); continuing headless.")

    step_wall_dt = env.control_dt / max(float(slowmo), 1e-3)

    try:
        ep = 0
        while True:
            if not (render and loop) and ep >= n_episodes:
                break
            if viewer_ctx is not None and not viewer_ctx.is_running():
                break
            obs, _ = env.reset(seed=base_seed + ep)
            trails = [deque(maxlen=14) for _ in range(num_robots)]
            for i in range(num_robots):
                p = env.get_true_pose(i)
                trails[i].append((float(p[0]), float(p[1])))
            mpc_arcs: list[np.ndarray | None] = [None] * num_robots

            if viewer_ctx is not None:
                _update_user_overlays(viewer_ctx, env, trails, mpc_arcs)
                viewer_ctx.sync()

            ep_col_any = np.zeros(num_robots, dtype=bool)
            ep_col_robot = np.zeros(num_robots, dtype=bool)
            ep_col_obs = np.zeros(num_robots, dtype=bool)
            ep_col_wall = np.zeros(num_robots, dtype=bool)
            ep_min_clearance = np.full(num_robots, np.inf, dtype=np.float64)
            ep_waypoints = np.zeros(num_robots, dtype=np.int32)

            for step_idx in range(1, max_steps + 1):
                t_start = time.perf_counter()
                if viewer_ctx is not None and not viewer_ctx.is_running():
                    break

                actions = np.zeros((num_robots, 2), dtype=np.float32)
                if mpc is not None:
                    tactical = None
                    if model is not None:
                        tactical, _ = model.predict(obs, deterministic=True)
                    for i in range(num_robots):
                        tp = tactical[i] if tactical is not None else None
                        if render:
                            v_c, w_c, arc = mpc.solve(
                                obs[i], tactical_params=tp, game_theoretic=game_theoretic, return_trajectory=True
                            )
                            mpc_arcs[i] = arc
                        else:
                            v_c, w_c = mpc.solve(
                                obs[i], tactical_params=tp, game_theoretic=game_theoretic, return_trajectory=False
                            )
                        actions[i] = [v_c, w_c]
                else:
                    raw_actions, _ = model.predict(obs, deterministic=True)
                    actions = np.asarray(raw_actions, dtype=np.float32).reshape(num_robots, 2)

                obs, _r, terminated, truncated, info = env.step(actions)
                ep_col_any |= info["per_robot_collisions"]
                ep_col_robot |= info["per_robot_robot_collisions"]
                ep_col_obs |= info["per_robot_obstacle_collisions"]
                ep_col_wall |= info["per_robot_wall_collisions"]
                ep_min_clearance = np.minimum(ep_min_clearance, info["per_robot_min_lidar"])
                ep_waypoints = info["per_robot_waypoints"]
                total_moving_steps += int(np.sum(info["per_robot_active_moving"]))
                total_robot_steps += num_robots

                if step_idx % 5 == 0:
                    for i in range(num_robots):
                        p = env.get_true_pose(i)
                        trails[i].append((float(p[0]), float(p[1])))

                if viewer_ctx is not None:
                    _update_user_overlays(viewer_ctx, env, trails, mpc_arcs)
                    viewer_ctx.sync()
                    elapsed = time.perf_counter() - t_start
                    remaining = step_wall_dt - elapsed
                    if remaining > 0.0:
                        time.sleep(remaining)

                if save_video and ep == 0 and step_idx % 3 == 0:
                    frame = env.render()
                    if frame is not None:
                        video_frames.append(frame)

                if terminated or truncated:
                    break

            total_waypoints += int(np.sum(ep_waypoints))
            robot_col_any += int(np.sum(ep_col_any))
            robot_col_robot += int(np.sum(ep_col_robot))
            robot_col_obs += int(np.sum(ep_col_obs))
            robot_col_wall += int(np.sum(ep_col_wall))
            for i in range(num_robots):
                min_clearances.append(float(ep_min_clearance[i]))
            ep += 1

        if viewer_ctx is not None and hold_open_on_finish and viewer_ctx.is_running():
            print("Simulation finished. Close the MuJoCo viewer window to exit.", flush=True)
            while viewer_ctx.is_running():
                viewer_ctx.sync()
                time.sleep(0.02)
    finally:
        if viewer_ctx is not None:
            try:
                viewer_ctx.close()
            except Exception:
                pass
        env.close()

    if save_video and video_frames and video_dir is not None:
        saved_path = _save_frames_as_video(video_frames, video_dir / f"demo_{mode_key}", fps=10)
        if saved_path is not None:
            print(f"[evaluate_ablation] Saved video demo to {saved_path}")

    denom = max(1, ep * num_robots)
    return {
        "method": method_name,
        "avg_waypoints": float(total_waypoints) / denom,
        "active_moving_pct": 100.0 * total_moving_steps / max(1, total_robot_steps),
        "collision_rate": 100.0 * robot_col_any / denom,
        "col_robot": 100.0 * robot_col_robot / denom,
        "col_obs": 100.0 * robot_col_obs / denom,
        "col_wall": 100.0 * robot_col_wall / denom,
        "min_clearance": float(np.mean(min_clearances)) if min_clearances else 0.0,
    }


def _plot_ablation(results: list[dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    methods = [r["method"] for r in results]
    colors = ["#546e7a", "#e53935", "#1e88e5"]

    fig, axes = plt.subplots(1, 5, figsize=(19, 4.4), dpi=140)
    short_labels = ["Std MPC", "Pure PPO", "GT-LMPC"]

    # 1. Avg Waypoints / Robot
    vals = [r["avg_waypoints"] for r in results]
    bars = axes[0].bar(range(len(methods)), vals, color=colors, width=0.55)
    axes[0].set_title("Avg Waypoints / Robot", fontsize=10, fontweight="bold")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.02 + 0.02, f"{v:.2f}", ha="center", fontsize=8.5)

    # 2. Active Moving %
    vals = [r["active_moving_pct"] for r in results]
    bars = axes[1].bar(range(len(methods)), vals, color=colors, width=0.55)
    axes[1].set_title("Active Moving (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 108)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() * 0.5, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5)

    # 3. Total Collision Rate
    vals = [r["collision_rate"] for r in results]
    bars = axes[2].bar(range(len(methods)), vals, color=colors, width=0.55)
    axes[2].set_title("Total Collision Rate (%)", fontsize=10, fontweight="bold")
    axes[2].set_ylim(0, 108)
    for b, v in zip(bars, vals):
        axes[2].text(b.get_x() + b.get_width() * 0.5, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5)

    # 4. Collision Breakdown (Robot / Object / Wall)
    x = np.arange(len(methods))
    w = 0.25
    axes[3].bar(x - w, [r["col_robot"] for r in results], width=w, label="Robot", color="#ef5350")
    axes[3].bar(x, [r["col_obs"] for r in results], width=w, label="Obstacle", color="#ffa726")
    axes[3].bar(x + w, [r["col_wall"] for r in results], width=w, label="Wall", color="#78909c")
    axes[3].set_title("Collision Breakdown (%)", fontsize=10, fontweight="bold")
    axes[3].set_ylim(0, 108)
    axes[3].legend(fontsize=8, loc="upper right")

    # 5. Min Clearance
    vals = [r["min_clearance"] for r in results]
    bars = axes[4].bar(range(len(methods)), vals, color=colors, width=0.55)
    axes[4].set_title("Avg Min Clearance (m)", fontsize=10, fontweight="bold")
    for b, v in zip(bars, vals):
        axes[4].text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.02, f"{v:.2f}m", ha="center", fontsize=8.5)

    for ax in axes:
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(short_labels[: len(methods)], fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("7-Robot TurtleBot3 Waffle Pi Ablation (20 Randomized Episodes)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate or inspect Standard MPC, Pure PPO, and GT-LMPC on 7 TurtleBot3 Waffle Pi robots."
    )
    parser.add_argument(
        "--policy",
        "--mode",
        dest="mode",
        choices=["all", "standard_mpc", "pure_ppo", "gt_lmpc"],
        default="all",
        help="Controller mode (default: all).",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Episodes per mode (default: 20, or 1 if --render).")
    parser.add_argument("--seed", type=int, default=42, help="Starting random seed (default: 42).")
    parser.add_argument("--max-steps", type=int, default=800, help="Max steps per episode (default: 800).")
    parser.add_argument("--render", action="store_true", help="Open interactive MuJoCo 3D viewer.")
    parser.add_argument(
        "--loop",
        dest="loop",
        action="store_true",
        default=None,
        help="Loop episodes continuously when --render is set (default: True under --render).",
    )
    parser.add_argument(
        "--no-loop",
        dest="loop",
        action="store_false",
        help="Stop after --episodes when --render is set.",
    )
    parser.add_argument("--slowmo", type=float, default=1.0, help="Playback speed multiplier when --render is set.")
    parser.add_argument("--save-video", action="store_true", help="Save MP4 demo of episode 0 under assets/videos/.")
    args = parser.parse_args()

    n_episodes = args.episodes if args.episodes is not None else (1 if args.render else 20)
    loop_render = bool(args.render) if args.loop is None else bool(args.loop)
    gt_path = _PROJECT_ROOT / "assets" / "models" / "gt_lmpc_ppo.zip"
    pure_path = _PROJECT_ROOT / "assets" / "models" / "pure_ppo_baseline.zip"
    plot_path = _PROJECT_ROOT / "assets" / "plots" / "ablation_results.png"
    video_dir = _PROJECT_ROOT / "assets" / "videos"

    modes_to_run = ["standard_mpc", "pure_ppo", "gt_lmpc"] if args.mode == "all" else [args.mode]
    mpc_solver = GameTheoreticMPC()

    gt_model = _load_policy(gt_path) if "gt_lmpc" in modes_to_run else None
    pure_model = _load_policy(pure_path) if "pure_ppo" in modes_to_run else None

    mode_specs = {
        "standard_mpc": ("Standard MPC", None, mpc_solver, False),
        "pure_ppo": ("Pure End-to-End PPO", pure_model, None, False),
        "gt_lmpc": ("GT-LMPC (Ours)", gt_model, mpc_solver, True),
    }

    results = []
    for idx, m_key in enumerate(modes_to_run):
        m_name, m_model, m_mpc, is_gt = mode_specs[m_key]
        res = _evaluate_method(
            method_name=m_name,
            mode_key=m_key,
            model=m_model,
            mpc=m_mpc,
            game_theoretic=is_gt,
            n_episodes=n_episodes,
            max_steps=args.max_steps,
            base_seed=args.seed,
            render=args.render,
            loop=loop_render,
            slowmo=args.slowmo,
            hold_open_on_finish=(idx == len(modes_to_run) - 1),
            save_video=args.save_video,
            video_dir=video_dir,
        )
        results.append(res)

    print(f"\n=== 7-Robot Waffle Pi Continuous Ablation ({n_episodes} episodes, seed={args.seed}) ===")
    header = (
        f"{'Method':<22} | {'Waypoints':>9} | {'Moving %':>8} | {'Col %':>6} | {'Rob %':>6} | "
        f"{'Obs %':>6} | {'Wall %':>6} | {'MinClear(m)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['method']:<22} | {r['avg_waypoints']:>9.2f} | {r['active_moving_pct']:>8.1f} | "
            f"{r['collision_rate']:>6.1f} | {r['col_robot']:>6.1f} | {r['col_obs']:>6.1f} | "
            f"{r['col_wall']:>6.1f} | {r['min_clearance']:>11.3f}"
        )

    if args.mode == "all" and not args.render:
        _plot_ablation(results, plot_path)
        print(f"\n[evaluate_ablation] Saved comparison chart to {plot_path}")


if __name__ == "__main__":
    main()
