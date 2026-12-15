from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from control.game_theoretic_mpc import GameTheoreticMPC
from sim.envs.multi_robot_env import MultiRobotCrowdEnv


def _linear_schedule(initial_lr: float, final_lr: float = 5e-5):
    def _func(progress_remaining: float) -> float:
        return final_lr + progress_remaining * (initial_lr - final_lr)

    return _func


def _record_policy_clip(
    model: PPO,
    out_path: Path,
    mode: str = "gt_lmpc",
    n_steps: int = 180,
    seed: int = 123,
    fps: int = 20,
) -> None:
    # render offscreen rollout clip to MP4 (or GIF fallback)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = MultiRobotCrowdEnv(render_mode="rgb_array", max_episode_steps=800, seed=seed)
    mpc = GameTheoreticMPC() if mode == "gt_lmpc" else None
    frames: list[np.ndarray] = []

    try:
        obs, _ = env.reset(seed=seed)
        frame = env.render()
        if frame is not None:
            frames.append(frame)

        for _ in range(n_steps):
            raw_act, _ = model.predict(obs, deterministic=True)
            if mpc is not None:
                step_act = np.zeros((env.NUM_ROBOTS, 2), dtype=np.float32)
                for i in range(env.NUM_ROBOTS):
                    v_c, w_c = mpc.solve(obs[i], tactical_params=raw_act[i], game_theoretic=True)
                    step_act[i] = [v_c, w_c]
            else:
                step_act = np.asarray(raw_act, dtype=np.float32).reshape(env.NUM_ROBOTS, 2)

            obs, _r, terminated, truncated, _info = env.step(step_act)
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            if terminated or truncated:
                break
    finally:
        env.close()

    if not frames:
        return

    try:
        import imageio.v3 as iio

        iio.imwrite(str(out_path.with_suffix(".mp4")), np.stack(frames, axis=0), fps=fps)
        print(f"[train_ppo] Recorded stage clip -> {out_path.with_suffix('.mp4')}", flush=True)
    except Exception:
        from PIL import Image

        gif_path = out_path.with_suffix(".gif")
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(1000.0 / fps)),
            loop=0,
        )
        print(f"[train_ppo] Recorded stage clip (GIF fallback) -> {gif_path}", flush=True)


class MultiRobotVecEnv(VecEnv):
    # vectorized parameter-sharing wrapper over parallel 7-robot arenas

    def __init__(
        self,
        n_arenas: int = 4,
        mode: str = "gt_lmpc",
        max_episode_steps: int = 800,
        seed: int = 42,
    ) -> None:
        self.n_arenas = int(n_arenas)
        self.mode = mode
        self.envs = [
            MultiRobotCrowdEnv(max_episode_steps=max_episode_steps, seed=seed + idx)
            for idx in range(self.n_arenas)
        ]
        self.mpc = GameTheoreticMPC() if self.mode == "gt_lmpc" else None

        num_robots = MultiRobotCrowdEnv.NUM_ROBOTS
        obs_dim = self.envs[0].obs_dim_per_robot
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        if self.mode == "gt_lmpc":
            act_low = np.full(3, -1.0, dtype=np.float32)
            act_high = np.full(3, 1.0, dtype=np.float32)
        else:
            act_low = np.array([-MultiRobotCrowdEnv.MAX_LIN_VEL, -MultiRobotCrowdEnv.MAX_ANG_VEL], dtype=np.float32)
            act_high = np.array([MultiRobotCrowdEnv.MAX_LIN_VEL, MultiRobotCrowdEnv.MAX_ANG_VEL], dtype=np.float32)
        act_space = spaces.Box(low=act_low, high=act_high, dtype=np.float32)

        super().__init__(self.n_arenas * num_robots, obs_space, act_space)
        self._num_robots = num_robots
        self._last_obs = np.zeros((self.num_envs, obs_dim), dtype=np.float32)
        self._actions: np.ndarray | None = None
        self._ep_rewards = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_lengths = np.zeros(self.n_arenas, dtype=np.int32)
        self.completed_episode_rewards: list[float] = []
        self.completed_episode_waypoints: list[float] = []

    def reset(self) -> np.ndarray:
        for a_idx, env in enumerate(self.envs):
            obs, _ = env.reset()
            start = a_idx * self._num_robots
            self._last_obs[start : start + self._num_robots] = obs
            self._ep_rewards[start : start + self._num_robots] = 0.0
            self._ep_lengths[a_idx] = 0
        return self._last_obs.copy()

    def step_async(self, actions: np.ndarray) -> None:
        act_dim = 3 if self.mode == "gt_lmpc" else 2
        self._actions = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, act_dim)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        assert self._actions is not None
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]

        for a_idx, env in enumerate(self.envs):
            start = a_idx * self._num_robots
            end = start + self._num_robots
            raw_act = self._actions[start:end]

            if self.mpc is not None:
                step_act = np.zeros((self._num_robots, 2), dtype=np.float32)
                for r_idx in range(self._num_robots):
                    v_cmd, w_cmd = self.mpc.solve(
                        self._last_obs[start + r_idx],
                        tactical_params=raw_act[r_idx],
                        game_theoretic=True,
                    )
                    step_act[r_idx] = [v_cmd, w_cmd]
            else:
                step_act = raw_act.copy()

            obs, _mean_r, terminated, truncated, info = env.step(step_act)
            per_r = info["per_robot_rewards"]
            rewards[start:end] = per_r
            self._ep_rewards[start:end] += per_r
            self._ep_lengths[a_idx] += 1

            done = bool(terminated or truncated)
            if done:
                mean_ep_r = float(np.mean(self._ep_rewards[start:end]))
                avg_wp = float(np.mean(info["per_robot_waypoints"]))
                self.completed_episode_rewards.append(mean_ep_r)
                self.completed_episode_waypoints.append(avg_wp)

                reset_obs, _ = env.reset()
                for r_idx in range(self._num_robots):
                    idx = start + r_idx
                    dones[idx] = True
                    infos[idx]["terminal_observation"] = obs[r_idx].copy()
                    infos[idx]["episode"] = {
                        "r": float(self._ep_rewards[idx]),
                        "l": int(self._ep_lengths[a_idx]),
                    }
                    self._ep_rewards[idx] = 0.0
                self._ep_lengths[a_idx] = 0
                self._last_obs[start:end] = reset_obs
            else:
                self._last_obs[start:end] = obs

        return self._last_obs.copy(), rewards, dones, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def get_attr(self, attr_name: str, indices: Sequence[int] | int | None = None) -> list[Any]:
        target = self._get_indices(indices)
        return [getattr(self.envs[i // self._num_robots], attr_name) for i in target]

    def set_attr(self, attr_name: str, value: Any, indices: Sequence[int] | int | None = None) -> None:
        target = self._get_indices(indices)
        for i in target:
            setattr(self.envs[i // self._num_robots], attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: Sequence[int] | int | None = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        target = self._get_indices(indices)
        return [
            getattr(self.envs[i // self._num_robots], method_name)(*method_args, **method_kwargs)
            for i in target
        ]

    def env_is_wrapped(self, wrapper_class: type, indices: Sequence[int] | int | None = None) -> list[bool]:
        target = self._get_indices(indices)
        return [False for _ in target]


class TrainingMetricsAndVideoCallback(BaseCallback):
    # log training metrics and record optional stage clips

    def __init__(
        self,
        vec_env: MultiRobotVecEnv,
        video_dir: Path,
        stage_milestones: dict[int, str] | None = None,
        log_every_steps: int = 50_000,
    ) -> None:
        super().__init__()
        self.vec_env = vec_env
        self.video_dir = video_dir
        self.stage_milestones = stage_milestones or {}
        self._recorded_stages: set[int] = set()
        self.log_every_steps = log_every_steps
        self._last_logged = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_logged >= self.log_every_steps:
            self._last_logged = self.num_timesteps
            if self.vec_env.completed_episode_rewards:
                recent_r = float(np.mean(self.vec_env.completed_episode_rewards[-20:]))
                recent_w = float(np.mean(self.vec_env.completed_episode_waypoints[-20:]))
                print(
                    f"[PPO:{self.vec_env.mode}] steps={self.num_timesteps:>7d} | "
                    f"mean_ep_reward={recent_r:>6.2f} | avg_waypoints={recent_w:>5.2f}",
                    flush=True,
                )

        for milestone_step, clip_name in self.stage_milestones.items():
            if milestone_step not in self._recorded_stages and self.num_timesteps >= milestone_step:
                self._recorded_stages.add(milestone_step)
                _record_policy_clip(
                    self.model,
                    self.video_dir / clip_name,
                    mode=self.vec_env.mode,
                    n_steps=180,
                    seed=123,
                    fps=20,
                )
        return True


def _export_numpy_actor(model: PPO, npz_path: Path, act_low: np.ndarray, act_high: np.ndarray) -> None:
    p_net = model.policy.mlp_extractor.policy_net
    a_net = model.policy.action_net
    np.savez(
        str(npz_path),
        w0=p_net[0].weight.detach().cpu().numpy(),
        b0=p_net[0].bias.detach().cpu().numpy(),
        w1=p_net[2].weight.detach().cpu().numpy(),
        b1=p_net[2].bias.detach().cpu().numpy(),
        w_out=a_net.weight.detach().cpu().numpy(),
        b_out=a_net.bias.detach().cpu().numpy(),
        act_low=act_low,
        act_high=act_high,
    )


def _plot_training_curve(ep_rewards: list[float], ep_waypoints: list[float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), dpi=140, sharex=True)

    x = np.arange(1, len(ep_rewards) + 1)
    ax1.plot(x, ep_rewards, alpha=0.35, color="#1f77b4", label="Episode Mean Reward")
    if len(ep_rewards) >= 10:
        smooth_r = np.convolve(ep_rewards, np.ones(10) / 10.0, mode="valid")
        ax1.plot(np.arange(10, len(ep_rewards) + 1), smooth_r, color="#0d47a1", linewidth=2.0, label="10-Ep Moving Avg")
    ax1.set_ylabel("Mean Robot Reward")
    ax1.set_title("GT-LMPC Continuous Multi-Waypoint PPO Training (800k Steps)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    wp = np.asarray(ep_waypoints, dtype=np.float64)
    ax2.plot(x, wp, alpha=0.35, color="#2e7d32", label="Avg Waypoints / Robot")
    if len(wp) >= 10:
        smooth_w = np.convolve(wp, np.ones(10) / 10.0, mode="valid")
        ax2.plot(np.arange(10, len(wp) + 1), smooth_w, color="#1b5e20", linewidth=2.0, label="10-Ep Moving Avg")
    ax2.set_xlabel("Completed Arena Episodes")
    ax2.set_ylabel("Avg Waypoints / Robot")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train(mode: str = "gt_lmpc", total_timesteps: int = 800_000, n_arenas: int = 4, seed: int = 42) -> Path:
    model_dir = _PROJECT_ROOT / "assets" / "models"
    plot_path = _PROJECT_ROOT / "assets" / "plots" / "training_curve.png"
    video_dir = _PROJECT_ROOT / "assets" / "videos"
    model_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    model_name = "gt_lmpc_ppo" if mode == "gt_lmpc" else "pure_ppo_baseline"
    model_path = model_dir / f"{model_name}.zip"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[train_ppo] Training {model_name} on device={device} for {total_timesteps} timesteps "
        f"({n_arenas} arenas = {n_arenas * 7} Waffle Pi agents)."
    )

    vec_env = MultiRobotVecEnv(n_arenas=n_arenas, mode=mode, max_episode_steps=800, seed=seed)
    milestones: dict[int, str] = {}
    callback = TrainingMetricsAndVideoCallback(
        vec_env=vec_env,
        video_dir=video_dir,
        stage_milestones=milestones,
        log_every_steps=50_000,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=_linear_schedule(3e-4, 5e-5),
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [128, 128]},
        device=device,
        seed=seed,
        verbose=0,
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=callback)
        model.save(str(model_path))
        if mode == "gt_lmpc":
            npz_path = model_dir / f"{model_name}_actor.npz"
            _export_numpy_actor(model, npz_path, vec_env.action_space.low, vec_env.action_space.high)
            print(f"[train_ppo] Saved checkpoint to {model_path} and actor weights to {npz_path}")
            _plot_training_curve(
                vec_env.completed_episode_rewards,
                vec_env.completed_episode_waypoints,
                plot_path,
            )
            print(f"[train_ppo] Saved training curve to {plot_path}")
        else:
            print(f"[train_ppo] Saved baseline checkpoint to {model_path}")
    finally:
        vec_env.close()

    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GT-LMPC tactical PPO or Pure PPO baseline.")
    parser.add_argument("--mode", choices=["gt_lmpc", "pure_ppo"], default="gt_lmpc")
    parser.add_argument("--timesteps", type=int, default=800_000)
    parser.add_argument("--arenas", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(mode=args.mode, total_timesteps=args.timesteps, n_arenas=args.arenas, seed=args.seed)


if __name__ == "__main__":
    main()
