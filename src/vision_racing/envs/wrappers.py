"""CarRacing-v3 environment factories and training-only wrappers.

Evaluation must always use ``make_eval_env`` which returns the unmodified
Gymnasium ``CarRacing-v3`` environment. ``make_training_env`` and
``make_training_vec_env`` add action mapping, action repeat, domain
randomization mixing (80/20 by default), and training-only off-track stall
termination. None of those wrappers are used during evaluation.
"""

from __future__ import annotations

import functools
import os
from typing import Any

# Headless rendering is required on servers and during validation.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from gymnasium import spaces  # noqa: E402
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv  # noqa: E402

ACTION_MODES = ("2d_split", "3d_raw")
VECTOR_MODES = ("async", "sync")
ENV_ACTION_LOW = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
ENV_ACTION_HIGH = np.array([1.0, 1.0, 1.0], dtype=np.float32)


def policy_action_dim(action_mode: str) -> int:
    if action_mode == "2d_split":
        return 2
    if action_mode == "3d_raw":
        return 3
    raise ValueError(f"Unknown action_mode {action_mode!r}; expected one of {ACTION_MODES}")


def policy_action_bounds(action_mode: str) -> tuple[np.ndarray, np.ndarray]:
    if action_mode == "2d_split":
        low = np.array([-1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0], dtype=np.float32)
        return low, high
    if action_mode == "3d_raw":
        return ENV_ACTION_LOW.copy(), ENV_ACTION_HIGH.copy()
    raise ValueError(f"Unknown action_mode {action_mode!r}; expected one of {ACTION_MODES}")


def map_policy_action(action: np.ndarray, action_mode: str = "2d_split") -> np.ndarray:
    """Map a policy action to the environment's clipped 3D action.

    ``2d_split`` maps ``[steer, accel]`` in [-1, 1]^2 to
    ``[steer, max(0, accel), max(0, -accel)]``.
    ``3d_raw`` clips ``[steer, gas, brake]`` directly to
    [-1, 1] x [0, 1] x [0, 1].
    """
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    low, high = policy_action_bounds(action_mode)
    if arr.shape != low.shape:
        raise ValueError(
            f"Expected action shape {low.shape} for {action_mode}, got {arr.shape}"
        )
    clipped = np.clip(arr, low, high)
    if action_mode == "2d_split":
        steer = clipped[0]
        accel = clipped[1]
        out = np.array(
            [steer, max(0.0, float(accel)), max(0.0, float(-accel))],
            dtype=np.float32,
        )
    else:
        out = clipped.astype(np.float32)
    return np.clip(out, ENV_ACTION_LOW, ENV_ACTION_HIGH).astype(np.float32)


def map_policy_action_batch(
    actions: np.ndarray, action_mode: str = "2d_split"
) -> np.ndarray:
    """Vectorized ``map_policy_action`` for a batch ``(N, action_dim)``."""
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 1:
        return map_policy_action(arr, action_mode)
    if arr.ndim != 2:
        raise ValueError(f"Expected actions shape (N, action_dim), got {arr.shape}")
    dim = policy_action_dim(action_mode)
    if arr.shape[1] != dim:
        raise ValueError(f"Expected action dim {dim} for {action_mode}, got {arr.shape}")
    low, high = policy_action_bounds(action_mode)
    clipped = np.clip(arr, low[None, :], high[None, :])
    if action_mode == "2d_split":
        steer = clipped[:, 0]
        accel = clipped[:, 1]
        out = np.stack(
            [steer, np.maximum(accel, 0.0), np.maximum(-accel, 0.0)], axis=1
        ).astype(np.float32)
    else:
        out = clipped.astype(np.float32)
    return np.clip(out, ENV_ACTION_LOW[None, :], ENV_ACTION_HIGH[None, :]).astype(
        np.float32
    )


class CarRacingActionWrapper(gym.Wrapper):
    """Action mapping plus internal action repeat for training.

    The wrapper's ``action_space`` is the policy action space (2D or 3D). Each
    call to ``step`` maps the policy action once and applies the resulting 3D
    environment action for ``action_repeat`` consecutive environment frames
    (stopping early on episode end). The final mapped environment action is kept
    in ``last_env_action``.
    """

    def __init__(
        self,
        env: gym.Env,
        action_mode: str = "2d_split",
        action_repeat: int = 2,
    ) -> None:
        super().__init__(env)
        if action_repeat < 1:
            raise ValueError(f"action_repeat must be >= 1, got {action_repeat}")
        if action_mode not in ACTION_MODES:
            raise ValueError(
                f"Unknown action_mode {action_mode!r}; expected one of {ACTION_MODES}"
            )
        self.action_mode = action_mode
        self.action_repeat = int(action_repeat)
        low, high = policy_action_bounds(action_mode)
        self.action_space = spaces.Box(
            low=low, high=high, shape=low.shape, dtype=np.float32
        )
        self.last_env_action = np.zeros(3, dtype=np.float32)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self.last_env_action = np.zeros(3, dtype=np.float32)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        policy_action = np.asarray(action, dtype=np.float32)
        env_action = map_policy_action(policy_action, self.action_mode)
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        obs = None
        for _ in range(self.action_repeat):
            obs, reward, terminated, truncated, info = self.env.step(env_action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        self.last_env_action = env_action
        assert obs is not None
        return obs, total_reward, bool(terminated), bool(truncated), info


class StallTerminationWrapper(gym.Wrapper):
    """Training-only early truncation for stalled or off-track cars.

    Truncates the episode once ``steps > min_step`` and the agent has earned no
    positive reward for ``no_reward_steps`` consecutive wrapper steps, or once
    cumulative reward drops below ``min_cum_reward``. Never applied in eval.
    """

    def __init__(
        self,
        env: gym.Env,
        min_step: int = 50,
        no_reward_steps: int = 100,
        min_cum_reward: float = -25.0,
    ) -> None:
        super().__init__(env)
        self.min_step = int(min_step)
        self.no_reward_steps = int(no_reward_steps)
        self.min_cum_reward = float(min_cum_reward)
        self.steps = 0
        self.no_reward_streak = 0
        self.cum_reward = 0.0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self.steps = 0
        self.no_reward_streak = 0
        self.cum_reward = 0.0
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        self.steps += 1
        self.cum_reward += reward
        if reward > 0.0:
            self.no_reward_streak = 0
        else:
            self.no_reward_streak += 1
        if not terminated and not truncated:
            stalled = False
            if self.steps > self.min_step and self.no_reward_streak >= self.no_reward_steps:
                stalled = True
            elif self.cum_reward < self.min_cum_reward:
                stalled = True
            if stalled:
                truncated = True
                info = dict(info)
                info["stall_truncated"] = True
        return obs, reward, bool(terminated), bool(truncated), info


def make_eval_env(
    domain_randomize: bool = False,
    lap_complete_percent: float = 0.95,
    render_mode: str | None = None,
) -> gym.Env:
    """Return the unmodified ``CarRacing-v3`` environment for evaluation."""
    return gym.make(
        "CarRacing-v3",
        continuous=True,
        domain_randomize=domain_randomize,
        lap_complete_percent=lap_complete_percent,
        render_mode=render_mode,
    )


def make_training_env(
    domain_randomize: bool = True,
    action_mode: str = "2d_split",
    action_repeat: int = 2,
    lap_complete_percent: float = 0.95,
    stall_enabled: bool = True,
    stall_min_step: int = 50,
    stall_no_reward_steps: int = 100,
    stall_min_cum_reward: float = -25.0,
    render_mode: str | None = None,
) -> gym.Env:
    """Return a wrapped training ``CarRacing-v3`` environment."""
    env: gym.Env = gym.make(
        "CarRacing-v3",
        continuous=True,
        domain_randomize=domain_randomize,
        lap_complete_percent=lap_complete_percent,
        render_mode=render_mode,
    )
    env = CarRacingActionWrapper(
        env, action_mode=action_mode, action_repeat=action_repeat
    )
    if stall_enabled:
        env = StallTerminationWrapper(
            env,
            min_step=stall_min_step,
            no_reward_steps=stall_no_reward_steps,
            min_cum_reward=stall_min_cum_reward,
        )
    return env


def randomize_flags(num_envs: int, randomize_fraction: float = 0.8) -> list[bool]:
    """Deterministic domain-randomization worker assignment."""
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if not 0.0 <= randomize_fraction <= 1.0:
        raise ValueError(
            f"randomize_fraction must be in [0, 1], got {randomize_fraction}"
        )
    n_random = int(round(num_envs * randomize_fraction))
    if 0.0 < randomize_fraction < 1.0 and num_envs > 1:
        n_random = max(1, min(num_envs - 1, n_random))
    else:
        n_random = max(0, min(num_envs, n_random))
    return [i < n_random for i in range(num_envs)]


def make_training_vec_env(
    num_envs: int = 10,
    randomize_fraction: float = 0.8,
    vector_mode: str = "async",
    action_mode: str = "2d_split",
    action_repeat: int = 2,
    lap_complete_percent: float = 0.95,
    stall_enabled: bool = True,
    stall_min_step: int = 50,
    stall_no_reward_steps: int = 100,
    stall_min_cum_reward: float = -25.0,
) -> gym.vector.VectorEnv:
    """Create a mixed 80/20 training vector environment with SAME_STEP autoreset.

    ``SAME_STEP`` returns the reset observation of the next episode together
    with the final transition's reward and done flag, avoiding dead auto-reset
    steps. Callers must reset hidden/recurrent state wherever ``done`` is true.
    """
    if vector_mode not in VECTOR_MODES:
        raise ValueError(f"Unknown vector_mode {vector_mode!r}; expected one of {VECTOR_MODES}")
    flags = randomize_flags(num_envs, randomize_fraction)
    env_fns = [
        functools.partial(
            make_training_env,
            domain_randomize=flag,
            action_mode=action_mode,
            action_repeat=action_repeat,
            lap_complete_percent=lap_complete_percent,
            stall_enabled=stall_enabled,
            stall_min_step=stall_min_step,
            stall_no_reward_steps=stall_no_reward_steps,
            stall_min_cum_reward=stall_min_cum_reward,
        )
        for flag in flags
    ]
    if vector_mode == "async":
        return AsyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.SAME_STEP)
    return SyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.SAME_STEP)


def reset_training_env(
    env: Any, seed: int | None = None, randomize: bool = True
) -> tuple[Any, dict[str, Any]]:
    """Reset a training env or vector env, randomizing palette when supported.

    The ``randomize`` option is honored by ``CarRacing-v3`` when
    ``domain_randomize=True`` and ignored by standard-palette instances, so the
    same reset helper works for the 80/20 mixed vector environment.
    """
    return env.reset(seed=seed, options={"randomize": bool(randomize)})


__all__ = [
    "ACTION_MODES",
    "CarRacingActionWrapper",
    "ENV_ACTION_HIGH",
    "ENV_ACTION_LOW",
    "StallTerminationWrapper",
    "make_eval_env",
    "make_training_env",
    "make_training_vec_env",
    "map_policy_action",
    "map_policy_action_batch",
    "policy_action_bounds",
    "policy_action_dim",
    "randomize_flags",
    "reset_training_env",
]
