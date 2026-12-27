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
from gymnasium.envs.box2d import car_racing  # noqa: E402
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv  # noqa: E402

ACTION_MODES = ("2d_split", "3d_raw")
VECTOR_MODES = ("async", "sync")
ENV_ACTION_LOW = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
ENV_ACTION_HIGH = np.array([1.0, 1.0, 1.0], dtype=np.float32)
DEFAULT_OFFTRACK_HALF_WIDTH = float(car_racing.TRACK_WIDTH)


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


class TrackRepeatWrapper(gym.Wrapper):
    """Reuse each track seed for ``repeat_episodes`` consecutive episodes.

    When ``repeat_episodes == 1``, every reset switches tracks as usual.
    For ``repeat_episodes > 1``, autoresets (``seed=None``) and subsequent
    resets keep the same track seed until ``repeat_episodes`` episodes finish.
    """

    def __init__(self, env: gym.Env, repeat_episodes: int = 1) -> None:
        super().__init__(env)
        if repeat_episodes < 1:
            raise ValueError(f"repeat_episodes must be >= 1, got {repeat_episodes}")
        self.repeat_episodes = int(repeat_episodes)
        self._current_seed: int | None = None
        self._episodes_on_track = 0
        self._rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self._current_seed is None or self._episodes_on_track >= self.repeat_episodes:
            if seed is not None:
                self._current_seed = int(seed)
                self._rng = np.random.default_rng(self._current_seed)
            else:
                self._current_seed = int(self._rng.integers(0, 2**31 - 1))
            self._episodes_on_track = 1
        else:
            self._episodes_on_track += 1
        return self.env.reset(seed=self._current_seed, options=options)


class OffTrackPenaltyWrapper(gym.Wrapper):
    """Training-only exponential hinge penalty when the car leaves the road.

    When ``exp_scale > 0``, subtracts:
        ``coef * (exp(exp_scale * min(max(0, d - half_width), max_excess)) - 1)``
    so grazing a curb is penalized gently while driving deep into the grass
    incurs a sharply larger penalty. When ``exp_scale == 0``, falls back to
    a linear hinge ``coef * excess``. Never applied during evaluation.
    """

    def __init__(
        self,
        env: gym.Env,
        coef: float = 0.02,
        half_width: float = DEFAULT_OFFTRACK_HALF_WIDTH,
        max_excess: float = 15.0,
        exp_scale: float = 0.25,
    ) -> None:
        super().__init__(env)
        if coef < 0.0:
            raise ValueError(f"coef must be >= 0, got {coef}")
        if half_width < 0.0:
            raise ValueError(f"half_width must be >= 0, got {half_width}")
        if max_excess <= 0.0:
            raise ValueError(f"max_excess must be > 0, got {max_excess}")
        if exp_scale < 0.0:
            raise ValueError(f"exp_scale must be >= 0, got {exp_scale}")
        self.coef = float(coef)
        self.half_width = float(half_width)
        self.max_excess = float(max_excess)
        self.exp_scale = float(exp_scale)
        self._track_xy: np.ndarray | None = None

    def _cache_track_xy(self) -> None:
        unwrapped = self.env.unwrapped
        track = getattr(unwrapped, "track", None)
        if track:
            self._track_xy = np.array([(t[2], t[3]) for t in track], dtype=np.float32)
        else:
            self._track_xy = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._cache_track_xy()
        return obs, info

    def _offtrack_excess(self) -> float:
        if self._track_xy is None or len(self._track_xy) == 0:
            return 0.0
        car = getattr(self.env.unwrapped, "car", None)
        if car is None:
            return 0.0
        pos = car.hull.position
        dx = self._track_xy[:, 0] - float(pos[0])
        dy = self._track_xy[:, 1] - float(pos[1])
        dist = float(np.sqrt(np.min(dx * dx + dy * dy)))
        return min(max(0.0, dist - self.half_width), self.max_excess)

    def _penalty(self, excess: float) -> float:
        if excess <= 0.0 or self.coef <= 0.0:
            return 0.0
        if self.exp_scale > 0.0:
            return self.coef * float(np.expm1(self.exp_scale * excess))
        return self.coef * excess

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        excess = self._offtrack_excess()
        penalty = self._penalty(excess)
        if penalty > 0.0:
            reward = float(reward) - penalty
            info = dict(info)
            info["offtrack_excess"] = excess
            info["offtrack_penalty"] = penalty
        return obs, float(reward), bool(terminated), bool(truncated), info


class LoiterPenaltyWrapper(gym.Wrapper):
    """Training-only penalty for donuts or stalling near one coordinate.

    Tracks the car's world ``(x, y)`` position over a sliding window of
    ``window`` wrapper steps. After ``min_step``, if net displacement over
    the window is below ``min_disp`` meters (even if the car is spinning
    with the gas pedal held), subtracts ``penalty`` from the step reward.
    Never applied during evaluation.
    """

    def __init__(
        self,
        env: gym.Env,
        window: int = 30,
        min_disp: float = 12.0,
        penalty: float = 0.15,
        min_step: int = 40,
    ) -> None:
        super().__init__(env)
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        if min_disp < 0.0:
            raise ValueError(f"min_disp must be >= 0, got {min_disp}")
        if penalty < 0.0:
            raise ValueError(f"penalty must be >= 0, got {penalty}")
        self.window = int(window)
        self.min_disp = float(min_disp)
        self.penalty = float(penalty)
        self.min_step = int(min_step)
        self._positions: list[tuple[float, float]] = []
        self._steps = 0

    def _car_xy(self) -> tuple[float, float] | None:
        car = getattr(self.env.unwrapped, "car", None)
        if car is None:
            return None
        pos = car.hull.position
        return (float(pos[0]), float(pos[1]))

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._positions = []
        self._steps = 0
        xy = self._car_xy()
        if xy is not None:
            self._positions.append(xy)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        xy = self._car_xy()
        if xy is not None:
            self._positions.append(xy)
            if len(self._positions) > self.window:
                self._positions.pop(0)
        if (
            self.penalty > 0.0
            and self._steps > self.min_step
            and len(self._positions) >= self.window
        ):
            x0, y0 = self._positions[0]
            x1, y1 = self._positions[-1]
            disp = float(np.hypot(x1 - x0, y1 - y0))
            if disp < self.min_disp:
                reward = float(reward) - self.penalty
                info = dict(info)
                info["loiter_disp"] = disp
                info["loiter_penalty"] = self.penalty
        return obs, float(reward), bool(terminated), bool(truncated), info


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
    track_repeat: int = 1,
    offtrack_penalty_coef: float = 0.0,
    offtrack_half_width: float = DEFAULT_OFFTRACK_HALF_WIDTH,
    offtrack_max_excess: float = 15.0,
    offtrack_exp_scale: float = 0.25,
    loiter_penalty: float = 0.0,
    loiter_window: int = 30,
    loiter_min_disp: float = 12.0,
    loiter_min_step: int = 40,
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
    if track_repeat > 1:
        env = TrackRepeatWrapper(env, repeat_episodes=track_repeat)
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
    if offtrack_penalty_coef > 0.0:
        env = OffTrackPenaltyWrapper(
            env,
            coef=offtrack_penalty_coef,
            half_width=offtrack_half_width,
            max_excess=offtrack_max_excess,
            exp_scale=offtrack_exp_scale,
        )
    if loiter_penalty > 0.0:
        env = LoiterPenaltyWrapper(
            env,
            window=loiter_window,
            min_disp=loiter_min_disp,
            penalty=loiter_penalty,
            min_step=loiter_min_step,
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
    track_repeat: int = 1,
    offtrack_penalty_coef: float = 0.0,
    offtrack_half_width: float = DEFAULT_OFFTRACK_HALF_WIDTH,
    offtrack_max_excess: float = 15.0,
    offtrack_exp_scale: float = 0.25,
    loiter_penalty: float = 0.0,
    loiter_window: int = 30,
    loiter_min_disp: float = 12.0,
    loiter_min_step: int = 40,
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
            track_repeat=track_repeat,
            offtrack_penalty_coef=offtrack_penalty_coef,
            offtrack_half_width=offtrack_half_width,
            offtrack_max_excess=offtrack_max_excess,
            offtrack_exp_scale=offtrack_exp_scale,
            loiter_penalty=loiter_penalty,
            loiter_window=loiter_window,
            loiter_min_disp=loiter_min_disp,
            loiter_min_step=loiter_min_step,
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
    "DEFAULT_OFFTRACK_HALF_WIDTH",
    "ENV_ACTION_HIGH",
    "ENV_ACTION_LOW",
    "LoiterPenaltyWrapper",
    "OffTrackPenaltyWrapper",
    "StallTerminationWrapper",
    "TrackRepeatWrapper",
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
