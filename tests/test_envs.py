"""Unit tests for action mapping, action repeat, stalls, and env factories."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from vision_racing.envs.wrappers import (
    CarRacingActionWrapper,
    StallTerminationWrapper,
    make_eval_env,
    make_training_env,
    make_training_vec_env,
    map_policy_action,
    map_policy_action_batch,
    policy_action_bounds,
    policy_action_dim,
    randomize_flags,
    reset_training_env,
)


def test_action_mapping_2d_split_and_3d_raw() -> None:
    assert policy_action_dim("2d_split") == 2
    assert policy_action_dim("3d_raw") == 3
    low, high = policy_action_bounds("2d_split")
    np.testing.assert_allclose(low, [-1.0, -1.0])
    np.testing.assert_allclose(high, [1.0, 1.0])
    np.testing.assert_allclose(
        map_policy_action(np.array([0.5, 0.7]), "2d_split"), [0.5, 0.7, 0.0], atol=1e-7
    )
    np.testing.assert_allclose(
        map_policy_action(np.array([0.2, -0.4]), "2d_split"), [0.2, 0.0, 0.4], atol=1e-7
    )
    out = map_policy_action(np.array([-2.0, 3.0]), "2d_split")
    np.testing.assert_allclose(out, [-1.0, 1.0, 0.0], atol=1e-7)
    assert out.dtype == np.float32
    raw = map_policy_action(np.array([-2.0, 2.0, 2.0]), "3d_raw")
    np.testing.assert_allclose(raw, [-1.0, 1.0, 1.0], atol=1e-7)
    assert raw.dtype == np.float32
    batch_in = np.array([[0.5, 0.7], [0.2, -0.4], [-2.0, 3.0]], dtype=np.float32)
    batch_out = map_policy_action_batch(batch_in, "2d_split")
    for i in range(len(batch_in)):
        np.testing.assert_allclose(
            batch_out[i], map_policy_action(batch_in[i], "2d_split"), atol=1e-7
        )
    raw_batch = map_policy_action_batch(
        np.array([[-2.0, 2.0, 2.0], [0.1, 0.2, 0.3]], dtype=np.float32), "3d_raw"
    )
    np.testing.assert_allclose(raw_batch[0], [-1.0, 1.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(raw_batch[1], [0.1, 0.2, 0.3], atol=1e-6)
    with pytest.raises(ValueError):
        map_policy_action(np.array([0.1, 0.2, 0.3]), "2d_split")


@pytest.mark.parametrize("action_repeat", [1, 2, 3])
@pytest.mark.parametrize("action_mode", ["2d_split", "3d_raw"])
def test_action_repeat_matches_manual_environment_repeat(
    action_repeat: int, action_mode: str
) -> None:
    raw = make_eval_env(domain_randomize=False)
    wrapped = make_training_env(
        domain_randomize=False,
        action_mode=action_mode,
        action_repeat=action_repeat,
        stall_enabled=False,
    )
    try:
        obs_raw, _ = raw.reset(seed=7)
        obs_wrapped, _ = wrapped.reset(seed=7)
        assert np.array_equal(obs_raw, obs_wrapped)
        assert wrapped.action_space.shape == (policy_action_dim(action_mode),)
        rng = np.random.default_rng(11)
        for _ in range(6):
            policy_action = rng.uniform(-1.0, 1.0, size=policy_action_dim(action_mode))
            policy_action = policy_action.astype(np.float32)
            env_action = map_policy_action(policy_action, action_mode)
            total_reward = 0.0
            raw_done = False
            for _ in range(action_repeat):
                obs_raw, reward_raw, term, trunc, _ = raw.step(env_action)
                total_reward += float(reward_raw)
                if term or trunc:
                    raw_done = True
                    break
            obs_wrapped, reward_wrapped, term_w, trunc_w, _ = wrapped.step(policy_action)
            assert np.array_equal(obs_raw, obs_wrapped)
            assert np.isclose(total_reward, reward_wrapped, atol=1e-5)
            assert raw_done == (term_w or trunc_w)
            np.testing.assert_allclose(wrapped.last_env_action, env_action, atol=1e-7)
            if term_w or trunc_w:
                obs_raw, _ = raw.reset(seed=8)
                obs_wrapped, _ = wrapped.reset(seed=8)
    finally:
        raw.close()
        wrapped.close()


def test_reset_options_randomize_behavior() -> None:
    env = make_eval_env(domain_randomize=True)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (96, 96, 3)
        first_road = env.unwrapped.road_color.copy()
        env.reset(seed=1, options={"randomize": False})
        second_road = env.unwrapped.road_color.copy()
        # Different seed, but randomize=False preserves the previous palette.
        np.testing.assert_allclose(first_road, second_road)
        env.reset(seed=2, options={"randomize": True})
        third_road = env.unwrapped.road_color.copy()
        assert not np.allclose(second_road, third_road)
    finally:
        env.close()
    plain = make_eval_env(domain_randomize=False)
    try:
        plain.reset(seed=0, options={"randomize": True})
        np.testing.assert_allclose(plain.unwrapped.road_color, [102.0, 102.0, 102.0])
    finally:
        plain.close()


def test_eval_factory_is_unmodified_and_training_factory_is_wrapped() -> None:
    eval_env = make_eval_env(domain_randomize=True, lap_complete_percent=1.0)
    train_env = make_training_env(domain_randomize=True, stall_enabled=True)
    try:
        assert type(eval_env.unwrapped).__name__ == "CarRacing"
        assert not isinstance(eval_env.unwrapped, CarRacingActionWrapper)
        assert not any(
            isinstance(wrapper, (CarRacingActionWrapper, StallTerminationWrapper))
            for wrapper in [eval_env, getattr(eval_env, "env", None)]
            if wrapper is not None
        )
        assert eval_env.unwrapped.lap_complete_percent == 1.0
        assert eval_env.unwrapped.domain_randomize is True
        assert train_env.action_space.shape == (2,)
        unwrapped_chain = []
        current = train_env
        while hasattr(current, "env"):
            unwrapped_chain.append(current)
            current = current.env
        assert any(isinstance(w, StallTerminationWrapper) for w in unwrapped_chain)
        assert any(isinstance(w, CarRacingActionWrapper) for w in unwrapped_chain)
    finally:
        eval_env.close()
        train_env.close()


class _FakeEnv(gym.Env):
    """Minimal env for deterministic stall-termination tests."""

    def __init__(self, rewards: list[float], truncate_at: int | None = None) -> None:
        self.rewards = rewards
        self.index = 0
        self.truncate_at = truncate_at
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

    def reset(self, **kwargs):
        self.index = 0
        return np.zeros((4,), dtype=np.float32), {}

    def step(self, action):
        reward = self.rewards[self.index]
        self.index += 1
        terminated = False
        truncated = self.truncate_at is not None and self.index >= self.truncate_at
        return np.zeros((4,), dtype=np.float32), reward, terminated, truncated, {}


def test_stall_termination_no_reward_streak_after_min_step() -> None:
    rewards = [0.0] * 49 + [-1.0] + [1.0] + [-0.1] * 200
    env = StallTerminationWrapper(
        _FakeEnv(rewards), min_step=50, no_reward_steps=100, min_cum_reward=-1000.0
    )
    env.reset()
    truncated_at = None
    for step in range(1, 400):
        _, _, terminated, truncated, info = env.step(np.zeros(2))
        assert not terminated
        if truncated:
            truncated_at = step
            assert info.get("stall_truncated") is True
            break
    # Step 50 had reward 0 (streak starts after step > 50), step 51 positive
    # resets streak, so truncation happens 100 steps after step 51 -> step 151.
    assert truncated_at == 151


def test_stall_termination_cumulative_reward_floor() -> None:
    env = StallTerminationWrapper(
        _FakeEnv([-5.0] * 10), min_step=50, no_reward_steps=100, min_cum_reward=-12.0
    )
    env.reset()
    truncated_at = None
    for step in range(1, 11):
        _, _, terminated, truncated, info = env.step(np.zeros(2))
        if truncated:
            truncated_at = step
            assert info.get("stall_truncated") is True
            break
    assert truncated_at == 3


def test_randomize_flags_exact_mix() -> None:
    flags = randomize_flags(10, 0.8)
    assert len(flags) == 10 and sum(flags) == 8
    assert randomize_flags(8, 0.8).count(True) == 6
    assert randomize_flags(4, 1.0) == [True] * 4
    assert randomize_flags(4, 0.0) == [False] * 4


def test_training_vec_env_sync_and_async_same_step_reset() -> None:
    for mode in ("sync", "async"):
        vec = make_training_vec_env(
            num_envs=2,
            randomize_fraction=0.5,
            vector_mode=mode,
            action_repeat=2,
            stall_enabled=False,
        )
        try:
            obs, _ = reset_training_env(vec, seed=0)
            assert obs.shape == (2, 96, 96, 3)
            assert obs.dtype == np.uint8
            assert vec.action_space.shape == (2, 2)
            actions = np.array([[0.0, 0.6], [0.2, 0.3]], dtype=np.float32)
            for _ in range(3):
                obs, rewards, terminations, truncations, _ = vec.step(actions)
                assert obs.shape == (2, 96, 96, 3)
                assert rewards.shape == (2,)
                assert terminations.shape == (2,)
                assert truncations.shape == (2,)
                assert np.isfinite(rewards).all()
        finally:
            vec.close()
