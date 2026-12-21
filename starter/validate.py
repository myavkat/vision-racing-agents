"""Run: python validate.py path/to/algorithm [--steps 1000]
This loads your submission, checks its action contract and executes two
public test episodes. Passing is a compatibility check, not a score target.
Only run code you trust; the agent is imported and executed.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import gymnasium as gym
import numpy as np

GYM_VERSION = "1.2.2"

def load_agent(folder):
    folder = Path(folder).resolve()
    for name in ("agent.py", "requirements.txt", "train.py"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {folder / name}")
    sys.path.insert(0, str(folder))
    os.chdir(folder)
    spec = importlib.util.spec_from_file_location("student_agent", folder / "agent.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    agent = module.Agent()
    for method in ("reset", "predict"):
        if not callable(getattr(agent, method, None)):
            raise TypeError(f"Agent.{method} must be callable")
    return agent

def make_env():
    if gym.__version__ != GYM_VERSION:
        raise RuntimeError(f"Expected Gymnasium {GYM_VERSION}; found {gym.__version__}")
    return gym.make("CarRacing-v3", continuous=True, domain_randomize=False)

def checked_action(agent, observation, space):
    if observation.shape != (96, 96, 3) or observation.dtype != np.uint8:
        raise ValueError("Unexpected observation shape or dtype")
    action = np.asarray(agent.predict(observation), dtype=np.float32)
    if action.shape != (3,) or not np.isfinite(action).all() or not space.contains(action):
        raise ValueError(f"Invalid action {action!r}; expected [steer, gas, brake] in bounds")
    return action

def validate(folder, steps):
    agent = load_agent(folder)
    env = make_env()
    try:
        for seed in (42, 123):
            obs, _ = env.reset(seed=seed)
            agent.reset(seed)
            total, started = 0., time.perf_counter()
            for step in range(1, steps + 1):
                obs, reward, terminated, truncated, _ = env.step(
                    checked_action(agent, obs, env.action_space))
                total += float(reward)
                if terminated or truncated:
                    break
            elapsed = time.perf_counter() - started
            print(f"seed={seed} steps={step} reward={total:.2f} elapsed={elapsed:.2f}s")
    finally:
        env.close()
    print("PASS: agent loaded, reset and returned valid actions in both episodes.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=1000, choices=range(1, 1001), metavar="1..1000")
    args = parser.parse_args()
    validate(args.folder, args.steps)
