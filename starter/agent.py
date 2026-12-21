"""Student submission interface. Copy this file into each algorithm folder.
Keep the class and method signatures unchanged. Model storage is your choice.
"""
from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent

class Agent:
    def __init__(self):
        """Load trained weights and other assets from MODEL_DIR; no retraining."""
        raise NotImplementedError

    def reset(self, seed: int) -> None:
        """Reset episode-specific state and seed any agent randomness."""
        pass

    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Input: uint8 RGB array (96, 96, 3).
        Output: float32 array [steering, gas, brake].
        Bounds: steering [-1, 1], gas [0, 1], brake [0, 1].
        Only use the observation and your own internal state. Do not step or
        render the environment, access its internals, or train here.
        """
        raise NotImplementedError
