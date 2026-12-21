"""Compact R2-Dreamer: decoder-free, augmentation-free world model for CarRacing-v3."""

from vision_racing.algos.compact_r2dreamer.agent_adapter import R2DreamerAgent
from vision_racing.algos.compact_r2dreamer.model import (
    ModelConfig,
    R2DreamerInference,
    WorldModel,
    export_inference_state_dict,
    load_inference_model,
    save_inference_checkpoint,
)
from vision_racing.algos.compact_r2dreamer.rssm import (
    CompactRSSM,
    RSSMState,
    kl_divergence,
    kl_loss,
)

__all__ = [
    "CompactRSSM",
    "ModelConfig",
    "R2DreamerAgent",
    "R2DreamerInference",
    "RSSMState",
    "WorldModel",
    "export_inference_state_dict",
    "kl_divergence",
    "kl_loss",
    "load_inference_model",
    "save_inference_checkpoint",
]
