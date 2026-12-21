"""Shared feature extraction for observation preprocessing."""

from vision_racing.features.extractor import (
    HUD_DIM,
    HUD_SCALE,
    FeatureExtractor,
    extract_features,
    extract_hud,
    extract_spatial,
    normalize_hud,
    spatial_features_from_rgb_torch,
)

__all__ = [
    "FeatureExtractor",
    "HUD_DIM",
    "HUD_SCALE",
    "extract_features",
    "extract_hud",
    "extract_spatial",
    "normalize_hud",
    "spatial_features_from_rgb_torch",
]
