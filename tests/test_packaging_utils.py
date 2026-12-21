"""Tests for submission packaging validation and isolation audit utilities."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_packaging_module() -> ModuleType:
    path = REPO_ROOT / "scripts" / "package_submission.py"
    spec = importlib.util.spec_from_file_location("package_submission_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoint_validation_strips_training_tensors() -> None:
    pkg = _load_packaging_module()
    impala_ckpt = {
        "state_dict": {
            "encoder.0.weight": torch.zeros(2, 2, dtype=torch.float32),
            "actor.weight": torch.zeros(2, 2, dtype=torch.float32),
            "gru.weight_ih": torch.zeros(2, 2, dtype=torch.float32),
        },
        "config": {"action_dim": 2},
    }
    info = pkg._validate_inference_checkpoint("impala_gru_rppo", impala_ckpt)
    assert info["tensor_count"] == 3
    with pytest.raises(ValueError):
        pkg._validate_inference_checkpoint(
            "impala_gru_rppo",
            {
                "state_dict": {
                    **impala_ckpt["state_dict"],
                    "critic.weight": torch.zeros(1, dtype=torch.float32),
                },
                "config": {},
            },
        )
    with pytest.raises(ValueError):
        pkg._validate_inference_checkpoint(
            "impala_gru_rppo",
            {
                "state_dict": {
                    "encoder.0.weight": torch.zeros(1, dtype=torch.float64),
                    "actor.weight": torch.zeros(1),
                    "gru.weight": torch.zeros(1),
                },
                "config": {},
            },
        )
    with pytest.raises(ValueError):
        pkg._validate_inference_checkpoint(
            "impala_gru_rppo",
            {
                "state_dict": {
                    "encoder.0.weight": torch.zeros(1),
                    "actor.weight": torch.zeros(1),
                    "gru.weight": torch.zeros(1),
                }
            },
        )
    r2_ckpt = {
        "state_dict": {
            "encoder.0.weight": torch.zeros(2, 2, dtype=torch.float32),
            "rssm.dynamics.weight": torch.zeros(2, 2, dtype=torch.float32),
            "actor.weight": torch.zeros(2, 2, dtype=torch.float32),
        },
        "config": {"rep_loss": "r2dreamer"},
    }
    info_r2 = pkg._validate_inference_checkpoint("compact_r2dreamer", r2_ckpt)
    assert info_r2["tensor_count"] == 3
    with pytest.raises(ValueError):
        pkg._validate_inference_checkpoint(
            "compact_r2dreamer",
            {
                "state_dict": {
                    **r2_ckpt["state_dict"],
                    "projector.weight": torch.zeros(1, dtype=torch.float32),
                },
                "config": {},
            },
        )


def test_copy_and_rewrite_and_parent_import_scan(tmp_path: Path) -> None:
    pkg = _load_packaging_module()
    src = tmp_path / "source.py"
    src.write_text(
        "from vision_racing.features.extractor import FeatureExtractor\n"
        "import vision_racing.envs\nvalue = 1\n",
        encoding="utf-8",
    )
    dst = tmp_path / "out" / "source.py"
    pkg._copy_and_rewrite(src, dst)
    text = dst.read_text(encoding="utf-8")
    assert "vision_racing" not in text
    assert "from modules.features.extractor import FeatureExtractor" in text
    assert "import modules.envs" in text
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "a.py").write_text("import modules.envs\n", encoding="utf-8")
    assert pkg._scan_for_parent_imports(clean_dir) == []
    (clean_dir / "bad.py").write_text("from vision_racing import x\n", encoding="utf-8")
    assert pkg._scan_for_parent_imports(clean_dir) == ["bad.py"]


def test_audit_sitecustomize_blocks_parent_package_import(tmp_path: Path) -> None:
    pkg = _load_packaging_module()
    audit_site = pkg._write_audit_site(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(audit_site)
    blocked = subprocess.run(
        [sys.executable, "-c", "import vision_racing"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode != 0
    assert "blocked during isolation audit" in blocked.stderr
    allowed = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__name__)"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed.returncode == 0
    assert "torch" in allowed.stdout
