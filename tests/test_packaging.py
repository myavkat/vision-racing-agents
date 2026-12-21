"""End-to-end packaging and isolated CPU validation test (fast smoke steps)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from vision_racing.algos.compact_r2dreamer.model import (
    Actor,
    ModelConfig,
    WorldModel,
    save_inference_checkpoint,
)
from vision_racing.algos.impala_gru_rppo.model import (
    ImpalaGruRppo,
    save_inference_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_packaging_module():
    import importlib.util

    path = REPO_ROOT / "scripts" / "package_submission.py"
    spec = importlib.util.spec_from_file_location("package_submission_e2e", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_weights(tmp_path: Path) -> tuple[Path, Path]:
    torch.manual_seed(0)
    rppo_model = ImpalaGruRppo(
        spatial_size=64,
        channels=(8, 16, 16),
        embed_dim=64,
        hidden_dim=64,
    )
    rppo_path = tmp_path / "rppo_model_inference.pt"
    save_inference_model(rppo_model, rppo_path)

    r2_cfg = ModelConfig(
        cnn_channels=[8, 8, 8, 8],
        embed_dim=32,
        hud_embed_dim=8,
        deter=32,
        stoch=4,
        classes=4,
        hidden_units=16,
        actor_log_std_min=-5.0,
        actor_log_std_max=2.0,
    )
    torch.manual_seed(1)
    world_model = WorldModel(r2_cfg)
    actor = Actor(r2_cfg)
    r2_path = tmp_path / "r2_model_inference.pt"
    save_inference_checkpoint(r2_path, world_model, actor, r2_cfg)
    return rppo_path, r2_path


def test_package_submission_builds_and_passes_isolated_cpu_audit(tmp_path: Path) -> None:
    pkg = _load_packaging_module()
    rppo_weights, r2_weights = _make_weights(tmp_path)
    dist_root = tmp_path / "dist"
    report = pkg.package_submission(
        group="Test_Group",
        dist_root=dist_root,
        rppo_weights=rppo_weights,
        r2_weights=r2_weights,
        validate_steps=8,
        keep_temp=False,
    )
    group_root = dist_root / "Test_Group"
    assert report["group"] == "Test_Group"
    for algo in ("impala_gru_rppo", "compact_r2dreamer"):
        info = report["algorithms"][algo]
        folder = group_root / algo
        for rel in (
            "agent.py",
            "train.py",
            "requirements.txt",
            "config.yaml",
            "modules/__init__.py",
            "modules/features/extractor.py",
            "modules/envs/wrappers.py",
            "weights/model_inference.pt",
        ):
            assert (folder / rel).is_file(), f"Missing {algo}/{rel}"
        req = (folder / "requirements.txt").read_text(encoding="utf-8")
        assert "gymnasium[box2d]==1.2.2" in req
        assert "pygame==2.6.1" in req
        assert "box2d-py==2.3.5" in req
        assert pkg._scan_for_parent_imports(folder) == []
        audit = info["audit"]
        assert audit["passed"] is True
        assert audit["no_parent_package_imports"] is True
        assert audit["train_help_ok"] is True
        assert "PASS" in audit["output"]
        assert audit["import_audit"]["parent_package_modules_loaded"] == []
        assert audit["import_audit"]["project_modules_outside_folder"] == []
        assert audit["import_audit"]["local_modules_outside_folder"] == []
        assert audit["import_audit"]["local_modules_loaded"] > 0
        assert audit["import_audit"]["agent_class"] == "Agent"
        assert not Path(audit["isolated_folder"]).exists()
        json.dumps(audit)
