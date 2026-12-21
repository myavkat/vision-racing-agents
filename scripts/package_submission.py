#!/usr/bin/env python3
"""Build self-contained submission folders and audit them in isolation.

Creates:
    dist/<Group>/impala_gru_rppo/{agent.py,train.py,requirements.txt,config.yaml,modules/,weights/model_inference.pt}
    dist/<Group>/compact_r2dreamer/{agent.py,train.py,requirements.txt,config.yaml,modules/,weights/model_inference.pt}

Each generated folder is copied to a temporary directory outside the repository
and validated with ``starter/validate.py`` on CPU (``CUDA_VISIBLE_DEVICES=""``)
while an import hook blocks the parent ``vision_racing`` package, proving zero
parent-package imports.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "vision_racing"

ALGORITHMS = ("impala_gru_rppo", "compact_r2dreamer")

REQUIREMENTS_TXT = """gymnasium[box2d]==1.2.2
box2d-py==2.3.5
pygame==2.6.1
numpy>=1.26,<3
torch>=2.2
pyyaml>=6.0
"""

AGENT_TEMPLATE = '''"""Self-contained submission Agent for {algo}.

Loads assets relative to MODEL_DIR on CPU only. No network, no training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

MODEL_DIR = Path(__file__).resolve().parent

from modules.algos.{algo}.agent_adapter import {adapter_cls}


class Agent:
    def __init__(self) -> None:
        config_path = MODEL_DIR / "config.yaml"
        config: dict[str, Any] | None = None
        if config_path.is_file():
            with open(config_path, encoding="utf-8") as handle:
                config = yaml.safe_load(handle)
        self._agent = {adapter_cls}(
            MODEL_DIR / "weights" / "model_inference.pt",
            config=config,
            device="cpu",
        )

    def reset(self, seed: int) -> None:
        self._agent.reset(int(seed))

    def predict(self, observation: np.ndarray) -> np.ndarray:
        return self._agent.predict(observation)
'''

TRAIN_TEMPLATE = '''"""Self-contained training entrypoint for {algo}."""
from __future__ import annotations

import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from modules.algos.{algo}.trainer import main


if __name__ == "__main__":
    main(default_config=MODEL_DIR / "config.yaml")
'''

AUDIT_SITECUSTOMIZE = '''"""Block parent-package imports during isolation audit."""
import sys


class _BlockParentPackage:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "vision_racing" or fullname.startswith("vision_racing."):
            raise ModuleNotFoundError(
                f"Parent-package import blocked during isolation audit: {fullname}"
            )
        return None


sys.meta_path.insert(0, _BlockParentPackage())
'''

FORBIDDEN_WEIGHT_KEY_PARTS = {
    "impala_gru_rppo": ("critic", "target", "optimizer", "replay", "decoder"),
    "compact_r2dreamer": (
        "critic",
        "target",
        "reward_head",
        "cont_head",
        "continue_head",
        "projector",
        "optimizer",
        "replay",
        "decoder",
    ),
}


def _copy_and_rewrite(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    rewritten = re.sub(r"\bvision_racing\b", "modules", text)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(rewritten, encoding="utf-8")


def _copy_modules(algo: str, dest_root: Path) -> list[Path]:
    modules_root = dest_root / "modules"
    if modules_root.exists():
        shutil.rmtree(modules_root)
    modules_root.mkdir(parents=True, exist_ok=True)
    (modules_root / "__init__.py").write_text(
        '"""Vendored local modules for this self-contained submission."""\n',
        encoding="utf-8",
    )
    copied: list[Path] = []
    shared_sources = [
        SRC_ROOT / "features" / "__init__.py",
        SRC_ROOT / "features" / "extractor.py",
        SRC_ROOT / "envs" / "__init__.py",
        SRC_ROOT / "envs" / "wrappers.py",
        SRC_ROOT / "eval" / "__init__.py",
        SRC_ROOT / "eval" / "benchmark.py",
        SRC_ROOT / "algos" / "__init__.py",
    ]
    algo_dir = SRC_ROOT / "algos" / algo
    shared_sources.extend(
        sorted(p for p in algo_dir.glob("*.py") if p.name != "__init__.py")
    )
    shared_sources.append(algo_dir / "__init__.py")
    for src in shared_sources:
        if not src.is_file():
            raise FileNotFoundError(f"Missing source module: {src}")
        rel = src.relative_to(SRC_ROOT)
        dst = modules_root / rel
        _copy_and_rewrite(src, dst)
        copied.append(dst)
    return copied


def _load_weights(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - older torch compatibility
        return torch.load(path, map_location="cpu")


def _validate_inference_checkpoint(algo: str, checkpoint: Any) -> dict[str, Any]:
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{algo} checkpoint must be a dict, got {type(checkpoint)}")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"{algo} checkpoint has no state_dict")
    forbidden = FORBIDDEN_WEIGHT_KEY_PARTS[algo]
    tensor_count = 0
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{algo} state_dict entry {key!r} is not a tensor")
        tensor_count += 1
        if value.dtype != torch.float32:
            raise ValueError(
                f"{algo} state_dict entry {key!r} has dtype {value.dtype}, expected float32"
            )
        lowered = key.lower()
        for bad in forbidden:
            if bad in lowered:
                raise ValueError(
                    f"{algo} inference export contains training-only key {key!r}"
                )
    required = ("encoder", "actor")
    for prefix in required:
        if not any(key.startswith(prefix) or f".{prefix}." in key for key in state_dict):
            raise ValueError(f"{algo} inference export is missing {prefix!r} weights")
    if algo == "impala_gru_rppo":
        if not any("gru" in key.lower() for key in state_dict):
            raise ValueError("impala_gru_rppo inference export is missing GRU weights")
    else:
        if not any("rssm" in key.lower() for key in state_dict):
            raise ValueError("compact_r2dreamer inference export is missing RSSM weights")
    if "config" not in checkpoint:
        raise ValueError(f"{algo} checkpoint is missing its config metadata")
    return {
        "tensor_count": tensor_count,
        "keys": sorted(state_dict.keys()),
        "bytes": None,
    }


def _copy_weights(algo: str, weights_path: Path, dest_weights: Path) -> dict[str, Any]:
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing trained inference weights for {algo}: {weights_path}. "
            "Run the algorithm smoke training first or pass --weights."
        )
    checkpoint = _load_weights(weights_path)
    info = _validate_inference_checkpoint(algo, checkpoint)
    dest_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_path, dest_weights)
    info["bytes"] = dest_weights.stat().st_size
    return info


def _scan_for_parent_imports(folder: Path) -> list[str]:
    offenders: list[str] = []
    for path in folder.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"\bvision_racing\b", text):
            offenders.append(str(path.relative_to(folder)))
    return offenders


def build_algorithm_folder(
    algo: str,
    group_root: Path,
    weights_path: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    dest = group_root / algo
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    config_path = config_path or (REPO_ROOT / "configs" / f"{algo}.yaml")
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config: {config_path}")
    with open(config_path, encoding="utf-8") as handle:
        parsed = yaml.safe_load(handle)
    if not isinstance(parsed, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    shutil.copy2(config_path, dest / "config.yaml")
    adapter_cls = "RppoAgent" if algo == "impala_gru_rppo" else "R2DreamerAgent"
    (dest / "agent.py").write_text(
        AGENT_TEMPLATE.format(algo=algo, adapter_cls=adapter_cls), encoding="utf-8"
    )
    (dest / "train.py").write_text(TRAIN_TEMPLATE.format(algo=algo), encoding="utf-8")
    (dest / "requirements.txt").write_text(REQUIREMENTS_TXT, encoding="utf-8")
    copied = _copy_modules(algo, dest)
    weights_info = _copy_weights(algo, weights_path, dest / "weights" / "model_inference.pt")
    offenders = _scan_for_parent_imports(dest)
    if offenders:
        raise RuntimeError(f"Parent package references remain in {algo}: {offenders}")
    return {
        "folder": str(dest),
        "files": sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()),
        "module_count": len(copied),
        "weights": {k: v for k, v in weights_info.items() if k != "keys"},
    }


def _write_audit_site(tmp_root: Path) -> Path:
    audit_site = tmp_root / "audit_site"
    audit_site.mkdir(parents=True, exist_ok=True)
    (audit_site / "sitecustomize.py").write_text(
        AUDIT_SITECUSTOMIZE, encoding="utf-8"
    )
    return audit_site


def audit_isolated_folder(
    algo: str,
    source_folder: Path,
    validate_script: Path,
    steps: int = 1000,
    keep_temp: bool = False,
) -> dict[str, Any]:
    tmp_root = Path(tempfile.mkdtemp(prefix=f"vision_racing_audit_{algo}_", dir="/tmp"))
    audit_site = _write_audit_site(tmp_root)
    isolated_folder = tmp_root / algo
    shutil.copytree(source_folder, isolated_folder)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["SDL_VIDEODRIVER"] = "dummy"
    env["SDL_AUDIODRIVER"] = "dummy"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{audit_site}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(audit_site)
    )
    python = sys.executable
    # 1) Explicit no-parent-import audit in a fresh process with the blocker.
    repo_package_root = str((SRC_ROOT / ".." / "vision_racing").resolve())
    repo_src_root = str((REPO_ROOT / "src").resolve())
    import_check_code = f"""
import importlib.util
import json
import os
import sys
from pathlib import Path

folder = Path({str(isolated_folder)!r})
sys.path.insert(0, str(folder))
os.chdir(folder)
spec = importlib.util.spec_from_file_location("student_agent", folder / "agent.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
agent = module.Agent()
parent_loaded = sorted(
    name for name in sys.modules
    if name == "vision_racing" or name.startswith("vision_racing.")
)
local_root = str(folder.resolve())
repo_src_root = {repo_src_root!r}
repo_package_root = {repo_package_root!r}
external_project_modules = []
for name, mod in list(sys.modules.items()):
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        continue
    resolved = str(Path(mod_file).resolve())
    if resolved.startswith(repo_package_root) or (
        resolved.startswith(repo_src_root) and "vision_racing" in resolved
    ):
        external_project_modules.append(name)
external_project_modules.sort()
loaded_modules = sorted(
    str(Path(mod.__file__).resolve())
    for name, mod in list(sys.modules.items())
    if name == "modules" or name.startswith("modules.")
    if getattr(mod, "__file__", None)
)
outside = [path for path in loaded_modules if not path.startswith(local_root)]
print(json.dumps({{
    "parent_package_modules_loaded": parent_loaded,
    "project_modules_outside_folder": external_project_modules,
    "local_modules_loaded": len(loaded_modules),
    "local_modules_outside_folder": outside,
    "agent_class": type(agent).__name__,
}}))
if parent_loaded or external_project_modules or outside:
    raise SystemExit(3)
"""
    check = subprocess.run(
        [python, "-c", import_check_code],
        cwd=isolated_folder,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode != 0:
        raise RuntimeError(
            f"Isolated import audit failed for {algo}:\n"
            f"STDOUT:\n{check.stdout}\nSTDERR:\n{check.stderr}"
        )
    import_audit = json.loads(check.stdout.strip().splitlines()[-1])

    # 2) Check the self-contained training entrypoint imports cleanly.
    train_help = subprocess.run(
        [python, str(isolated_folder / "train.py"), "--help"],
        cwd=isolated_folder,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if train_help.returncode != 0:
        raise RuntimeError(
            f"Packaged train.py --help failed for {algo}:\n"
            f"STDOUT:\n{train_help.stdout}\nSTDERR:\n{train_help.stderr}"
        )

    # 3) Run starter/validate.py on CPU against the isolated /tmp copy.
    validate_cmd = [
        python,
        str(validate_script),
        str(isolated_folder),
        "--steps",
        str(int(steps)),
    ]
    validate = subprocess.run(
        validate_cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    output = validate.stdout + validate.stderr
    passed = validate.returncode == 0 and "PASS" in validate.stdout
    result = {
        "algorithm": algo,
        "isolated_folder": str(isolated_folder),
        "command": (
            f'CUDA_VISIBLE_DEVICES="" {python} starter/validate.py '
            f"{isolated_folder} --steps {steps}"
        ),
        "returncode": validate.returncode,
        "passed": passed,
        "output": output.strip(),
        "import_audit": import_audit,
        "train_help_ok": True,
        "no_parent_package_imports": True,
    }
    if not keep_temp:
        shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        result["temp_root"] = str(tmp_root)
    if not passed:
        raise RuntimeError(
            f"Isolated CPU validation failed for {algo}:\n{output}"
        )
    return result


def package_submission(
    group: str = "Group_01",
    dist_root: Path | None = None,
    rppo_weights: Path | None = None,
    r2_weights: Path | None = None,
    validate_steps: int = 1000,
    skip_validate: bool = False,
    keep_temp: bool = False,
) -> dict[str, Any]:
    dist_root = dist_root or (REPO_ROOT / "dist")
    group_root = dist_root / group
    group_root.mkdir(parents=True, exist_ok=True)
    rppo_weights = rppo_weights or (
        REPO_ROOT / "runs" / "impala_gru_rppo_smoke" / "model_inference.pt"
    )
    r2_weights = r2_weights or (
        REPO_ROOT / "runs" / "compact_r2dreamer_smoke" / "model_inference.pt"
    )
    weights = {
        "impala_gru_rppo": rppo_weights,
        "compact_r2dreamer": r2_weights,
    }
    report: dict[str, Any] = {
        "group": group,
        "group_root": str(group_root),
        "algorithms": {},
    }
    validate_script = REPO_ROOT / "starter" / "validate.py"
    for algo in ALGORITHMS:
        build_info = build_algorithm_folder(algo, group_root, weights[algo])
        report["algorithms"][algo] = build_info
        if not skip_validate:
            audit = audit_isolated_folder(
                algo,
                group_root / algo,
                validate_script,
                steps=validate_steps,
                keep_temp=keep_temp,
            )
            report["algorithms"][algo]["audit"] = audit
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default="Group_01")
    parser.add_argument("--dist-root", type=Path, default=None)
    parser.add_argument("--rppo-weights", type=Path, default=None)
    parser.add_argument("--r2-weights", type=Path, default=None)
    parser.add_argument("--validate-steps", type=int, default=1000)
    parser.add_argument("--skip-validate", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args(argv)
    report = package_submission(
        group=args.group,
        dist_root=args.dist_root,
        rppo_weights=args.rppo_weights,
        r2_weights=args.r2_weights,
        validate_steps=args.validate_steps,
        skip_validate=args.skip_validate,
        keep_temp=args.keep_temp,
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
