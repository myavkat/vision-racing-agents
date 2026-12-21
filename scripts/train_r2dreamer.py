"""Thin CLI wrapper for Compact R2-Dreamer training on CarRacing-v3."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

def _run() -> None:
    from vision_racing.algos.compact_r2dreamer.trainer import main

    main(default_config=REPO_ROOT / "configs" / "compact_r2dreamer.yaml")


if __name__ == "__main__":
    _run()
