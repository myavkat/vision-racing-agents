"""CLI entrypoint for IMPALA CNN + GRU Recurrent PPO training."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_racing.algos.impala_gru_rppo.trainer import main  # noqa: E402

if __name__ == "__main__":
    main(default_config=REPO_ROOT / "configs" / "impala_gru_rppo.yaml")
