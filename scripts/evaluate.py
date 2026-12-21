#!/usr/bin/env python3
"""Evaluate a trained algorithm checkpoint on fixed validation/test seeds.

Examples:
    python scripts/evaluate.py --algo impala_gru_rppo \
        --weights runs/impala_gru_rppo_smoke/model_inference.pt \
        --split validation --out-dir runs/eval/rppo_smoke
    python scripts/evaluate.py --algo compact_r2dreamer \
        --weights runs/compact_r2dreamer_smoke/model_inference.pt \
        --split test --out-dir runs/eval/r2_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_racing.eval.benchmark import (  # noqa: E402
    evaluate_agent,
    load_eval_config,
    write_results,
)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def build_agent(algo: str, weights: str | Path, config: dict[str, Any], device: str) -> Any:
    if algo == "impala_gru_rppo":
        from vision_racing.algos.impala_gru_rppo.agent_adapter import RppoAgent

        return RppoAgent(weights, config=config, device=device)
    if algo == "compact_r2dreamer":
        from vision_racing.algos.compact_r2dreamer.agent_adapter import R2DreamerAgent

        return R2DreamerAgent(weights, config=config, device=device)
    raise ValueError(f"Unknown algorithm {algo!r}")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algo",
        required=True,
        choices=["impala_gru_rppo", "compact_r2dreamer"],
    )
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument(
        "--algo-config",
        type=Path,
        default=None,
        help="Algorithm YAML config (defaults to configs/<algo>.yaml)",
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "configs" / "eval.yaml",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["validation", "test", "all"],
    )
    parser.add_argument(
        "--regimes",
        default=None,
        help="Comma-separated subset of regimes from eval.yaml (default: all)",
    )
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--latency-steps", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--no-gpu-latency", action="store_true")
    args = parser.parse_args(argv)

    eval_config = load_eval_config(args.eval_config)
    algo_config_path = args.algo_config or (REPO_ROOT / "configs" / f"{args.algo}.yaml")
    algo_config = _load_yaml(algo_config_path)
    if not args.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    agent = build_agent(args.algo, args.weights, algo_config, args.device)

    def gpu_factory() -> Any:
        return build_agent(args.algo, args.weights, algo_config, "cuda")

    regime_names = (
        [name.strip() for name in args.regimes.split(",") if name.strip()]
        if args.regimes
        else None
    )
    results = evaluate_agent(
        agent,
        eval_config,
        split=args.split,
        regime_names=regime_names,
        max_seeds=args.max_seeds,
        max_steps=args.max_steps,
        collect_latency=True,
        latency_observation_count=args.latency_steps,
        gpu_agent_factory=None if args.no_gpu_latency else gpu_factory,
    )
    results["algorithm"] = args.algo
    results["weights"] = str(args.weights)
    paths = write_results(results, args.out_dir, args.algo, str(args.weights))
    print(
        json.dumps(
            {
                "algorithm": args.algo,
                "split": args.split,
                "seeds": results["seeds"],
                "latency": results["latency"],
                "regimes": {
                    name: block["summary"]
                    for name, block in results["regimes"].items()
                },
                "outputs": {k: str(v) for k, v in paths.items()},
            },
            indent=2,
        )
    )
    return results


if __name__ == "__main__":
    main()
