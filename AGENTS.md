# Repository Guidelines

This repository implements the Autonomous Car Racing course project (`CarRacing-v3`) described in `PROJECT_DESCRIPTION.md` and `PLAN.md`. Follow these conventions on every change so all three contributors stay aligned and every submission passes `starter/validate.py` cleanly.

## Fixed Scope and Algorithm Choices

We are building and comparing exactly two algorithms:

1. `impala_gru_rppo`: Clean PyTorch 3-stage IMPALA ResNet + 1-layer GRU + Recurrent PPO.
2. `compact_r2dreamer`: Compact PyTorch R2-Dreamer (decoder-free, augmentation-free world model; DreamerV3 XS is the only fallback if the Day-2 smoke gate fails).

Keep changes inside this scope:

- Do not swap to other algorithms or add third-party monolithic RL frameworks (such as `stable-baselines3`, `sb3-contrib`, or `ray[rllib]`).
- Do not replace the compact IMPALA CNN or 4-layer stride-2 encoder with ImageNet-scale backbones (ResNet-50, EfficientNet, ConvNeXt, ViT) or pretrained weights; inference speed on CPU and `96x96` edge sharpness are core constraints.
- Do not add a pixel reconstruction decoder to `compact_r2dreamer`.

## Directory Ownership and Boundaries

- `starter/`: Unmodified instructor reference files (`agent.py`, `validate.py`, `environment.txt`, `README.md`). Treat as read-only.
- `src/vision_racing/features/`: Single source of truth for observation preprocessing (`4`-channel RGB + Color-Sobel edge magnitude and `7`-dim HUD telemetry extraction).
- `src/vision_racing/envs/`: Single source of truth for `CarRacing-v3` training wrappers (domain randomization mix, action repeat, action mapping, training-only stall termination).
- `src/vision_racing/eval/`: Single source of truth for identical-condition benchmarking (`configs/eval.yaml`).
- `src/vision_racing/algos/impala_gru_rppo/` and `src/vision_racing/algos/compact_r2dreamer/`: Algorithm-specific networks, trainers, and inference adapters. Do not duplicate shared preprocessing or evaluation code here.
- `configs/`: YAML configs for training and evaluation. Keep hyperparameters in YAML rather than hardcoded magic numbers.
- `scripts/`: Thin CLI entrypoints, including `scripts/package_submission.py`, which assembles self-contained folders in `dist/Group_XX/`. Never hand-edit generated files in `dist/`.
- `tests/`: Automated `pytest` checks covering contracts, determinism, invariance, and CPU inference.

## Environment and Dependency Rules

- Use Python `3.11` (`.python-version` is `3.11`; supported range `>=3.11,<3.13`).
- Pin and preserve `gymnasium[box2d]==1.2.2`, `pygame==2.6.1`, and `Box2D 2.3.5`.
- Keep runtime dependencies minimal (`gymnasium[box2d]`, `pygame`, `numpy`, `torch`, `pyyaml`) so each submitted `requirements.txt` installs cleanly on the grading machine.
- Never require network access, external downloads, or manual interaction at inference time.

## Domain Randomization and Robustness Rules

Evaluation may run with `domain_randomize=True`, unseen tracks, or `lap_complete_percent=1.0`.

- Never use hardcoded RGB color masks (for example, green-channel grass detection or gray-threshold road segmentation).
- Never drop RGB in favor of plain grayscale alone (random road and grass palettes can be isoluminant).
- Train with `domain_randomize=True` active (`80%` randomized palettes, `20%` default palette).
- Keep HUD telemetry parsing invariant to bar hue changes (use luminance above black background).
- Do not hardcode fixed step counts for camera zoom-in.
- Apply reward shaping and off-track early termination during training only. All validation and test evaluations must run on unmodified `CarRacing-v3`.

## Submission Interface and CPU Inference Contract

Every inference adapter and packaged `agent.py` must strictly obey `starter/agent.py` and `starter/validate.py`:

- Keep `Agent()`, `reset(seed: int) -> None`, and `predict(observation: np.ndarray) -> np.ndarray` signatures exact.
- Input is raw `(96, 96, 3)` `uint8` RGB. Do not assume any external Gym wrapper at evaluation time.
- Keep feature extraction, action-repeat caching, and recurrent/RSSM state updates inside `Agent`.
- Output must be finite `np.float32` of shape `(3,)`, explicitly clipped to `steer in [-1, 1]`, `gas in [0, 1]`, `brake in [0, 1]`.
- `reset(seed)` must clear all recurrent/RSSM states, cached actions, and step counters, and re-seed local RNG deterministically.
- Export inference-only `float32` weights (`weights/model_inference.pt`) with critics, target nets, projectors, optimizers, and `torch.compile` wrappers removed.
- Load assets relative to `MODEL_DIR` using `map_location="cpu"` and run inference under `torch.inference_mode()`. Target `< 6 ms/step` on CPU (`CUDA_VISIBLE_DEVICES=""`).

## Evaluation Discipline and Seed Hygiene

- Never tune on `starter/validate.py` seeds (`42, 123`) or held-out test seeds (`2000..2019`).
- Use validation seeds (`1000..1009`) for tuning and checkpoint selection.
- Log all metrics required by `PROJECT_DESCRIPTION.md`: cumulative reward, exact track completion %, training time, data collection vs update time, CPU/GPU inference latency, learning curves, hardware specs, and training budget.

## Quality Checks and Git Hygiene

Before pushing or merging any branch:

1. Run `ruff check .` and `pytest`.
2. For submission-affecting changes, build `dist/Group_XX/` and run `CUDA_VISIBLE_DEVICES="" python starter/validate.py` on both algorithm folders.
3. Never commit weights (`*.pt`, `*.pth`), training logs, videos, or `dist/`.
4. Use Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`).
