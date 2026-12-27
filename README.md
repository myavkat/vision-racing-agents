# Vision Racing Agents (CarRacing-v3)

Course project for **Autonomous Car Racing** in Gymnasium `CarRacing-v3` (continuous actions, `96x96` RGB observations).

We develop, train, and compare two distinct reinforcement learning algorithms under identical testing conditions, including visual domain randomization (`domain_randomize=True`):

1. **IMPALA CNN + GRU + Recurrent PPO (`impala_gru_rppo`)**: Model-free on-policy recurrent RL (98.3% randomized completion).
2. **Compact R2-Dreamer (`compact_r2dreamer`)**: Decoder-free, augmentation-free model-based RL world model (93.6% randomized completion in 12.9x fewer frames).

| Validation Track (Seed 1000) | Held-Out Test Track (Seed 2000) |
| :---: | :---: |
| ![Final models on validation seed 1000](docs/media/final_val_seed1000.gif) | ![Final models on test seed 2000](docs/media/final_test_seed2000.gif) |
| RPPO `96.2%` (`R=886.0`) · R2-Dreamer `96.9%` (`R=887.9`) | RPPO `98.3%` (`R=908.7`) · R2-Dreamer `92.6%` (`R=859.9`) |

## Final Test Results (20 Unseen Tracks, Seeds 2000-2019)

| Algorithm | Standard (% / R) | Randomized (% / R) | Strict Full (% / R) | Frames | Wall Time | CPU / GPU Lat. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `impala_gru_rppo` | 94.6 / 860.6 | **98.3** / **892.2** | **98.3** / **892.2** | 9.41M | 9.19h | 2.35 / 2.77 ms |
| `compact_r2dreamer` | 92.9 / 830.5 | 93.6 / 836.1 | 93.6 / 836.1 | **0.73M** | **3.60h** | **2.23** / 3.29 ms |

See [report/report.pdf](report/report.pdf) for the two-page report, [docs/exploration/combined_research_report.md](docs/exploration/combined_research_report.md) for the full research log, [PROJECT_DESCRIPTION.md](PROJECT_DESCRIPTION.md) for assignment requirements, and [PLAN.md](PLAN.md) for the implementation plan.

## Repository Layout

```text
vision-racing-agents/
├── PROJECT_DESCRIPTION.md     # Course project brief
├── PLAN.md                    # End-to-end implementation and delivery plan
├── pyproject.toml             # Python 3.11/3.12 package and dependency spec
├── starter/                   # Unmodified instructor starter files (agent.py, validate.py, environment.txt)
├── src/vision_racing/
│   ├── features/              # Shared domain-invariant spatial and HUD telemetry feature extractors
│   ├── envs/                  # CarRacing-v3 training wrappers (action repeat, domain randomization, shaping)
│   ├── eval/                  # Identical-condition evaluation harness (scores, track %, CPU/GPU latency)
│   └── algos/
│       ├── impala_gru_rppo/   # Algorithm 1 implementation
│       └── compact_r2dreamer/ # Algorithm 2 implementation
├── configs/                   # YAML experiment and evaluation configurations
├── scripts/                   # Training, benchmarking, plotting, and submission packaging CLIs
├── tests/                     # Interface, invariance, and CPU-inference tests
└── report/                    # Two-page report source and figures
```

Packaged, self-contained submission folders are built into `dist/Group_XX/` (gitignored) so development stays DRY under `src/vision_racing/` while each submitted folder passes `starter/validate.py` in complete isolation.

## Environment Setup

Required environment versions (from `starter/README.md` and `starter/environment.txt`):

- Python `3.11` or `3.12` (`.python-version` pins `3.11`)
- `gymnasium[box2d]==1.2.2`, `pygame==2.6.1`, `Box2D 2.3.5`
- System `swig` and C/C++ compiler if `box2d-py` builds from source

With `uv`:

```bash
uv python install 3.11
uv venv --python 3.11
source .venv/bin/activate
uv pip install swig
uv pip install -e ".[dev,plot]"
```

With standard `pip` (inside a Python 3.11 or 3.12 virtual environment):

```bash
python -m pip install swig
python -m pip install -r starter/environment.txt
python -m pip install -e ".[dev,plot]"
```

## Validation Contract

Every packaged submission folder must pass `starter/validate.py` on CPU without network access or retraining:

```bash
CUDA_VISIBLE_DEVICES="" python starter/validate.py dist/Group_XX/impala_gru_rppo
CUDA_VISIBLE_DEVICES="" python starter/validate.py dist/Group_XX/compact_r2dreamer
```

## Video Rendering

`scripts/render_videos.py` exports single H.264 `.mp4` videos directly via `ffmpeg` (no intermediate PNG/GIF files). See [docs/video_rendering.md](docs/video_rendering.md) for the full reference.

```bash
# Singular run with observation/state telemetry overlay
python scripts/render_videos.py singular \
    --algo impala_gru_rppo \
    --weights runs/impala_gru_rppo_smoke/model_inference.pt \
    --seed 1000 --max-steps 400 \
    --out runs/previews/rppo_seed1000.mp4

# Aggregate ghost-pack overlay (camera: best | map | top3)
python scripts/render_videos.py aggregate \
    --run "rppo=impala_gru_rppo:runs/impala_gru_rppo_smoke/model_inference.pt" \
    --run "r2=compact_r2dreamer:runs/compact_r2dreamer_smoke/model_inference.pt" \
    --seed 1000 --camera top3 --max-steps 400 \
    --out runs/previews/aggregate_seed1000_top3.mp4
```
