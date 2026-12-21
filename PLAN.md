# End-to-End Implementation and Delivery Plan

**Project:** Autonomous Car Racing (`CarRacing-v3`)  
**Deadline:** December 29, 2026, 11:59 PM (8.5 days from December 21, 2026)  
**Team Size:** 3 students  
**Selected Algorithms:**
1. **IMPALA CNN + GRU + Recurrent PPO** (`impala_gru_rppo`) - model-free, on-policy recurrent RL.
2. **Compact R2-Dreamer** (`compact_r2dreamer`) - decoder-free, augmentation-free model-based RL world model.

---

## 1. Hard Requirements and Contract Constraints

Derived from `PROJECT_DESCRIPTION.md` and `starter/`:

| Requirement | Exact Specification | Enforcement Mechanism |
| :--- | :--- | :--- |
| Environment | `CarRacing-v3`, `continuous=True`, `gymnasium[box2d]==1.2.2`, `pygame==2.6.1`, `Box2D 2.3.5` | Pinned in `pyproject.toml` and each submission `requirements.txt` |
| Python Version | Python `3.11` or `3.12` | `.python-version` pinned to `3.11`; `requires-python = ">=3.11,<3.13"` |
| Observation Contract | Raw `uint8` RGB array, shape `(96, 96, 3)` | No external Gym wrappers assumed at evaluation time |
| Action Contract | `float32` array `[steer, gas, brake]`, shape `(3,)`, finite, bounds `[-1, 1] x [0, 1] x [0, 1]` | Explicit clip and `np.float32` cast inside `Agent.predict` |
| Agent Interface | `Agent()`, `reset(seed: int) -> None`, `predict(observation: np.ndarray) -> np.ndarray` | Exact signature from `starter/agent.py`; load assets via `MODEL_DIR` |
| Isolation | Each algorithm folder is self-contained with `agent.py`, `train.py`, `requirements.txt`, and weights; no network downloads or retraining | Built by `scripts/package_submission.py` and verified in clean venvs with `starter/validate.py` |
| CPU-Safe Evaluation | Professor may evaluate on CPU only | Export inference-only `float32` weights, `map_location="cpu"`, `torch.inference_mode()`, test with `CUDA_VISIBLE_DEVICES=""` |
| Robustness Target | Must hold under unseen tracks, `domain_randomize=True`, and varied `lap_complete_percent` | Train with `domain_randomize=True`, color-invariant features, and no hardcoded step/color rules |
| Report | 2-page PDF (`report.pdf`) comparing both algorithms under identical test conditions | Fixed evaluation script outputs all tables and curves directly for `report/` |

---

## 2. Repository Architecture and Submission Packaging

Development stays modular and DRY under `src/vision_racing/` so all three teammates share one feature extractor, one wrapper suite, and one evaluation harness without copy-paste drift.

```text
vision-racing-agents/
├── PROJECT_DESCRIPTION.md
├── PLAN.md
├── README.md
├── pyproject.toml
├── starter/                       # Unmodified instructor files (never edited, excluded from submission)
│   ├── README.md
│   ├── agent.py
│   ├── environment.txt
│   └── validate.py
├── src/vision_racing/
│   ├── features/                  # Shared spatial + HUD telemetry feature extractor
│   ├── envs/                      # Training wrappers (domain randomization, action repeat, early stop)
│   ├── eval/                      # Identical-condition evaluation and latency profiler
│   └── algos/
│       ├── impala_gru_rppo/       # Network, Recurrent PPO trainer, inference adapter
│       └── compact_r2dreamer/     # Compact R2-Dreamer world model, trainer, inference adapter
├── configs/                       # Reproducible YAML configs (rppo.yaml, r2dreamer.yaml, eval.yaml)
├── scripts/                       # train_rppo.py, train_r2dreamer.py, evaluate.py, plot_results.py, package_submission.py
├── tests/                         # Unit tests: action bounds, reset determinism, domain invariance, CPU speed
└── report/                        # LaTeX source (2 pages max) and exported figures
```

### Submission Build Pipeline (`scripts/package_submission.py`)

`starter/validate.py` inserts the algorithm folder onto `sys.path`, changes working directory into that folder, checks for `agent.py`, `train.py`, and `requirements.txt`, and imports `agent.py` directly. To guarantee zero broken parent imports after zipping `Group_XX/`:

```text
dist/Group_XX/
├── report.pdf
├── impala_gru_rppo/
│   ├── agent.py                   # Self-contained Agent using MODEL_DIR
│   ├── train.py                   # Self-contained training entrypoint
│   ├── requirements.txt           # Minimal pinned deps (gymnasium, pygame, numpy, torch, pyyaml)
│   ├── modules/                   # Copied pure-Python submodules (features, model, envs)
│   ├── config.yaml                # Frozen training/inference config
│   └── weights/model_inference.pt # Stripped float32 inference-only checkpoint
└── compact_r2dreamer/
    ├── agent.py
    ├── train.py
    ├── requirements.txt
    ├── modules/                   # Copied pure-Python submodules (features, rssm, encoder, actor, trainer)
    ├── config.yaml
    └── weights/model_inference.pt
```

`scripts/package_submission.py` copies only required source modules, rewrites local imports cleanly (or vendors a local `modules/` subpackage inside each submission folder), strips training-only tensors from checkpoints, and runs `starter/validate.py` on CPU against both folders.

---

## 3. Shared Feature Extraction and Worst-Case Robustness Design

### 3.1 Why Naive Preprocessing Fails Under `domain_randomize=True`

In Gymnasium 1.2.2 `CarRacing-v3`, `domain_randomize=True` samples `road_color` and `bg_color` uniformly from `[0, 210]^3` on each reset and sets `grass_color` to `bg_color` plus `+20` on one random channel.

- **Hardcoded color masks fail immediately:** Green/gray thresholds break whenever grass is purple or road is green.
- **Grayscale alone fails on isoluminant palettes:** Independent random road and grass colors can share nearly identical brightness despite distinct hues, erasing road borders.

### 3.2 Shared Feature Extractor (`src/vision_racing/features/extractor.py`)

Both algorithms consume the same deterministic, pure-NumPy/PyTorch feature extractor running inside `Agent.predict(obs)`:

1. **Spatial Driving View (`obs[:84, :, :]`, 4 channels):**
   - Crop out the bottom 12-pixel telemetry HUD (`obs[:84, :, :]`) and resize to `64x64` (for `compact_r2dreamer`, and tested at both `64x64` and `84x84` for `impala_gru_rppo`).
   - **Channels 0-2:** Normalized RGB in `[0, 1]` (or `[-0.5, 0.5]`).
   - **Channel 3 (Color-Agnostic Sobel Edge Magnitude):** Compute Sobel horizontal and vertical gradients `(Gx, Gy)` separately on R, G, and B, then combine as `sqrt(sum_c (Gx_c^2 + Gy_c^2))` scaled to `[0, 1]`. Vector RGB gradients preserve sharp road/curb edges even when road and grass match in luminance.
2. **Telemetry Vector (`obs[84:96, :, :]`, 7 scalars):**
   - Extract the 7 dashboard indicator bars from the bottom 12 rows: `[speed, abs_1, abs_2, abs_3, abs_4, steering, gyro]`.
   - **Day-1 Verification Gate:** Inspect actual rendered pixels of `CarRacing-v3` (`gymnasium==1.2.2`) under `domain_randomize=False` and `domain_randomize=True` across 20 seeds to confirm exact bar pixel columns and color stability. Measure bar extent by luminance above black background (`max(R, G, B) > 25`) rather than specific RGB values so extraction stays invariant even if HUD bar hues shift.
3. **Training-Time Visual Randomization:**
   - Train both algorithms with `domain_randomize=True` and call `env.reset(options={"randomize": True})` on randomized episodes.
   - Mix `80%` randomized palettes with `20%` default palettes (`domain_randomize=False` env instances) so standard colors stay strongly represented while arbitrary palettes remain in distribution.
   - Optional ablation (Day 3): add mild per-episode RGB channel permutation or brightness/contrast jitter if generalization gaps appear.

### 3.3 Action Parameterization, Action Repeat, and Training Wrappers (`src/vision_racing/envs/`)

- **Internal Action Repeat (`K = 2` default, ablate `K in {1, 2, 4}`):**
  - `CarRacing-v3` steps at 50 Hz. `K = 2` (25 Hz control) stabilizes credit assignment, halves training rollouts per episode, and halves CPU inference calls.
  - Because `validate.py` steps the environment frame by frame, `Agent.predict(obs)` tracks `self._step_idx` and `self._cached_action`, running the neural network on frames `0, K, 2K, ...` and returning `self._cached_action` on intermediate frames. Training and evaluation behavior match bit-for-bit.
- **Action Mapping (`2d_split` default, ablate vs `3d_raw`):**
  - Policy outputs 2 continuous values `[steer in [-1, 1], accel in [-1, 1]]`, mapped to `[steer, max(0, accel), max(0, -accel)]`. This prevents simultaneous gas+brake stalling during early RL exploration while producing valid 3D continuous actions. Keep `3d_raw` as a config switch to verify whether simultaneous trail-braking improves lap speed.
- **Training-Only Episode Guards (Never Applied During Evaluation):**
  - During training only, truncate an episode if the agent earns no positive reward for `100` consecutive steps (after step `50` camera zoom-in) or drops below `-25` cumulative reward, preventing wasted rollout compute on cars stuck off-track.
  - All validation and final benchmarks run on the **unmodified** `CarRacing-v3` environment.
- **No Zoom-In Hardcoding:** Both agents train from step `0` through the camera zoom-in frames so recurrent states learn to handle startup without relying on fixed frame counts.

---

## 4. Algorithm 1: IMPALA CNN + GRU + Recurrent PPO (`impala_gru_rppo`)

### 4.1 Architecture (~1.0M-1.4M Parameters)

Build a clean, self-contained PyTorch implementation (CleanRL style, zero SB3 dependency overhead):

- **Visual Encoder (3-Stage IMPALA ResNet):**
  - Input: `4 x 64 x 64` (or `4 x 84 x 84`).
  - Three residual stages with channels `[16, 32, 32]` (ablate `[32, 64, 64]` if underfitting):
    - Each stage: `Conv2d(3x3, s=1) -> MaxPool2d(3x3, s=2, p=1) -> 2x ResidualBlock(ReLU -> Conv3x3 -> ReLU -> Conv3x3)`.
  - Flatten -> `Linear -> LayerNorm -> ReLU` to `256`-dim visual embedding.
- **Recurrent Core:**
  - Concatenate `[visual_emb (256), hud_vec (7), prev_action (3)]` -> `266`-dim vector.
  - Single-layer `nn.GRU(input_size=266, hidden_size=256)`.
  - Mask hidden state to zeros wherever episode `done == True` during sequence unrolls.
- **Actor and Critic Heads:**
  - Actor: `Linear(256, 128) -> Tanh -> Beta` distribution parameters (`alpha, beta >= 1.0`, naturally bounded without tanh-clipping bias) or squashed diagonal Gaussian.
  - Critic: `Linear(256, 128) -> Tanh -> Linear(128, 1)` with PopArt or value clipping.

### 4.2 Training Protocol and Starting Hyperparameters

- **Vectorized Rollouts:** `8` to `16` parallel `AsyncVectorEnv` workers across CPU threads (`80%` `domain_randomize=True`, `20%` `domain_randomize=False`).
- **Rollout Length:** `T = 128` agent steps per worker (`1024-2048` transitions per update).
- **Minibatching:** Split by **environment sequence chunks** (e.g., `4` or `8` sequences per minibatch, chunk length `32-64`) so GRU states remain temporally contiguous.
- **Starting Hyperparameters:**
  - Optimizer: Adam (`lr = 3e-4`, linear or cosine decay to `3e-5`, `eps = 1e-5`, `max_grad_norm = 0.5`).
  - PPO: `gamma = 0.99`, `gae_lambda = 0.95`, `clip_coef = 0.2`, `epochs = 4`, `vf_coef = 0.5`, `ent_coef = 0.005` (decay to `0.001`).
  - Training budget: `1.5M - 3.0M` total environment frames (~`750k - 1.5M` agent steps at `K = 2`).
- **Hardware Footprint:** Fits easily inside 4 GB VRAM (`~0.8 - 1.5 GB` VRAM); CPU inference `~1 - 3 ms/step`.

### 4.3 Inference Export

- Save only `encoder`, `fc`, `gru`, and `actor` weights in `float32` (`model_inference.pt`, `< 6 MB`).
- At inference (`Agent.predict`), use deterministic mean action (mode of Beta / mean of Gaussian), clip to action bounds, update internal `h_t` and `prev_action`.
- `Agent.reset(seed)` zeroes `h_t`, zeroes `prev_action`, resets `step_idx = 0`, and seeds local RNG.

---

## 5. Algorithm 2: Compact R2-Dreamer (`compact_r2dreamer`)

### 5.1 Architecture (~4M-7M Training Params; ~2M-3.5M Active Inference Params)

Based on **R2-Dreamer (ICLR 2026, `NM512/r2dreamer`)**, a PyTorch decoder-free, augmentation-free world model:

- **Observation Encoder:**
  - Compact 4-layer stride-2 CNN (`cnn_depth = 32`, kernels `4x4`, LayerNorm + SiLU) on `4 x 64 x 64` spatial features -> `1024`-dim visual embedding.
  - Small 2-layer MLP (`units = 128`) encoding the `7`-dim HUD telemetry vector.
  - Concatenate visual + telemetry embeddings as RSSM posterior input.
- **Compact RSSM Dynamics:**
  - Deterministic recurrent state: `deter = 512` (GRU / block-GRU cell).
  - Discrete categorical stochastic state: `stoch = 32` variables x `16` classes (`512` binary/one-hot dims, `1%` unimix to prevent collapse).
  - Prior network predicts `z_t` from `h_t`; posterior network predicts `z_t` from `[h_t, enc(o_t)]`.
- **World Model Losses (Decoder-Free):**
  - **R2-Dreamer Redundancy-Reduction Loss:** Barlow Twins-style cross-correlation invariance + off-diagonal decorrelation between encoder projection and RSSM posterior projection (no pixel decoder, preventing wasted capacity on randomized background colors).
  - **KL Dynamics + Representation Balancing:** Free bits (`1.0 nat`), asymmetric stop-grad balance (`dyn = 0.5`, `rep = 0.1`).
  - **Reward and Continue Predictors:** Symlog twohot MLP for rewards; Bernoulli MLP for episode continuation.
- **Actor-Critic in Latent Imagination:**
  - Unroll imagined trajectories of horizon `H = 15` from replay posterior states.
  - Critic predicts symlog twohot lambda-returns (`gamma = 0.99`, `lambda = 0.95`) with EMA target network.
  - Actor predicts bounded continuous actions with percentile return normalization and entropy regularization (`3e-4`).

### 5.2 Training Protocol, VRAM Strategy, and Day-2 Fallback Gate

- **4 GB VRAM Safe Config (Default Local Profile):**
  - Image input `64x64`, `cnn_depth = 32`, `deter = 512`, `hidden_units = 256` (or `512` if VRAM permits).
  - Replay buffer: circular NumPy/PyTorch episode buffer (`capacity = 250k - 500k` agent steps, stored as `uint8` RGB + `float16` HUD in system RAM, < 2 GB RAM).
  - Batch size `16`, sequence length `32`, PyTorch `amp` (`float16`/`bfloat16`) during GPU training, train ratio `32` to `64` (tune to balance wall-clock time vs sample efficiency).
  - If a `12+ GB` GPU is available (teammate desktop / cluster / cloud), switch config to `batch_size = 16`, `batch_length = 64`, `units = 512` for faster convergence while keeping inference compact.
- **Training Budget:** `300k - 800k` environment frames (`150k - 400k` agent steps at `K = 2`).
- **Hard Day-2 Risk Gate:**
  - By end of **Day 2 (Dec 22)**, `compact_r2dreamer` must finish a `20k`-step smoke run on `CarRacing-v3` with `domain_randomize=True`, showing decreasing world-model loss and non-NaN gradients within the VRAM budget.
  - **Fallback if upstream `NM512/r2dreamer` integration stalls:** Either toggle `model.rep_loss=dreamer` (DreamerV3 XS inside the same codebase) or run our lean, self-contained compact PyTorch R2-Dreamer implementation without Hydra/third-party wrappers.

### 5.3 Inference Export (CPU-Safe)

- Strip critic, target critic, reward/continue heads, Barlow Twins projector, replay buffer, optimizer state, and any `torch.compile` wrappers.
- Export only `encoder`, `rssm` (transition + posterior), and `actor` to `weights/model_inference.pt` in `float32`.
- At inference (`Agent.predict`), execute `encode(obs) -> rssm.obs_step(state, prev_action, embed) -> actor.mode(state)` under `torch.inference_mode()`.
- Target CPU latency: `2 - 6 ms/step` (`~1 - 3 s` per 1,000-step track at `K = 2`).

---

## 6. Identical-Condition Evaluation Protocol and Report Plan

### 6.1 Benchmark Suite (`src/vision_racing/eval/benchmark.py`)

Never tune hyperparameters on `starter/validate.py` seeds (`42, 123`). Define two disjoint seed sets in `configs/eval.yaml`:

- **Validation Seeds (for tuning / early stopping):** `10` unseen seeds (`1000..1009`).
- **Final Held-Out Test Suite (for report comparison):** `20` unseen seeds (`2000..2019`), evaluated identically on both algorithms under three regimes:
  1. **Standard (`domain_randomize=False`, `lap_complete_percent=0.95`)** - matches `validate.py` default.
  2. **Domain Randomized (`domain_randomize=True`, `lap_complete_percent=0.95`)** - worst-case visual shift.
  3. **Strict Full-Lap Stress Test (`domain_randomize=True`, `lap_complete_percent=1.0`)** - verifies full track completion without early-exit assumptions.

### 6.2 Metrics Logged Automatically to JSON/CSV

Every required metric in `PROJECT_DESCRIPTION.md` is computed automatically by `scripts/evaluate.py` and logged during training:

| Category | Exact Metrics Captured |
| :--- | :--- |
| Racing Performance | Cumulative reward (mean, std, median, min/max) across the 20 test tracks in each regime |
| Track Completion | Exact tile completion % via `env.unwrapped.tile_visited_count / len(env.unwrapped.track)` (read only inside the eval harness, never inside `agent.py`) + % of tracks reaching >= 95% completion |
| Training Efficiency | Wall-clock training time (hours/minutes), total environment frames, agent steps, gradient updates, replay ratio |
| Data Collection Breakdown | Time spent stepping environments vs time spent in learner updates |
| Inference Latency | Per-step latency (`ms/step`: mean, p95) and full-episode time (`s/episode`) measured on **CPU (`CUDA_VISIBLE_DEVICES=""`)** and GPU (if available) |
| Learning Curves | Periodic checkpoint evaluations on the 10 validation seeds plotted against both **environment steps** and **wall-clock minutes** |
| System Specs | Auto-logged CPU model, RAM, GPU model, VRAM, OS, Python, PyTorch, and Gymnasium versions |

### 6.3 Two-Page Report Blueprint (`report/report.tex` -> `report.pdf`)

Use a crisp two-column academic template (strictly **2 pages**):

- **Page 1:**
  - Title, group members, abstract (4 lines).
  - **Section 1: Shared Domain-Invariant Preprocessing** (concise description of `4`-channel RGB + Color-Sobel + `7`-dim HUD telemetry + `K=2` internal action repeat).
  - **Section 2: Algorithms** (side-by-side architectural summary of IMPALA CNN+GRU Recurrent PPO vs Compact R2-Dreamer, parameter counts, training budgets, and hardware specs).
- **Page 2:**
  - **Figure 1:** Learning curves (validation reward and track completion % vs environment steps and wall-clock time).
  - **Table 1:** Main comparison on 20 unseen test tracks (`domain_randomize=False` and `True`): Reward, Track Completion %, Training Time, Data Collection Time, CPU Inference Latency (`ms/step`).
  - **Figure 2 (or compact bar/box chart):** Reward distribution across the 20 unseen tracks + domain-randomization robustness ablation.
  - **Section 3: Analysis and Trade-Offs** (sample efficiency vs wall-clock speed, model-based latent imagination vs model-free recurrence, CPU deployment trade-offs, failure modes).

---

## 7. Team Ownership and 8.5-Day Delivery Schedule

### Role Split (3 Students)

- **Student A (Owner: Algorithm 1 - `impala_gru_rppo`):** IMPALA ResNet + GRU architecture, CleanRL-style Recurrent PPO trainer, hyperparameter tuning, checkpoint export, and RPPO report section.
- **Student B (Owner: Algorithm 2 - `compact_r2dreamer`):** Compact R2-Dreamer integration/implementation, 4 GB VRAM memory tuning, world-model diagnostics, inference-only weight export, and R2-Dreamer report section.
- **Student C (Owner: Shared Core, Robustness, Eval, Packaging, Report):** Shared `features/extractor.py`, HUD verification under `domain_randomize=True`, `envs/` wrappers, `eval/benchmark.py`, `scripts/package_submission.py`, CPU latency profiling, plots, and 2-page report assembly.

### Day-by-Day Milestones (Dec 21 - Dec 29, 2026)

| Date | Day | Milestones & Deliverables | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Dec 21** | Day 1 | **Setup & Verification:** All 3 teammates install Python 3.11 + `gymnasium[box2d]==1.2.2` + `pygame==2.6.1`. Student C verifies HUD pixels under `domain_randomize=True`, implements `features/extractor.py`, `envs/`, and `eval/benchmark.py`. Student A builds RPPO skeleton. Student B verifies R2-Dreamer smoke run on `CarRacing-v3`. | `pytest` passes on feature extractor & action bounds; both trainers step `CarRacing-v3` without errors. |
| **Dec 22** | Day 2 | **End-to-End Smoke Pipelines:** Student A runs `100k`-step RPPO smoke training and checks learning trend. Student B completes `20k`-step Compact R2-Dreamer smoke run (or triggers Day-2 fallback if blocked). Student C builds `scripts/package_submission.py` and dummy `agent.py` adapters. | Both dummy/early checkpoints package into `dist/Group_XX/` and pass `starter/validate.py` on CPU. |
| **Dec 23** | Day 3 | **First Real Runs & Core Ablations:** Launch full training runs for both algorithms with `domain_randomize=True` (`80/20` mix). Student C runs quick ablations on action repeat (`K=2` vs `K=4`) and action mode (`2d_split` vs `3d_raw`) using fast RPPO runs. | Both algorithms visibly stay on track (mean validation reward > `300`). |
| **Dec 24** | Day 4 | **Main Training & Hyperparameter Tuning (Pass 1):** Diagnose failure modes (sharp hairpins, zoom-in start, off-track recovery, isoluminant palettes). Tune entropy/LR/value clipping (A) and replay ratio/KL/batch length (B). Student C adds automated learning-curve plotting (`scripts/plot_results.py`). | Mean validation reward > `600` on standard tracks and > `500` on `domain_randomize=True`. |
| **Dec 25** | Day 5 | **Main Training & Robustness Hardening (Pass 2):** Run best configs across longer budgets (`1.5M-3M` frames RPPO; `400k-800k` frames R2-Dreamer). Log checkpoints at regular step intervals for clean learning curves. Verify CPU inference speed on both models. | Both agents reach target performance (`>= 750-850+` mean reward, `>= 90%` completion) on both regimes. |
| **Dec 26** | Day 6 | **Multi-Seed Stability & Edge-Case Testing:** Stress-test top checkpoints on `lap_complete_percent=1.0`, random extreme color palettes, and 1,000-step episodes. Select final winning checkpoint for each algorithm. | Final checkpoints chosen; zero crashes, zero NaNs, CPU latency `< 10 ms/step`. |
| **Dec 27** | Day 7 | **Model Freeze & Identical-Condition Evaluation:** Freeze model weights. Run `scripts/evaluate.py` across all 20 held-out test seeds under identical CPU/GPU hardware. Generate final CSV tables and publication-ready plots. Draft full 2-page report. | All benchmark numbers locked; complete draft of `report.tex` compiling cleanly to 2 pages. |
| **Dec 28** | Day 8 | **Submission Packaging & Clean-Room Audit:** Run `scripts/package_submission.py` to generate `dist/Group_XX/`. Test **each** algorithm folder inside a **brand-new** Python 3.11 virtual environment with only its own `requirements.txt`, offline, with `CUDA_VISIBLE_DEVICES=""` using `starter/validate.py`. Finalize `report.pdf`. | Both clean-room validations print `PASS`; `report.pdf` verified at exactly 2 pages. |
| **Dec 29** | Day 9 | **Buffer & Submission (Due 11:59 PM):** Final proofread of `report.pdf`, double-check folder naming (`Group_XX/`), verify zip archive size and contents, upload before 6:00 PM (leaving a 6-hour safety buffer). | Submission uploaded and verified. |

---

## 8. Key Risks and Mitigations

| Risk | Likelihood | Impact | Concrete Mitigation |
| :--- | :--- | :--- | :--- |
| **4 GB VRAM OOM on R2-Dreamer** | High (if training locally on RTX 3050) | High | Use `64x64`, `cnn_depth=32`, `deter=512`, `batch_size=16`, `batch_length=32`, AMP `fp16/bf16`; use teammate desktop / cloud GPU if available. |
| **Upstream `r2dreamer` dependency / Hydra friction** | Medium | High | Hard Day-2 gate: if CarRacing integration takes > 1 day, drop Hydra and use our lean self-contained PyTorch R2-Dreamer or switch `rep_loss=dreamer`. |
| **Agent stalls or spins during early training** | High | Medium | Use `2d_split` action mapping + training-only early termination on prolonged negative-reward off-track streaks. |
| **Hidden state leak across episodes** | Medium | High | Explicit unit test calling `reset(seed)` twice with same seed and verifying identical action sequences on identical observation streams. |
| **Action out-of-bounds float drift (`1.0000001` or `-1e-8`)** | Medium | High | Always apply `np.clip` per channel (`[-1, 1]`, `[0, 1]`, `[0, 1]`) and cast to `np.float32` at the very end of `Agent.predict`. |
| **Professor runs on CPU and hits timeout or CUDA error** | High | Critical | Export `float32` CPU-only weights, load with `map_location="cpu"`, test with `CUDA_VISIBLE_DEVICES=""`, keep CPU latency `< 6 ms/step`. |
| **Broken relative imports after packaging** | Medium | Critical | Copy `dist/Group_XX/<algo>` to `/tmp/audit_test` outside the repo and run `starter/validate.py` in a fresh venv. |

---

## 9. Pre-Submission Checklist

Before zipping and uploading `Group_XX/`:

- [ ] Folder structure matches `starter/README.md` (`Group_XX/report.pdf`, `Group_XX/impala_gru_rppo/`, `Group_XX/compact_r2dreamer/`).
- [ ] `starter/validate.py` is **not** inside `Group_XX/`.
- [ ] Each algorithm folder contains `agent.py`, `train.py`, `requirements.txt`, weights, and all local helper modules.
- [ ] Clean-room test: copy each algorithm folder to `/tmp/`, install only its `requirements.txt` in a fresh Python 3.11 venv, disable GPU (`CUDA_VISIBLE_DEVICES=""`), and confirm `python starter/validate.py /tmp/<algo>` prints `PASS`.
- [ ] Determinism check: `agent.reset(seed)` followed by identical frames yields identical actions across repeated runs.
- [ ] Robustness check: both agents perform reliably under `domain_randomize=False`, `domain_randomize=True`, and `lap_complete_percent=1.0`.
- [ ] Report check: `report.pdf` is strictly **2 pages** and includes cumulative reward, track completion %, training time, inference time, learning curves, hardware specs, training budget, and data collection time.
