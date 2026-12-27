# Combined Research Record — Autonomous Car Racing (`CarRacing-v3`)

This document merges the complete experimental history across both phases of the project:
- Phase 1 archive: [2026_12_22_08_28/checkpoint.md](2026_12_22_08_28/checkpoint.md) (plus [experiments_and_ablations.md](2026_12_22_08_28/experiments_and_ablations.md), [rppo_plateau_and_stability.md](2026_12_22_08_28/rppo_plateau_and_stability.md), `rppo_u0001_u3033_metrics.csv`).
- Phase 2 archive: [2026_12_25_r2dreamer/experiments_and_analysis.md](2026_12_25_r2dreamer/experiments_and_analysis.md) (`r2dreamer_metrics.csv`).

---

## 1. Setup, Scope, and Evaluation Hygiene

- **Environment**: `Gymnasium CarRacing-v3` (`gymnasium[box2d]==1.2.2`, `pygame==2.6.1`, `Box2D 2.3.5`, Python `3.11`).
- **Algorithms (pure PyTorch, decoder-free, no external RL libraries)**:
  1. `impala_gru_rppo`: 3-stage IMPALA ResNet + 1-layer GRU + Recurrent PPO (`Beta` distribution, `action_mode=2d_split`, `action_repeat=2`).
  2. `compact_r2dreamer`: Compact decoder-free, augmentation-free R2-Dreamer (4-layer stride-2 CNN + Categorical RSSM + Barlow Twins redundancy reduction, `action_mode=2d_split`, `action_repeat=2`).
- **Shared observation preprocessing**: 4-channel `64x64` spatial input (RGB + Color-Sobel edge magnitude, preserving isoluminant road/grass boundaries) + luminance-based `7`-dim HUD telemetry.
- **Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM), `16`-core CPU (`1` core reserved during heavy runs).
- **Seed hygiene**: All tuning and checkpoint selection used validation seeds `1000..1009`. `starter/validate.py` seeds (`42, 123`) and held-out test seeds (`2000..2019`) were never used for tuning.

---

## 2. Phase 1 — `impala_gru_rppo` Shaping, Action Space & First Plateau

1. **Tooling & track reuse**: Built `scripts/render_videos.py` (`singular` telemetry overlay + `aggregate` ghost pack with static per-run colors and white-outline leader highlight). Added `TrackRepeatWrapper(repeat_episodes=5)`.
2. **Off-track & loiter shaping ablation**:
   - Linear off-track hinge (`0.02`) jumped `u0030` seed `1003` completion from `36.7%` to `49.3%`.
   - Harsh exponential (`0.02 / 0.25`) + loiter (`0.15`) destabilized the critic (`vf_loss` spiked to `101.3`, seed `1003` dropped to `20.7%`).
   - Soft exponential (`0.01 / 0.12`) + loiter (`0.05`) won cleanly (`48.3%` at `u0030`, `50.3%` peak at `u0050`, `27.1%` 6-seed mean at `100u`).
3. **`2×2` entropy & stall-cutoff ablation (`50u`)**: Combining `ent_coef: 0.010 -> 0.002` with `stall_no_reward_steps: 40` (`2d_both`) jumped 6-seed mean to **`44.9%` (`349.0` R)** and cleared the seed `1000` hairpin (`49.8%` vs `16–22%`).
4. **`2d_split` vs `3d_raw` (`8` runs, `50u`)**: Every `3d_raw` run collapsed under Beta PPO (negative entropy `-0.02` to `-0.54`, high KL `0.26–0.43`). Best `3d_raw` (`21.2%`) trailed worst `2d_split` (`26.8%`).
5. **1,000-update parallel run (`2d_both` vs `2d_base`)**: Both discovered real braking inside `2d_split`. `both_u1000` led all 20 checkpoints at **`59.0%` / `481.8` R** (`118.2` brake steps).
6. **Full-checkpoint continuation (`u0001–u3033`, `8.74M` frames)**:
   - Exact full-checkpoint resume (`model + optimizer`) eliminated the `-25%` regression seen with inference-only resumes.
   - `u3000` reached **`92.9%` mean / `829.5` R** (`min=72.3%`, `max=98.7%`) on `seeds 1000..1009`.
   - Policy then plateaued: `approx_kl` dropped `24×` (`0.00996 -> 0.00041`), `clipfrac` dropped `59×` (`0.07760 -> 0.00131`).

---

## 3. Phase 2 — Unlocking `impala_gru_rppo` (`92.9% → 98.31%`)

A code and Adam-state audit revealed why `u3000` stalled with `avg_gas=0.403` (never crashing, simply running out of the 1,000-step budget):
1. **1,000× actor gradient starvation**: With unnormalized returns (`V ~ 200–350`) and `vf_coef=0.5`, raw global `grad_norm` hit `245–724`. Global `clip_grad_norm_(0.5)` divided actor gradients by `500–1450×` (Adam `sqrt(exp_avg_sq)`: `actor=4.5e-5` vs `critic=1.92e-3`, `encoder=3.33e-3`).
2. **Broken value clipping**: `clip_vf=0.2` on scale-300 returns was a `0.07%` trust region.

**Fix sequence**:
- First aggressive restart (`lr=6e-5, vf_coef=0.005, offtrack=0`) over-perturbed the shared encoder (`u0050`: `80.6%`), though seed `1003` jumped `72.3% -> 93.0%`.
- Tight trust-region restart (`rppo_u3000_tight_polish`, `lr=2e-5 -> 3e-6, critic_warmup=10, clip_coef=0.1, vf_coef=0.02, offtrack=0.003`): `u0050` hit **`93.5%` (`max=100.0%`)**, then spun out on hairpins as MSE critic spikes reached `grad_norm=141–196`.
- **Breakthrough fix (`detach_critic=True`, `huber_critic_delta=10.0`, separate `clip_grad_norm_(0.5)`)**: Isolated `encoder+gru+actor` from critic spikes (`grad_norm` dropped **`196 → 2–3`**).
  - `rppo_u0050_detach_polish/u0150.pt`: **STD `95.6%` (`min=89.3%, max=100.0%`)**, **RAND `93.4%` (`max=100.0%`)**, **3-regime val avg `94.1%`**.
  - `rppo_u0150_speed_polish/u0150.pt` (midpoint `offtrack=0.006`): **STD `97.0%` (`min=90.9%, max=100.0%`)**, RAND `87.9%`, 3-reg val avg `90.9%`.
  - **Model Soup / SWA (`soup_swa_s125_s150_s175`)**: Recovered `RAND` from `87.9% -> 92.4%` while holding `STD` at `96.7%` (3-reg val avg `93.9%`).
- **Frozen selection (strictly on validation `1000..1009`)**: `runs/rppo_u0050_detach_polish/checkpoints/u0150.pt` (`94.1%` 3-reg avg).

---

## 4. Phase 3 — Debugging & Transforming `compact_r2dreamer` (`62.9% → 93.61%`)

### Early Stabilization (`0% → 62.9%`)
- **4-way Barlow Twins / entropy probe**: `r2_loss_coef=0.005` was essential; dropping to `0.001` or `0.0` killed actor gradients (`g_act=0.0001`).
- **Bounded `Actor.forward`**: `mean = 2.5 * tanh(mean / 2.5)` + smooth `tanh` `log_std` eliminated `tanh` saturation deadlock.
- **Stabilized polish (`r2_u08000_polish`)**: Flat `lr=3e-4` hit `43.0%` at `400k` and `55.4%` at `u08000` before collapsing (`1.7%`). Polishing from `u08000` (`lr: 6e-5 -> 6e-6`, `grad_clip=5.0`, `train_ratio=64`, `500k` buffer) hit **`62.9%` (`min=52.8%, max=74.4%`)**. Second polish (`r2_polish_v2`) plateaued at `55.6%`.
- **400k optimizer shootout**: `Adam` flat `3e-4` (`43.0%`) > `RMSprop` `2e-4 -> 6e-5` (`15.2%`) > `RAdam` (`8.1%`) > `NAdam` (`1.4%`, brake-locked).

### Root-Cause Audit (`62.9% → 93.61%`)
A CPU diagnostic disproved our initial "low-gas / overly cautious" hypothesis: `r2_u08000_polish/u01000.pt` already ran **`gas=0.88–0.92`**, yet moved at half RPPO's speed (`34–38` vs `70–78`) because it fishtailed full-lock (`|steer|=0.969`, `150/500` sign flips) with weak reward correlation (`r_corr=0.44–0.58`).

Five compounding structural issues were fixed:
1. **All-states imagination (`all_states_imagination=True`)**: Replaced `t=T-1` only (`B=16`) with all `B*(T-1)=496` non-terminal posterior states (`31×` batch, eliminated `t=0..30` episode-start blindspot).
2. **Vectorized `no_grad` REINFORCE actor (`actor_mode="reinforce"`)**: Replaced 15-step dynamics BPTT through `symexp` (which spiked `grad_norm_actor` to `50–276`) with `Normal(tanh(mean), std in [0.1, 1.0]).clamp(-1,1)`, zero-centered online critic baseline (`E[adv]=0`), closed-form `Normal.entropy()`, and matched `_select_action` sampling.
   - `r2_reinforce_v3_400k` achieved **`10×` faster takeoff** (`34.7%` at just `34k` frames vs `350k` before), reaching **`62.1%` mean / `max=92.5%` at `260k` frames** (`r2_v3_cont_400k` peaked at `68.0%`).
3. **World-model action projection + LayerNorm + slow-critic reg (`v4`)**:
   - In `GRUCell(515, 512)`, the 3D action was drowned out `~10×` by 512D `stoch_flat` (Frobenius norm `6.05` vs `29.06`). Added separate projections (`stoch 512->256`, `action 3->64`, each `LayerNorm+SiLU` before `GRUCell(320, 512)`), `LayerNorm` in RSSM/heads/actor/critic, direct linear `Projector(1024, 1152)`, and DreamerV3 slow-critic regularization.
   - **Result**: Steering flips dropped from **`150 → 0`** (`|steer|=0.171`), reward correlation climbed from **`0.37 → 0.84`**.
4. **Vectorized collection (`num_envs=6–8` async)**: Shifted training compute share from `19.2%` to **`74.2–79.0%`**, cutting wall-clock time dramatically while diversifying tracks per batch.
   - `r2_v4_vec_cont_gas_580k` climbed monotonically: `64.6% (u4k) -> 75.9% (u8k) -> 81.0% (u12k) -> 87.6% (u13k) -> 90.1% (u14k) -> 90.9% (u15k)`.
   - `r2_v4_polish_95plus` reached **`91.4%` STD (`min=86.4%, max=96.7%`)** and R2-Dreamer's first `100.0%` track (`u03000`).
5. **Zero-training `hard_argmax` inference fix**: Training always fed **hard one-hot `stoch`**, while `R2DreamerAgent` fed soft `post_probs`. Switching to deterministic `one_hot(post_probs.argmax(-1))` jumped `g_u14000` on validation `1000..1009` from **`89.0% → 93.0%` 3-regime avg (`88.4% → 94.5%` RAND/FULL!)** and `p_final_u18501` STD from **`79.5% → 93.5%`** with zero extra latency.

- **Frozen selection (strictly on validation `1000..1009`)**: `runs/r2_v4_vec_cont_gas_580k/checkpoints/u14000.pt` (`93.0%` 3-reg avg with `hard_argmax`).

### What We Will Not Repeat
- `action_mode: 3d_raw` under Beta PPO (collapses).
- Harsh shaping (`offtrack_exp_scale=0.25`, `loiter_penalty=0.15`) or flat positive on-track bonuses.
- Resuming RPPO from stripped inference-only checkpoints (drops ~25%).
- Unbounded `SquashedNormal` + `log_std_max=2.0` or dynamics BPTT through `symexp`.
- Alternative optimizers (`RAdam`, `NAdam`, decayed `RMSprop`) when `Adam` is well-conditioned.
- Mismatched `_select_action` vs training distributions or soft-probs vs hard one-hot RSSM inference.

---

## 5. Final Official 20-Seed Benchmark (`seeds 2000..2019`, Unmodified `CarRacing-v3`)

| Metric | `impala_gru_rppo` (`detach_u0150`) | `compact_r2dreamer` (`g_u14000` + `hard_argmax`) |
| --- | ---: | ---: |
| **Standard (`DR=False`)** | `94.65% ± 9.96%` (med `98.56%`, `R=860.59`, min `68.23%`, max `100.0%`) | `92.92% ± 3.59%` (med `92.68%`, `R=830.49`, min `83.59%`, max `100.0%`) |
| **Randomized (`DR=True`)** | **`98.31% ± 2.26%`** (med `98.86%`, `R=892.25`, min `90.55%`, max `100.0%`) | **`93.61% ± 5.35%`** (med `94.04%`, `R=836.09`, min `74.92%`, max `98.85%`) |
| **Strict Full Lap (`DR=True, 1.0`)** | **`98.31% ± 2.26%`** (`R=892.25`, `90% >= 95%`) | **`93.61% ± 5.35%`** (`R=836.09`, `45% >= 95%`) |
| **Cumulative Env Frames** | `9,408,000` | **`727,944` (`12.9×` fewer)** |
| **Cumulative Wall-Clock** | `9.19 h` (`collect 6.69 h / 72.8%`, `update 2.50 h / 27.2%`) | **`3.60 h` (`collect 0.93 h / 25.8%`, `update 2.67 h / 74.2%`)** |
| **CPU Latency (mean / med / p95)** | `2.350 / 2.058 / 5.538 ms/step` | **`2.234 / 2.161 / 4.604 ms/step`** |
| **GPU Latency (mean / med / p95)** | `2.770 / 1.868 / 6.345 ms/step` | `3.293 / 2.492 / 7.999 ms/step` |
| **Inference Weights** | `4.05 MiB` (`42` tensors) | `18.76 MiB` (`56` tensors) |
| **Isolated `starter/validate.py`** | **PASS** (`42=885.87`, `123=865.84`) | **PASS** (`42=864.66`, `123=747.83`) |
| **Repo Quality Gates** | `ruff check .` clean | `67 / 67 pytest` PASS |
