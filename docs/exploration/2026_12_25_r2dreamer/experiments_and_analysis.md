# `compact_r2dreamer` Experiments & Analysis — 2026-12-25

All validation evaluations ran on **unmodified `CarRacing-v3`** (`domain_randomize=False`, `continuous=True`, `seeds 1000..1009`, `1000` steps unless noted).

## 1. Initial Diagnosis & Root-Cause Fix

- First `400k` attempt (`ent_coef=3e-4`, `r2_loss_coef=0.05`, unbounded `Actor.forward`): stalled at `ep_ret=-3.87` after `1,225` updates (`entropy=-1.51`, `grad_norm_actor=0.006`, `wm_barlow_weighted=5.48/7.87`).
- First probe (`ent_coef=5e-3`, `r2_loss_coef=0.005`, `actor_log_std_min=-2.5`, `30k` frames): fixed Barlow balance (`3.42 -> 0.97`), but pinned `entropy=+6.84` (`mean%=1.6%`).
- **Root cause found on `u01000.pt`**: unbounded actor `mean` drifted into `tanh` saturation, pinning actions at `[steer=+1.0, gas=+0.995, brake=0.0]` (`std=0.0`, `g_act=0.0002`), while hard `log_std` clamping froze `ent=+2.338`.
- **Fix** ([model.py](../../../src/vision_racing/algos/compact_r2dreamer/model.py)):
  - Smooth mean bound: `mean = 2.5 * torch.tanh(mean / 2.5)`.
  - Smooth DreamerV3 `tanh` `log_std` mapping (removed hard clamp wall).
  - Verified: `g_act` jumped `0.0002 -> 0.027–0.365` (`130–1,000x` stronger), `seed1000` steer `std` rose `0.000 -> 0.544`.

## 2. 4-Way Parameter Probe (`25.6k` env frames, `500` steps, `seeds 1000..1009`)

| Rank | Probe | `rep_loss` | `ent_coef` | `r2_loss_coef` | Mean % | Mean R | Final `ent` | Final `g_act` | `barlow_w` |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **`p1_r2_e1e3`** | `r2dreamer` | `1.0e-3` | `0.005` | **`4.5%`** | **`-5.1`** | **`+2.34`** | **`0.2130`** | **`1.10`** |
| 2 | `p2_dr_e1e3` | `dreamer` | `1.0e-3` | `0.0` | `1.7%` | `-33.5` | `+6.84` | `0.0001` | `0.00` |
| 3 | `p3_r2_e3e4_b005` | `r2dreamer` | `3.0e-4` | `0.005` | `1.6%` | `-34.1` | `-2.12` | `0.0046` | `1.17` |
| 4 | `p4_r2_e1e3_b001` | `r2dreamer` | `1.0e-3` | `0.001` | `0.7%` | `-43.3` | `+6.84` | `0.0001` | `0.42` |

Key finding: Barlow Twins is essential for this decoder-free world model (`p2` and `p4` both lost actor gradients).

## 3. Bounded-Actor `400k` Run (`runs/r2dreamer_bounded_400k`, `1h54m`)

| Rank | Checkpoint | Mean % | Mean R | Mean `brake` | Min % | Max % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **`final` (`~u06250`)** | **`43.0%`** | **`308.8`** | `71.6` | **`26.4%`** | **`68.9%`** |
| 2 | `u06000` | `30.0%` | `165.1` | `89.0` | `13.7%` | `41.5%` |
| 3 | `u05000` | `9.5%` | `-4.8` | `23.0` | `5.7%` | `17.2%` |
| 4 | `u01000` | `2.4%` | `-76.5` | `0.0` | `2.0%` | `2.6%` |
| 5 | `u03000` | `1.6%` | `-84.1` | `0.0` | `1.2%` | `1.9%` |
| 6 | `u04000` | `1.6%` | `-84.2` | `0.0` | `1.3%` | `1.9%` |
| 7 | `u02000` | `0.7%` | `-93.3` | `1000.0` | `0.6%` | `0.7%` |

Hairpin seed `1000` jumped `1.7% (u04000) -> 9.2% (u05000) -> 13.7% (u06000) -> 68.6% (final, 589.42 reward)`.

## 4. `1M`-Frame Continuation (`runs/r2dreamer_bounded_cont_1M`, `4h48m`)

Resumed from `runs/r2dreamer_bounded_400k/train_latest.pt` (`u06000`, full `world_model`, `actor`, `critic`, `target_critic`, all 3 optimizers, and `return_normalizer`).

| Rank | Checkpoint | Mean % | Mean R | Mean `brake` | Min % | Max % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **`u08000`** | **`55.4%`** | **`453.8`** | `76.4` | **`42.5%`** | `70.2%` |
| 2 | `u04000` | `52.6%` | `425.7` | `78.6` | `17.7%` | **`80.0%`** |
| 3 | `u11000` | `46.2%` | `362.4` | `90.4` | `40.2%` | `53.8%` |
| 4 | `u12000` | `44.4%` | `344.2` | `64.2` | `27.5%` | `58.4%` |
| 5 | `u10000` | `43.3%` | `333.1` | `114.6` | `38.3%` | `51.8%` |
| 6 | `u09000` | `36.2%` | `262.2` | `100.4` | `29.1%` | `46.1%` |
| 7 | `u01000` | `35.0%` | `249.7` | `120.4` | `23.6%` | `48.7%` |
| 8 | `u07000` | `20.3%` | `103.0` | `76.6` | `12.3%` | `25.4%` |
| 9 | `u03000` | `12.6%` | `21.4` | `92.6` | `3.9%` | `22.3%` |
| 10 | `u13000` | `12.1%` | `21.2` | `68.2` | `9.2%` | `16.8%` |
| 11 | `u06000` | `6.5%` | `-35.2` | `117.4` | `5.0%` | `8.9%` |
| 12 | `u02000` | `4.8%` | `-51.7` | `39.2` | `3.0%` | `7.8%` |
| 13 | `u05000` | `4.3%` | `-56.9` | `87.0` | `1.6%` | `7.1%` |
| 14 | `final` | `1.8%` | `-81.8` | `87.4` | `1.5%` | `2.5%` |
| 15 | `u14000` | `1.7%` | `-83.2` | `112.8` | `1.5%` | `1.9%` |
| 16 | `u15000` | `1.7%` | `-83.5` | `80.0` | `1.3%` | `1.9%` |

## 5. Head-to-Head vs `impala_gru_rppo` (`seeds 1000..1009`)

| Algorithm | Best Checkpoint | Env Frames | Mean % | Mean R | Seed `1000` (hairpin) | Stability |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`impala_gru_rppo`** | `u3000` | `8.64M` | **`92.9%`** | **`829.5`** | **`95.6%` (`868.93`)** | Smooth plateau (`kl=0.0004`) |
| `compact_r2dreamer` | `u08000` | `~0.9M` | `55.4%` | `453.8` | `51.5%` (`420.96`) | Oscillated; collapsed after `u12000` |

## 6. Key Artifacts

- Merged training metrics CSV: [r2dreamer_metrics.csv](r2dreamer_metrics.csv)
- Videos (under `runs/previews/`):
  - `r2_probe_4way_seed1000_top3.mp4`
  - `r2dreamer_400k_takeoff_seed1000_top3.mp4`
  - `r2dreamer_400k_final_singular_seed1000.mp4`
  - `compare_rppo_vs_r2dreamer_seed1000_top3.mp4`
  - `r2dreamer_champ_u08000_singular_seed1000.mp4`
- Active best checkpoint: `runs/r2dreamer_bounded_cont_1M/checkpoints/u08000.pt` (and full training state `train_checkpoints/u08000.pt`).

## 7. Stabilized Continuation (`r2_u08000_polish` & `r2_polish_v2`)

Upgrades applied to [trainer.py](../../../src/vision_racing/algos/compact_r2dreamer/trainer.py) and [compact_r2dreamer.yaml](../../../configs/compact_r2dreamer.yaml):
- Linear LR decay (`lr_final_scale: 0.1`), `grad_clip: 5.0`, `train_ratio: 64`, `replay_capacity_frames: 500000`.
- Live `episode_completion_mean` (20-ep rolling track %) and `lr_scale` logged in `metrics.jsonl`.
- Optional `optimizer_type` (`adam`, `adamw`, `radam`, `nadam`, `rmsprop`).

### `r2_u08000_polish` (`500k` frames from `u08000.pt`, `lr: 6e-5 -> 6e-6`, `2h14m`)
Eliminated the late collapse — every snapshot `u00500..u03500` stayed `52.2–62.9%`:
- **`u01000` (new best R2-Dreamer champion)**: **`62.9%` mean completion / `528.5` mean reward** (`min=52.8%`, `max=74.4%`, `brake=66.8`).
- `u02500`: `55.8%`, `u02000`: `55.2%` (`max=77.0%`), `u03500`: `53.7%`, `u00500`: `53.1%`, `u01500`: `52.3%`, `u03000`: `52.2%`, `final`: `43.6%`.

### `r2_polish_v2` (`500k` frames from `r2_u08000_polish/u01000.pt`, `lr: 3e-5 -> 3e-6`, `2h19m`)
Plateaued below `62.9%`: best `u01000` = `55.6%` (`meanR=455.8`), others `45.7–51.5%`. Stopped polishing this Adam branch.

## 8. Optimizer Shootout (From Scratch, `400k` Frames, `train_ratio=32`, `500k` Buffer)

- **`r2_scratch_stable_1M` (Adam, `lr: 1.5e-4 -> 1.5e-5`, `train_ratio=64`)**: killed at `576k` frames (`~2%` live completion) — too slow/gentle to trigger takeoff.
- **`r2_exp_radam_400k` (RAdam, `lr: 3e-4 -> 9e-5`)**: finished `2h10m`, peaked at **`8.1%`** (`u05000`), `u06000`: `5.0%`, `final`: `3.7%`. Much slower than Adam (`43.0%` at `400k`).
- **`r2_exp_nadam_400k` (NAdam, `lr: 3e-4 -> 9e-5`)**: finished `2h12m`, **collapsed (brake-locked)**. `u04000`: `1.4%` (`R=-85.5`, `brake=0.0`); all other snapshots and `model_inference.pt`: `0.7%` (`R=-93.3`, `brake=998–1000`).
- **`r2_exp_rmsprop_400k` (RMSprop, `lr: 2e-4 -> 6e-5`)**: finished `2h09m`, peaked at **`15.2%`** (`u06000`, `R=51.7`, `brake=56.2`), `model_inference.pt`: `14.8%` (`R=47.8`). Climbing late (`u04000: 4.5% -> u05000: 8.5% -> u06000: 15.2%`) and nearly double `RAdam` (`8.1%`), but still well behind `Adam` (`43.0%` at `400k`).

| Optimizer | LR Schedule | Peak Comp (`400k`) | Final Comp | Notes |
| --- | --- | ---: | ---: | --- |
| `Adam` | `3e-4` (flat) | **`43.0%`** | `43.0%` | Clear winner; reached `55.4%` at `u08000` and `62.9%` after polish |
| `RMSprop` | `2e-4 -> 6e-5` | `15.2%` (`u06000`) | `14.8%` | Climbing steeply late; healthy brake/entropy |
| `RAdam` | `3e-4 -> 9e-5` | `8.1%` (`u05000`) | `3.7%` | Too slow at `400k` |
| `NAdam` | `3e-4 -> 9e-5` | `1.4%` (`u04000`) | `0.7%` | Brake-locked (`brake=1000/1000`) |

## 9. Supervisor Audit & Breakthrough Fixes (Dec 27, 2026)

CPU diagnostics on `r2_u08000_polish/u01000.pt` (`62.9%`) **disproved** the low-gas hypothesis: it already ran `gas=0.88–0.92` (`2×` RPPO's `0.40`), but suffered `|steer|=0.969` with `150/500` full-lock sign flips (`spd=34–38`), accel `log_std` pinned at `-2.50`, and weak `r_corr=0.44–0.58`.

### Structural Bugs Fixed in `compact_r2dreamer`
1. **All-states imagination (`all_states_imagination=True`)**: Replaced `t=T-1` only (`B=16`) with all `B*(T-1)=496` non-terminal posterior states (eliminated episode-start `t=0..30` blindspot, `31×` batch).
2. **Vectorized `no_grad` REINFORCE actor (`actor_mode="reinforce"`)**: Replaced 15-step dynamics BPTT through `symexp` (which spiked `grad_norm_actor` to `50–276`) with `Normal(tanh(mean), std in [0.1, 1.0]).clamp(-1,1)`, zero-centered unbiased online critic baseline (`adv = (G - V_online) / scale; adv -= adv.mean()`), and exact closed-form `Normal.entropy()`. Fixed `_select_action` collection mismatch to match training distribution.
3. **Direct linear Barlow Twins projector**: `Projector(1024, 1152)` (removed 256D bottleneck).
4. **Unconditional LR application on `resume_from`**: Fixed flat-LR resume silently ignoring YAML `lr_wm/lr_actor/lr_critic`.
5. **World-model & vectorization upgrades (`v4`)**: Backward-compatible `use_layernorm=True`, `project_dyn_inputs=True` (`stoch 512→256`, `action 3→64`, each `LayerNorm+SiLU` before `GRUCell(320, 512)`), DreamerV3 slow-critic regularizer (`slow_critic_reg=True`), and multi-env `num_envs=6` async collection (`collect_fraction` dropped `80.7% → 26.0%`, **`train_fraction = 74.0%`**!).

### Breakthrough Results (`seeds 1000..1009`, standard `CarRacing-v3`, `1000` steps)
- **Killed early (saved compute)**: `r2_exp_adam_flat_unmod_400k` (collapsed `ent=-2.16` at `42k`), `r2_fix_reinforce_400k` (brake-locked `comp=0.7%`, biased lagged target baseline + `SquashedNormal` rail singularity), `r2_fix_reinforce_v2_400k` (`ent=2.828` pinned at ceiling under `ent_coef=3e-3`).
- **`r2_reinforce_v3_400k`** (`1` env, `ent_coef=3e-4`, `pretrain=1000`, `actor_warmup=50`, `train_ratio=16`, resumed WM+critic from `v2 u03000` with fresh actor):
  - `u01000` (`34k` frames!): **`34.7%` mean / `239.5` R** (`10×` faster takeoff than old `350k`!).
  - `u05000`: `59.7%` (`max=85.0%`), `u07000`: `60.6%` (`max=84.7%`).
  - **`u08000` (`260k` frames!): `62.1%` mean / `521.5` R (`min=38.5%`, `max=92.5%`, `brake=101.4`, `gas=0.543`)**; live stoch hit **`68.3%` / `608.1` R**.
  - Active continuation: `runs/r2_v3_cont_400k` (`+400k`, `lr: 1.5e-4 / 5e-5 / 5e-5 → 0.1×`).
- **`r2_reinforce_v4_vec_800k`** (`6` async envs, `use_layernorm=True`, `project_dyn_inputs=True`, `slow_critic_reg=True`, `track_repeat=2`):
  - `u04000` (`148k` frames): **`51.6%` mean / `411.7` R** (`max=79.9%`, `brake=40.0`).
  - `u06000` (`220k` frames): `48.1%` mean (`s=1000: 62.5%`, beating `v3_u8k`'s `53.6%`!). **Diagnostic win**: `s=1000`: `|steer|=0.171`, `flips=0`, `spd=54.3` at `gas=0.347`, `r_corr=0.661` (`pr=0.83 vs tr=1.05`); `s=1003`: `67.0%`, `|steer|=0.169`, `flips=0`, **`r_corr=0.749`** (`pr=0.98 vs tr=1.14` — highest world-model reward calibration across all runs!).
  - Active continuation: `runs/r2_v4_vec_cont_gas_580k` (restarted from `u06000` with `offtrack=0.01/0.12`, `ent_coef=6e-4`).

### RPPO Parallel Breakthrough (`impala_gru_rppo`)
- Root cause of `92.9%` plateau: **`1,000×` actor gradient starvation** (`vf_coef=0.5` on scale-300 returns → `grad_norm=245–724` clipped to `0.5`) + broken `clip_vf=0.2` (`0.07%` trust region).
- Fix (`detach_critic=True`, `huber_critic_delta=10.0`, separate `clip_grad_norm_(0.5)`): `grad_norm` dropped **`196 → 2–3`**.
- **New RPPO Champion**: `runs/rppo_u0050_detach_polish/checkpoints/u0150.pt` — **STD `95.6%` mean / `859.4` R (`min=89.3%`, `max=100.0%`, `brake=95.4`, `gas=0.413`)**, **RAND `93.4%` mean / `852.8` R (`max=100.0%`)**.
- Active final polish: `runs/rppo_u0150_speed_polish` (`8` envs, `300u`, `offtrack=0.006/0.12`, `loiter=0.03`, `lr: 1.2e-5 → 2e-6`, snapshots every `25u`).

## 10. Overnight Results (`2026-12-27`, `seeds 1000..1009`, `1000` steps)

### `compact_r2dreamer` (`v4` Crushed `90%+`!)
| Run / Checkpoint | Regime | Mean Comp | Min | Max | Mean R | Brake | Gas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r2_v3_cont_400k/u06000.pt` | STD | `63.8%` | `35.9%` | `94.5%` | `531.4` | `80.2` | `0.604` |
| `r2_v3_cont_400k/u10000.pt` | STD | `68.0%` | `41.1%` | `87.5%` | `561.7` | `81.8` | `0.609` |
| `r2_v3_cont_400k/u12000.pt` | STD | `66.4%` | `25.6%` | `93.3%` | `557.5` | `75.2` | `0.566` |
| `r2_v4_vec_cont_gas_580k/u04000.pt` | STD | `64.6%` | `38.9%` | `82.6%` | `545.7` | `60.4` | `0.458` |
| `r2_v4_vec_cont_gas_580k/u08000.pt` | STD | `75.9%` | `46.7%` | `89.0%` | `659.3` | `62.0` | `0.430` |
| `r2_v4_vec_cont_gas_580k/u12000.pt` | STD | `81.0%` | `48.3%` | `93.1%` | `710.1` | `59.6` | `0.406` |
| `r2_v4_vec_cont_gas_580k/u13000.pt` | STD | `87.6%` | `70.9%` | `93.8%` | `775.9` | `69.8` | `0.405` |
| `r2_v4_vec_cont_gas_580k/u14000.pt` | STD | **`90.1%`** | `81.3%` | `94.0%` | `800.8` | `66.0` | `0.393` |
| `r2_v4_vec_cont_gas_580k/u14000.pt` | RAND | **`88.4%`** | `66.0%` | **`98.2%`** | `783.9` | `56.8` | `0.393` |
| **`r2_v4_vec_cont_gas_580k/u15000.pt`** | **STD** | **`90.9%`** | **`82.9%`** | **`96.9%`** | **`809.3`** | `62.6` | `0.350` |
| `r2_v4_vec_cont_gas_580k/u15000.pt` | RAND | `86.0%` | `62.5%` | `96.9%` | `759.8` | `59.2` | `0.405` |
| `r2_v4_vec_cont_gas_580k/u16000.pt` | STD | `80.0%` | `26.9%` | `92.5%` | `699.7` | `67.4` | `0.405` |

### `impala_gru_rppo` (`97.0%` STD!)
| Run / Checkpoint | Regime | Mean Comp | Min | Max | Mean R | Brake | Gas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rppo_u0050_detach_polish/u0150.pt` | STD | `95.6%` | `89.3%` | `100.0%` | `859.4` | `95.4` | `0.413` |
| **`rppo_u0050_detach_polish/u0150.pt`** | **RAND** | **`93.4%`** | `52.5%` | `100.0%` | **`852.8`** | `42.5` | `0.430` |
| **`rppo_u0150_speed_polish/u0150.pt`** | **STD** | **`97.0%`** | **`90.9%`** | **`100.0%`** | **`877.4`** | `86.3` | `0.413` |
| `rppo_u0150_speed_polish/u0150.pt` | RAND | `87.9%` | `44.9%` | `100.0%` | `794.5` | `41.4` | `0.426` |
| `rppo_u0150_speed_polish/u0300.pt` | STD | `95.5%` | `90.0%` | `100.0%` | `857.1` | `87.3` | `0.435` |
| `rppo_u0150_speed_polish/u0300.pt` | RAND | `88.8%` | `36.1%` | `100.0%` | `796.4` | `48.0` | `0.440` |

### RPPO 3-Regime Validation Model Soup / SWA (`seeds 1000..1009`, `1000` steps)
| Candidate | STD | RAND | FULL (`1.0`) | 3-REG AVG | STD R | RAND R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`detach_u0150`** (`rppo_u0050_detach_polish/u0150.pt`) | `95.6%` | **`93.4%`** | **`93.4%`** | **`94.1%`** | `859.4` | **`852.8`** |
| `soup_swa_s125_s150_s175` | **`96.7%`** | `92.4%` | `92.4%` | `93.9%` | **`870.8`** | `837.1` |
| `soup_2way_d150_s150` | `95.6%` | `91.8%` | `91.8%` | `93.0%` | `850.8` | `836.8` |
| `soup_3way_d150_s150_s300` | `94.1%` | `91.6%` | `91.6%` | `92.5%` | `844.6` | `836.0` |
| `speed_u0300` | `95.5%` | `88.8%` | `88.8%` | `91.0%` | `857.1` | `796.4` |
| `speed_u0150` | `97.0%` | `87.9%` | `87.9%` | `90.9%` | `877.4` | `794.5` |
| `soup_swa_dr200_225_250` | `87.0%` | `75.0%` | `75.0%` | `79.0%` | `769.6` | `654.1` |

Selected **`rppo_u0050_detach_polish/checkpoints/u0150.pt`** strictly on validation 3-regime mean (`94.1%`). Official 20-seed `test` eval (`2000..2019`) launched into `runs/eval/rppo_final_test`.

## 11. Zero-Training `hard_argmax` Fix & Final Frozen Selection (`seeds 1000..1009`)

Fixed the train/eval mismatch in `agent_adapter.py`: training/imagination always feeds **hard one-hot `stoch`**, whereas `deterministic=True` inference previously fed soft `post_probs`. Switching to deterministic `one_hot(post_probs.argmax(-1))` gave a **free `+4.0%` to `+7.0%` 3-regime jump** with zero training and zero latency cost:

| Candidate | Mode | STD | RAND | FULL (`1.0`) | **3-REG AVG** | STD R | RAND R |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `g_u14000` | `soft_probs` | `90.1%` | `88.4%` | `88.4%` | `89.0%` | `800.8` | `783.9` |
| **`g_u14000`** *(frozen)* | **`hard_argmax`** | `89.9%` | **`94.5%`** | **`94.5%`** | **`93.0%`** | `799.0` | **`845.8`** |
| `g_u15000` | `soft_probs` | `90.9%` | `86.0%` | `86.0%` | `87.6%` | `809.3` | `759.8` |
| `g_u15000` | `hard_argmax` | **`92.5%`** | `90.7%` | `90.7%` | `91.3%` | **`825.4`** | `808.2` |
| `p_u15000` | `soft_probs` | `91.4%` | `86.0%` | `86.0%` | `87.8%` | `814.0` | `760.1` |
| `p_u15000` | `hard_argmax` | `89.5%` | `85.7%` | `85.7%` | `86.9%` | `794.7` | `761.3` |
| `p_final_u18501` | `soft_probs` | `79.5%` | `84.3%` | `84.3%` | `82.7%` | `694.9` | `743.2` |
| `p_final_u18501` | `hard_argmax` | **`93.5%`** | `87.9%` | `87.9%` | `89.7%` | **`834.6`** | `783.2` |

## 12. Official 20-Seed Held-Out Test Results (`seeds 2000..2019`, `1000` steps)

| Metric | `impala_gru_rppo` (`detach_u0150`) | `compact_r2dreamer` (`g_u14000` + `hard_argmax`) |
| --- | ---: | ---: |
| **Standard (`DR=False`)** | `94.65% ± 9.96%` (med `98.56%`, `R=860.59`, min `68.23%`, max `100.0%`) | `92.92% ± 3.59%` (med `92.68%`, `R=830.49`, min `83.59%`, max `100.0%`) |
| **Randomized (`DR=True`)** | **`98.31% ± 2.26%`** (med **`98.86%`**, `R=892.25`, min **`90.55%`**, max **`100.0%`**) | **`93.61% ± 5.35%`** (med **`94.04%`**, `R=836.09`, min `74.92%`, max `98.85%`) |
| **Strict Full Lap (`DR=True, 1.0`)** | **`98.31% ± 2.26%`** (`R=892.25`, `90%` tracks `>=95%`) | **`93.61% ± 5.35%`** (`R=836.09`, `45%` tracks `>=95%`) |
| **CPU Latency (mean / med / p95)** | `2.35 / 2.06 / 5.54 ms/step` | **`2.23 / 2.16 / 4.60 ms/step`** |
| **Isolated `starter/validate.py`** | **PASS** (`seed42=885.87`, `seed123=865.84`) | **PASS** (`seed42=864.66`, `seed123=747.83`) |
| **Weights / Tensors** | `4.05 MiB` / `42` | `18.76 MiB` / `56` |
| **Quality Checks** | `ruff check .` clean, `67/67 pytest` PASS | `no_parent_package_imports: true` |

Outputs:
- `runs/eval/rppo_final_test/{results.json,episodes.csv,summary.csv}`
- `runs/eval/r2_final_test/{results.json,episodes.csv,summary.csv}`
- `dist/Group_XX/{impala_gru_rppo,compact_r2dreamer}/` (both validated cleanly in isolated `/tmp/` folders under `CUDA_VISIBLE_DEVICES=""`).
