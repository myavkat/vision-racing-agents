# Archived Artifacts Index (Gitignored)

All binary artifacts listed here live under `docs/exploration/2026_12_22_08_28/` and are ignored by `.gitignore`.

## Videos (`media/`, 27 MP4 files)

| File | Description |
| --- | --- |
| `01_smoke_rppo_seed1000.mp4` | Initial smoke-test RPPO rollout |
| `01_smoke_r2dreamer_seed1000.mp4` | Initial smoke-test R2-Dreamer rollout |
| `02_smoke_rppo_singular_seed1000.mp4` | First singular telemetry-overlay preview |
| `02_smoke_aggregate_seed1000_top3.mp4` | First aggregate ghost-pack preview |
| `03_30u_baseline_progress_seed1000_{top3,map}.mp4` | Baseline 30-update progression (`gen0 + u05..u30`) |
| `04_30u_lin_offtrack_seed1000_top3.mp4` | Linear off-track penalty 30-update progression |
| `04_30u_base_vs_lin_seed1000_top3.mp4` | Baseline vs linear off-track (`u10/20/30`) |
| `05_120u_lin_seed1000_{top3,map}.mp4` | 120-update linear off-track progression |
| `05_120u_lin_u120_singular_seed{1000,1003}.mp4` | Singular telemetry overlay of 120u linear |
| `06_30u_base_lin_exp_seed1000_top3.mp4` | 3-way comparison (`base`, `lin`, harsh `exp`) |
| `07_30u_4way_seed{1000,1003}_top3.mp4` | 4-way comparison (`base`, `lin`, `exp`, `soft`) |
| `08_100u_lin_vs_soft_seed{1000,1003}_top3.mp4` | 100-update `lin` vs `soft` head-to-head |
| `09_50u_2x2_soft_seed{1000,1003}_top3.mp4` | 2×2 `soft` ablation (`base`, `ent`, `stall`, `both`) |
| `10_50u_8way_2d_vs_3d_seed{1000,1003}_top3.mp4` | 8-way `2d_split` vs `3d_raw` comparison |
| `11_1k_u200_seed{1000,1003}_top3.mp4` | 1k runs at `u100/u200` (first static-color video) |
| `12_1k_u500_seed{1000,1003}_top3.mp4` | 1k runs at `u200/u500` |
| `13_1k_final_seed{1000,1003}_top3.mp4` | 1k runs at `u500/u800/u1000` (`both_u1000` `77.8%` on `1000`) |

## Checkpoints (`checkpoints/`, 25 items)

- Old run directories moved from `runs/`:
  - `rppo_progress_demo`, `rppo_offtrack_demo`, `rppo_offtrack_300k`
  - `rppo_exp_loiter_demo`, `rppo_soft_exp_loiter_demo`
  - `rppo_lin_256k`, `rppo_soft_256k`
  - `rppo_ablation_soft_{base,ent,stall,both}`
  - `rppo_3d_soft_{base,ent,stall,both}`
  - `rppo_2d_base_1k`
- Copied intermediate snapshots of `rppo_2d_both_1k`: `u0100.pt` through `u0900.pt`.
- Active resume source left in `runs/rppo_2d_both_1k/checkpoints/u1000.pt`.
