# Exploration Checkpoint — 2026-12-22 08:28

## Storyline

This checkpoint records our first systematic iteration loop on `impala_gru_rppo` in `CarRacing-v3` (80/20 `domain_randomize` mix, `track_repeat=5`, unmodified evaluation).

1. **Tooling & smoke gate**: Built [scripts/render_videos.py](../../../scripts/render_videos.py) (`singular` telemetry overlay + `aggregate` ghost pack with `best`, `map`, and `top3` cameras). Updated aggregate rendering to keep static per-run colors and highlight the leader with full opacity and a white outline.
2. **Track reuse (`TrackRepeatWrapper`)**: Added `track_repeat=5` so training stays on each track for 5 consecutive episodes before switching.
3. **Reward shaping (`OffTrackPenaltyWrapper` & `LoiterPenaltyWrapper`)**:
   - Linear off-track hinge (`0.02`) jumped `u0030` seed `1003` completion from `36.7%` to `49.3%`.
   - Harsh exponential off-track (`0.02 / 0.25`) + loiter (`0.15`) destabilized the critic (`vf_loss` spiked to `101.3`) and dropped `u0030` seed `1003` to `20.7%`.
   - **Soft exponential off-track (`0.01 / 0.12`) + loiter (`0.05`)** recovered immediately (`48.3%` at `u0030`, `50.3%` peak at `u0050`) and edged linear on the 100-update 6-seed mean (`171.2 / 27.1%` vs `169.3 / 26.9%`).
4. **2×2 entropy & stall-cutoff ablation (`50u`)**: Combining `ent_coef: 0.010 -> 0.002` with `stall_no_reward_steps: 40` (`2d_both`) produced a large jump: **`349.0 / 44.9%`** 6-seed mean and cleared the seed `1000` hairpin (`49.8%` vs `16–22%`).
5. **`2d_split` vs `3d_raw` braking ablation (8 runs, `50u`)**: Every `3d_raw` run collapsed under Beta PPO (negative entropy `-0.02` to `-0.54`, high KL `0.26–0.43`). Best `3d_raw` (`3d_stall`: `111.7 / 21.2%`) trailed the worst `2d_split` (`2d_ent`: `164.2 / 26.8%`).
6. **Parallel 1,000-update runs (`2d_both` vs `2d_base`)**: Ran both concurrently on 16 CPU cores (`8` envs × `160` steps each) sharing the RTX 3050 Laptop GPU (`1,342 MiB` VRAM, `~4h4m` total). Both discovered braking inside `2d_split`. **`both_u1000` ranked #1 across all 20 checkpoints** at **`59.0%` mean completion / `481.8` mean reward** (`118.2` mean brake steps, `77.8%` on hairpin seed `1000`, `851.9` max reward).

## What We Will Not Repeat

- Do **not** use `action_mode: 3d_raw` with Beta PPO — collapses every cell.
- Do **not** use harsh shaping (`offtrack_exp_scale: 0.25`, `loiter_penalty: 0.15`) — spikes `vf_loss` and slows early learning.
- Do **not** add a flat positive on-track reward — invites parking/crawling reward hacking.
- Do **not** tune on `starter/validate.py` seeds (`42, 123`) or held-out test seeds (`2000..2019`).
- Always set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and `torch.set_num_threads(1)` for parallel CPU evaluation workers.

## Split Documents

- Full quantitative tables & 20-checkpoint ranking: [experiments_and_ablations.md](experiments_and_ablations.md)
- `u0001–u3033` plateau & stability stats (for report): [rppo_plateau_and_stability.md](rppo_plateau_and_stability.md)
- Archived videos (27 MP4s) & checkpoints (25 items, gitignored): [artifacts_index.md](artifacts_index.md)
- Continuation plan (`2d_both` `u1000 -> u2000`) & Algorithm 2 next steps: [next_steps.md](next_steps.md)

## Active Baseline Config

- Winner: `2d_both` (`both_u1000`) — `2d_split`, `track_repeat: 5`, `offtrack_penalty_coef: 0.01`, `offtrack_exp_scale: 0.12`, `loiter_penalty: 0.05`, `ent_coef_start: 0.010`, `ent_coef_end: 0.002`, `stall_no_reward_steps: 40`.
- Resume source kept in `runs/rppo_2d_both_1k/checkpoints/u1000.pt`.
