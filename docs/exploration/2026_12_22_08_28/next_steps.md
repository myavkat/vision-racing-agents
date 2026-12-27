# Next Steps

## 1. Continue `2d_both` (`u1000 -> u2000`)

- Start from `runs/rppo_2d_both_1k/checkpoints/u1000.pt` (`59.0%` mean completion, `481.8` mean reward on `seeds 1000..1009`).
- Use `critic_warmup_updates: 10` (freeze encoder, GRU, and actor while the fresh critic adapts to the `u1000` policy).
- Use `num_envs: 15`, `rollout_steps: 96` (`2,880` env frames/update, leaving 1 CPU core free out of 16).
- Fine-tuning schedule: `lr_start: 1.5e-4 -> lr_end: 1.5e-5`, `ent_coef_start: 0.004 -> ent_coef_end: 0.001`, `stall_no_reward_steps: 40`, `track_repeat: 5`, `soft` penalties (`0.01 / 0.12 / 0.05`).
- Save snapshots every `100` updates (`u0100..u1000`, corresponding to `u1100..u2000` cumulative).
- If finished before `12:00`: evaluate all snapshots on `seeds 1000..1009` in descending `mean%`, render a comparison MP4, and continue training until `12:00`.

## 2. Algorithm 2 (`compact_r2dreamer`)

- Once `impala_gru_rppo` passes its target validation range, train `compact_r2dreamer` with the same `track_repeat: 5`, `soft` shaping (`0.01 / 0.12 / 0.05`), and `stall_no_reward_steps: 40`.

## 3. Final Benchmark & Submission

- Evaluate the selected checkpoint of each algorithm on held-out test seeds `2000..2019` using `scripts/evaluate.py`.
- Rebuild `dist/Group_XX/` via `scripts/package_submission.py` and verify with isolated CPU `starter/validate.py`.
- Generate learning-curve plots and compile the 2-page report in `report/`.
