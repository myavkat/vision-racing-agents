# `impala_gru_rppo` Plateau & Stability Statistics (`u0001–u3033`)

Combined training stability across `runs/rppo_2d_both_full_1800` (`u0001–u1800`) and its exact full-checkpoint resume `runs/rppo_2d_both_full_cont` (`u1801–u3033`, `8.74M` total env frames under 80/20 `domain_randomize=True` + soft exponential off-track + loiter shaping).

## Training Window Summary

| Window (cum updates) | Mean Return | Std Return | Max Return | Mean KL | Mean `clipfrac` | Mean `vf_loss` | Mean `ent` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u0001–u0500` | `413.3` | `198.0` | `859.1` | `0.00996` | `0.07760` | `158.4` | `+0.3781` |
| `u0501–u1000` | `665.1` | `137.6` | `911.9` | `0.00548` | `0.05733` | `165.2` | `+0.1423` |
| `u1001–u1400` | `712.9` | `129.4` | `934.0` | `0.00412` | `0.04210` | `129.5` | `+0.0455` |
| `u1401–u1800` | `761.9` | `117.6` | `922.5` | `0.00151` | `0.01243` | `110.2` | `+0.0052` |
| `u1801–u2200` | `751.2` | `129.2` | `933.4` | `0.00055` | `0.00239` | `104.4` | `+0.0164` |
| **`u2201–u2600`** | **`789.0`** | **`115.1`** | **`942.9`** | `0.00043` | `0.00145` | **`101.6`** | `-0.0273` |
| `u2601–u3033` | `783.5` | `118.7` | `938.2` | `0.00041` | `0.00131` | `109.9` | `+0.0024` |

## Raw Data

- Full per-update CSV (`3,033` rows, `21` columns including `lr`, `ent_coef`, `loss`, `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clipfrac`, `grad_norm`, `episodes_completed`, `episode_return_mean`, `episode_length_mean`, `episode_return_recent_mean`, `collect_time_s`, `update_time_s`, `total_time_s`): [rppo_u0001_u3033_metrics.csv](rppo_u0001_u3033_metrics.csv)

## Report Takeaways

- **Smooth convergence to plateau**: mean return rose from `413.3` (`u0001–u0500`) to `783.5–789.0` (`u2201–u3033`), peaking at **`942.9`** on a single update.
- **Tight policy stability**: `approx_kl` dropped `24×` (`0.00996 → 0.00041`), `clipfrac` dropped `59×` (`0.07760 → 0.00131`), return std fell from `198.0` to `115.1–118.7`, and `vf_loss` fell from `165.2` to `101.6–109.9`.
- **Exact full-checkpoint resume verified**: resuming at `u1800` with full `model_state_dict` + `optimizer_state_dict` kept the curve continuous (`u1401–u1800`: `761.9` vs `u1801–u2200`: `751.2`, `kl=0.00055`), eliminating the `-25%` regression seen earlier with inference-only resumes.
- **Plateau signal**: gains between `u2201–u2600` (`789.0`) and `u2601–u3033` (`783.5`) flattened while `clipfrac` hit `0.0013`, indicating convergence under `lr ≈ 1.4e-5`.
