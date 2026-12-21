# Video Rendering (`scripts/render_videos.py`)

`scripts/render_videos.py` renders H.264 `.mp4` videos directly through an `ffmpeg` pipe with no intermediate image dumps. It requires `ffmpeg` on `PATH` and saved `model_inference.pt` checkpoints (videos cannot be reconstructed from `metrics.jsonl` or `summary.json` alone because those files only store scalar summaries).

## Modes

| Mode | Purpose | Key Options |
| --- | --- | --- |
| `singular` | Single-run video with translucent left `OBSERVATION` panel (HUD telemetry bars, policy actions, track progress, and `64x64` RGB crop + Color-Sobel edge map). | `--algo`, `--weights`, `--seed`, `--max-steps`, `--domain-randomize`, `--fps`, `--device`, `--out` |
| `aggregate` | Multi-run ghost-pack overlay on one track. Draws older/lower-ranked runs translucent and highlights the leader in solid green with a leaderboard and completion percentage. | `--run` (repeatable `label=algo:weights`), `--seed`, `--camera {best,map,top3}`, `--max-steps`, `--domain-randomize`, `--fps`, `--device`, `--out` |

## Singular Run Example

```bash
.venv/bin/python scripts/render_videos.py singular \
    --algo impala_gru_rppo \
    --weights runs/impala_gru_rppo_smoke/model_inference.pt \
    --seed 1000 --max-steps 400 \
    --out runs/previews/rppo_seed1000.mp4
```

## Aggregate Ghost-Pack Example

Repeat `--run label=algo:weights_path` for each checkpoint or generation.

```bash
.venv/bin/python scripts/render_videos.py aggregate \
    --run "gen1=impala_gru_rppo:runs/gen1/model_inference.pt" \
    --run "gen2=impala_gru_rppo:runs/gen2/model_inference.pt" \
    --run "r2=compact_r2dreamer:runs/r2/model_inference.pt" \
    --seed 1000 --camera top3 --max-steps 400 \
    --out runs/previews/aggregate_seed1000_top3.mp4
```

## Camera Modes (`aggregate`)

- `best`: smoothly follows the current leading car.
- `map`: static view fitted to the full track bounding box.
- `top3`: smoothly tracks and zooms to frame the top 3 cars.

## Notes

- Output paths under `runs/` are gitignored.
- Add `--domain-randomize` to preview runs under randomized palettes.
- Run `.venv/bin/python scripts/render_videos.py <mode> --help` for the full CLI reference.
