# Cart FSD - End-to-End Autonomy Pipeline

This document covers `scripts/e2e_autonomy.py`, which wires an end-to-end
trajectory policy into your existing cart hardware stack with explicit safety
gating.

Pipeline:

```text
stereo + GPS -> policy trajectory proposal -> safety supervisor -> pedals/steering
```

The policy can be:

- Heuristic fallback (built-in; useful for integration tests), or
- ONNX model (`--policy-onnx`) that outputs steering/speed/brake.
- UniAD-style planner adapter (`--uniad-onnx`) running in `shadow`, `hybrid`, or `primary` mode.
- Optional YOLO ONNX model (`--yolo-onnx`) for hazard gating.

Perception add-ons:

- lane-center detector (image-geometry based) for steering bias
- optional YOLO detector for object-aware emergency stop
- replay video feeds (`--front-wide-video`, `--front-narrow-video`, `--left-video`, `--right-video`)

Safety remains deterministic:

- stop-sign state machine (`approaching -> stopping -> waiting -> cooldown`)
- obstacle stop/caution from stereo depth
- route-complete stop
- firmware heartbeat + e-stop behavior in the script's built-in ODrive/Mega wrappers
- planner health gating (confidence, staleness, latency) before any non-legacy planner gets authority

## Waypoints

Create a CSV with:

```csv
lat,lon
37.427500,-122.169700
37.427700,-122.169200
```

## First Run (No Hardware Motion)

```bash
uv run python scripts/e2e_autonomy.py \
  --waypoints scripts/waypoints.example.csv \
  --dry-run \
  --show \
  --left-cam 0 --right-cam 1 \
  --mock-lat 37.427500 --mock-lon -122.169700 --mock-course-deg 90
```

This verifies:

- stereo capture and depth estimate
- waypoint guidance / heading error generation
- stop-sign detection and stop state machine
- command generation and safety overrides

## Replay Run (Recorded Drive Data, No Stereo Yet)

Use this when you have camera recordings + GPS annotations but no live stereo pipeline:

```bash
uv run python scripts/e2e_autonomy.py \
  --map-route-json ../drive-download/map_route.json \
  --replay-gps-json ../drive-download/gps.json \
  --front-wide-video ../drive-download/front-wide.mp4 \
  --front-narrow-video ../drive-download/front-narrow.mp4 \
  --left-video ../drive-download/cross-left.mp4 \
  --right-video ../drive-download/cross-right.mp4 \
  --no-stereo \
  --depth-fallback-m 80 \
  --planner-mode shadow \
  --telemetry-log artifacts/telemetry/replay_baseline.jsonl \
  --dry-run \
  --mode full \
  --hz 10
```

Notes:

- this consumes all four camera feeds as live-like inputs
- lane detection runs on the primary front feed
- YOLO runs on each available feed when `--yolo-onnx` is provided
- `--planner-mode shadow` logs UniAD planner behavior without actuation authority

## UniAD Shadow / Hybrid / Primary Modes

- `--planner-mode shadow`: UniAD planner runs and is logged, but final control stays on legacy policy.
- `--planner-mode hybrid`: blend legacy + UniAD only when UniAD health checks pass.
- `--planner-mode primary`: prefer UniAD output, still with deterministic fallback to legacy policy.

Jetson-oriented planner runtime options:

- `--jetson-opt`: enable TensorRT -> CUDA -> CPU provider chain.
- `--prefer-fp16`: send FP16 planner input tensors when possible.
- `--uniad-max-latency-ms`: fallback if planner is too slow.
- `--uniad-stale-timeout-s`: fallback if planner outputs are stale.

Paper-oriented full-stack options:

- `--hazard-source uniad|yolo|hybrid` (default `uniad`).
- `--uniad-input-width`, `--uniad-input-height` for multi-camera tensor preprocessing.
- `--uniad-horizon-steps` for planner horizon handling.
- `--uniad-occupancy-cell-m`, `--uniad-occupancy-stop-risk`, `--uniad-occupancy-emergency-risk`, `--uniad-min-ttc-s` for occupancy-based collision gating.
- `--uniad-motion-occupancy-radius-m`, `--uniad-motion-occupancy-risk` for rasterizing motion forecasts into future occupancy.
- `--stop-sign-source off|heuristic|yolo|hybrid` to control stop-sign trigger source.
- `--yolo-hazard-risk-thresh`, `--yolo-hazard-trigger-frames`, `--yolo-hazard-release-frames`, `--yolo-hazard-cameras` for robust YOLO hazard debouncing.
- `--steer-rate-limit-deg-s`, `--steer-filter-tau-s` for lane-centering command smoothing (helps reduce extreme steering snaps).

When your ONNX exposes task-group outputs, runtime parses:

- tracking (`track*`, `det*`, `bbox*`)
- mapping (`map*`, `lane*`, `drivable*`)
- motion (`motion*`, `future*`)
- occupancy (`occ*`, `occupancy*`)
- planning (`plan*`, `waypoint*`, `trajectory*`)

The planner command is generated from occupancy-refined trajectory. When motion
outputs are present, their future agent trajectories are rasterized into the
same occupancy grid before trajectory scoring and TTC checks, then the final
command still passes through deterministic `SafetySupervisor`.

## KPI Baseline + Benchmark

Collect telemetry during runs:

```bash
uv run python scripts/e2e_autonomy.py \
  --map-route-json ../drive-download/map_route.json \
  --replay-gps-json ../drive-download/gps.json \
  --front-wide-video ../drive-download/front-wide.mp4 \
  --front-narrow-video ../drive-download/front-narrow.mp4 \
  --left-video ../drive-download/cross-left.mp4 \
  --right-video ../drive-download/cross-right.mp4 \
  --no-stereo \
  --depth-fallback-m 80 \
  --planner-mode shadow \
  --hazard-source uniad \
  --run-tag baseline_shadow \
  --telemetry-log artifacts/telemetry/baseline_shadow.jsonl \
  --dry-run
```

Evaluate against KPI contract:

```bash
uv run python scripts/benchmark_autonomy_log.py \
  --telemetry artifacts/telemetry/baseline_shadow.jsonl \
  --kpi-contract docs/uniad_kpi_contract.json \
  --run-tag baseline_shadow \
  --enforce
```

## Train YOLO From Replay Videos

If you do not have a labeled YOLO dataset yet:

```bash
uv run python scripts/train_yolo_replay.py \
  --epochs 4 \
  --sample-every 20 \
  --max-frames-per-video 120 \
  --batch 16 \
  --export-onnx
```

Outputs:

- `artifacts/yolo_replay/runs/cart-yolo/weights/best.pt`
- `artifacts/yolo_replay/cart_yolo.onnx`

Then run replay autonomy with that model:

```bash
uv run python scripts/e2e_autonomy.py \
  --map-route-json ../drive-download/map_route.json \
  --replay-gps-json ../drive-download/gps.json \
  --front-wide-video ../drive-download/front-wide.mp4 \
  --front-narrow-video ../drive-download/front-narrow.mp4 \
  --left-video ../drive-download/cross-left.mp4 \
  --right-video ../drive-download/cross-right.mp4 \
  --yolo-onnx artifacts/yolo_replay/cart_yolo.onnx \
  --yolo-conf-thresh 0.05 \
  --no-stereo \
  --depth-fallback-m 80 \
  --dry-run \
  --mode full
```

Recommended replay-tuning preset (reduces false YOLO stops):

```bash
uv run python scripts/e2e_autonomy.py \
  --map-route-json ../drive-download/map_route.json \
  --replay-gps-json ../drive-download/gps.json \
  --replay-ego-jsonl ../drive-download/ego.jsonl \
  --replay-control-jsonl ../drive-download/control.jsonl \
  --front-wide-video ../drive-download/front-wide.mp4 \
  --front-narrow-video ../drive-download/front-narrow.mp4 \
  --left-video ../drive-download/cross-left.mp4 \
  --right-video ../drive-download/cross-right.mp4 \
  --planner-mode primary \
  --uniad-onnx artifacts/models/uniad_tiny_dummy.onnx \
  --hazard-source hybrid \
  --yolo-onnx yolo11n.pt \
  --yolo-conf-thresh 0.35 \
  --yolo-hazard-risk-thresh 0.68 \
  --yolo-hazard-trigger-frames 3 \
  --yolo-hazard-release-frames 4 \
  --yolo-hazard-cameras front_only \
  --stop-sign-source yolo \
  --route-lookahead-points 18 \
  --route-snap-window 350 \
  --steer-rate-limit-deg-s 35 \
  --steer-filter-tau-s 0.32 \
  --overlay-video-out artifacts/overlays/overlay_fixed_v2.mp4 \
  --telemetry-log artifacts/telemetry/overlay_fixed_v2.jsonl \
  --overlay-video-fps 10 \
  --no-stereo \
  --depth-fallback-m 80 \
  --dry-run \
  --mode full
```

## Live Run (Actuation Enabled)

```bash
uv run python scripts/e2e_autonomy.py \
  --waypoints scripts/waypoints.example.csv \
  --gps-port /dev/ttyUSB0 \
  --left-cam 0 --right-cam 1 \
  --max-speed-mps 3.5 \
  --mode full \
  --show
```

## ONNX Policy Contract

If `--policy-onnx` is set, input is a single `float32[1,5]` vector:

```text
[heading_error_deg, goal_distance_m, ego_speed_mps, stop_sign_score, min_depth_m]
```

Output must contain at least 3 scalars:

```text
[steer_norm, speed_norm, brake_norm]
```

Where:

- `steer_norm` in `[-1, 1]`
- `speed_norm` in `[0, 1]` (scaled by `--max-speed-mps`)
- `brake_norm` in `[0, 1]`

## Deployment Notes

- Use calibrated stereo and rectified pairs before trusting depth geometry.
- Keep `GLOBAL_SPEED_LIMIT` and `FSD_GAS_LIMIT` conservative during rollout.
- Start with `--mode steering` and `--mode pedals` separately before full mode.
- Always test with an active physical e-stop.
