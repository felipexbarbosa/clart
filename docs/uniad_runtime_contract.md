# UniAD Runtime Contract

This migration locks `clart` as the canonical autonomy runtime stack for the
golf cart. `sunnypilot` remains a reference path, but deployment interfaces are
frozen in `scripts/autonomy_interfaces.py`.

## Canonical stack decision

- Runtime owner: `clart/scripts/e2e_autonomy.py`
- Safety owner: deterministic `SafetySupervisor` + pedal/steering watchdogs
- Planner contract owner: `scripts/autonomy_interfaces.py`

## Frozen planner interface

`PlannerInput` is the only planner input boundary:

- route: heading error, goal distance, route done
- localization: fix quality + satellites
- perception: lane offset/confidence, stop score, depth
- vehicle: ego speed, loop dt

`PlannerOutput` is the only planner output boundary:

- `steer_norm`, `speed_mps`, `brake_norm`
- `confidence`, `source`, `latency_ms`
- health gate state (`healthy`, `health_reason`)

Any future UniAD model revision must preserve this boundary and update only
adapter internals (`scripts/uniad_shadow.py`).

## UniAD full-stack mapping

`scripts/uniad_shadow.py` now parses all paper-aligned task groups when present
in the ONNX outputs:

- **TrackFormer equivalent**: tensors containing `track` / `det` / `bbox`.
- **MapFormer equivalent**: tensors containing `map` / `lane` / `drivable`.
- **MotionFormer equivalent**: tensors containing `motion` / `future`.
- **OccFormer equivalent**: tensors containing `occ` / `occupancy`.
- **Planner**: tensors containing `plan` / `waypoint` / `trajectory`.

Planner postprocess includes occupancy-aware trajectory refinement:

- candidate trajectory generation around the raw planner trajectory
- cost = trajectory-deviation + occupancy collision penalty
- selected trajectory converted to steer/speed/brake command
- occupancy-based stop risk and TTC exported to safety gating

This keeps deterministic supervisor authority while making UniAD occupancy and
trajectory reasoning the primary hazard signal (`--hazard-source uniad`).

