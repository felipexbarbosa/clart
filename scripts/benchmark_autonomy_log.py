#!/usr/bin/env python3
"""
Benchmark autonomy telemetry logs against KPI thresholds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _safe_ratio(num: float, den: float) -> float:
    if den <= 0:
        return 0.0
    return num / den


def load_rows(path: Path, run_tag: str | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if run_tag is not None and row.get("run_tag") != run_tag:
                continue
            rows.append(row)
    return rows


def compute_metrics(rows: list[dict], cfg: dict) -> tuple[dict, dict]:
    loop_ms = [float(r.get("loop_ms", 0.0)) for r in rows]
    planner_ms = [float(r.get("planner_shadow_latency_ms", 0.0)) for r in rows]

    stop_threshold = float(cfg["stopping"]["obstacle_trigger_m"])
    stop_events = [
        r for r in rows
        if bool(r.get("must_stop_for_sign", False))
        or bool(r.get("hazard_stop_active", False))
        or bool(r.get("yolo_hazard", False))
        or bool(r.get("uniad_hazard", False))
        or float(r.get("min_depth_m", 99.0)) <= stop_threshold
    ]
    stop_success = [
        r for r in stop_events
        if float(r.get("cmd_brake_norm", 0.0)) >= 0.8 or float(r.get("cmd_speed_mps", 9.9)) <= 0.4
    ]

    turn_trigger = float(cfg["turning"]["turn_trigger_deg"])
    turn_rows = [r for r in rows if abs(float(r.get("heading_error_deg", 0.0))) >= turn_trigger]
    turn_agree = 0
    for r in turn_rows:
        heading = float(r.get("heading_error_deg", 0.0))
        steer = float(r.get("cmd_steer_norm", 0.0))
        if heading == 0.0:
            continue
        if np.sign(heading) == np.sign(steer) and abs(steer) >= 0.05:
            turn_agree += 1

    lane_conf_min = float(cfg["lane_centering"]["confidence_min"])
    lane_rows = [r for r in rows if float(r.get("lane_confidence", 0.0)) >= lane_conf_min]
    lane_offsets = [abs(float(r.get("lane_offset_norm", 0.0))) for r in lane_rows]

    gps_rows = [r for r in rows if int(r.get("gps_fix_quality", 0)) > 0]
    heading_errors = [abs(float(r.get("heading_error_deg", 0.0))) for r in gps_rows]
    max_wp = max((int(r.get("waypoint_index", 0)) for r in rows), default=0)
    max_wp_total = max((int(r.get("waypoint_total", 0)) for r in rows), default=1)

    metrics = {
        "rows": len(rows),
        "latency.loop_p95_ms": _pct(loop_ms, 95),
        "latency.loop_p99_ms": _pct(loop_ms, 99),
        "latency.planner_p95_ms": _pct(planner_ms, 95),
        "stopping.trigger_recall": _safe_ratio(len(stop_success), len(stop_events)),
        "stopping.events": len(stop_events),
        "turning.sign_agreement": _safe_ratio(turn_agree, len(turn_rows)),
        "turning.events": len(turn_rows),
        "lane.offset_mae": float(np.mean(lane_offsets)) if lane_offsets else 0.0,
        "lane.offset_p95": _pct(lane_offsets, 95),
        "lane.samples": len(lane_offsets),
        "gps.heading_error_p95_deg": _pct(heading_errors, 95),
        "gps.route_progress": _safe_ratio(max_wp, max_wp_total),
        "gps.samples": len(gps_rows),
    }

    checks = {
        "latency.loop_p95_ms": metrics["latency.loop_p95_ms"] <= float(cfg["latency"]["loop_p95_ms_max"]),
        "latency.planner_p95_ms": metrics["latency.planner_p95_ms"] <= float(cfg["latency"]["planner_p95_ms_max"]),
        "stopping.trigger_recall": metrics["stopping.trigger_recall"] >= float(cfg["stopping"]["trigger_brake_recall_min"]),
        "turning.sign_agreement": metrics["turning.sign_agreement"] >= float(cfg["turning"]["heading_to_steer_agreement_min"]),
        "lane.offset_mae": metrics["lane.offset_mae"] <= float(cfg["lane_centering"]["offset_mae_max"]),
        "lane.offset_p95": metrics["lane.offset_p95"] <= float(cfg["lane_centering"]["offset_p95_max"]),
        "lane.samples": metrics["lane.samples"] >= int(cfg["lane_centering"]["min_samples"]),
        "gps.heading_error_p95_deg": metrics["gps.heading_error_p95_deg"] <= float(cfg["gps"]["heading_error_p95_deg_max"]),
        "gps.route_progress": metrics["gps.route_progress"] >= float(cfg["gps"]["route_progress_min"]),
    }
    return metrics, checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry", type=Path, required=True, help="Telemetry JSONL path from e2e_autonomy.")
    ap.add_argument("--kpi-contract", type=Path, default=Path("docs/uniad_kpi_contract.json"))
    ap.add_argument("--run-tag", default=None, help="Only benchmark rows with this run_tag.")
    ap.add_argument("--enforce", action="store_true", help="Exit non-zero on KPI failure.")
    args = ap.parse_args()

    rows = load_rows(args.telemetry, run_tag=args.run_tag)
    if not rows:
        raise SystemExit("No matching telemetry rows were found.")
    with args.kpi_contract.open(encoding="utf-8") as f:
        cfg = json.load(f)

    metrics, checks = compute_metrics(rows, cfg)
    print(f"rows={metrics['rows']}")
    print(f"latency.loop_p95_ms={metrics['latency.loop_p95_ms']:.2f}")
    print(f"latency.loop_p99_ms={metrics['latency.loop_p99_ms']:.2f}")
    print(f"latency.planner_p95_ms={metrics['latency.planner_p95_ms']:.2f}")
    print(f"stopping.trigger_recall={metrics['stopping.trigger_recall']:.3f} (events={metrics['stopping.events']})")
    print(f"turning.sign_agreement={metrics['turning.sign_agreement']:.3f} (events={metrics['turning.events']})")
    print(f"lane.offset_mae={metrics['lane.offset_mae']:.3f} lane.offset_p95={metrics['lane.offset_p95']:.3f} (samples={metrics['lane.samples']})")
    print(f"gps.heading_error_p95_deg={metrics['gps.heading_error_p95_deg']:.2f} route_progress={metrics['gps.route_progress']:.3f} (samples={metrics['gps.samples']})")

    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print("kpi_status=FAIL")
        print("failed_checks=" + ",".join(failed))
        return 1 if args.enforce else 0
    print("kpi_status=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

