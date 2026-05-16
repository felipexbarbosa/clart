#!/usr/bin/env python3
"""
Stable interfaces for the canonical autonomy runtime stack.

This module freezes the contract between perception/navigation and planner
selection so we can migrate planner internals without changing actuator-facing
control code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


CANONICAL_RUNTIME_STACK = "clart"

PlannerMode = Literal["legacy", "shadow", "hybrid", "primary"]


@dataclass(slots=True)
class PlannerInput:
    heading_error_deg: float
    goal_distance_m: float
    ego_speed_mps: float
    stop_sign_score: float
    min_depth_m: float
    lane_offset_norm: float
    lane_confidence: float
    yaw_rate_rad_s: float
    curvature_inv_m: float
    steer_deg_meas: float
    gas_frac_meas: float
    brake_frac_meas: float
    fix_quality: int
    satellites: int
    route_done: bool
    dt_s: float


@dataclass(slots=True)
class PlannerOutput:
    steer_norm: float
    speed_mps: float
    brake_norm: float
    confidence: float
    source: str
    latency_ms: float
    healthy: bool
    health_reason: str

