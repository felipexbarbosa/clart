#!/usr/bin/env python3
"""
e2e_autonomy.py - Stereo + GPS end-to-end trajectory pipeline for the cart.

This script is intentionally structured as:

    sensors (stereo + GPS) -> policy (trajectory proposal) -> safety supervisor -> actuators

The "end-to-end" part is the policy head that predicts steering/speed from fused
observations. The safety layer remains deterministic and can override everything.
That keeps deployment reliable while still giving you an E2E learning path.

Features:
  - Stereo capture + depth estimate (OpenCV StereoSGBM).
  - GPS waypoint following from NMEA serial + CSV waypoints.
  - Stop-sign heuristic detector + stop state machine.
  - Optional ONNX policy head (cv2.dnn) with a heuristic fallback.
  - Uses local ODrive/Mega wrappers (no pygame dependency in autonomy mode).

Waypoints CSV format:
    lat,lon
    37.4275,-122.1697
    37.4277,-122.1692

Run:
    uv run python scripts/e2e_autonomy.py --dry-run --show \
      --left-cam 0 --right-cam 1 \
      --gps-port /dev/ttyUSB0 \
      --waypoints scripts/waypoints.csv
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pynmea2
from ultralytics import YOLO

from autonomy_interfaces import CANONICAL_RUNTIME_STACK, PlannerInput, PlannerMode, PlannerOutput
from autonomy_telemetry import TelemetryLogger
from depth_bev import PredDetection, draw_yolo_on_color, enrich_detections_metric
from uniad_shadow import UniADRuntimeConfig, UniADShadowPlanner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from limits import (
    BRAKE_POT_MAX,
    FSD_GAS_LIMIT,
    GAS_POT_MAX,
    STEERING_MAX_DEG,
    STEERING_MIN_DEG,
    effective_gas_cap,
    motor_turns_to_steering_deg,
    steering_deg_to_motor_turns,
)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def wrap_angle_deg(value: float) -> float:
    while value > 180.0:
        value -= 360.0
    while value < -180.0:
        value += 360.0
    return value


def find_arduino_port() -> str | None:
    """Best-effort Arduino Mega serial auto-detection."""
    try:
        import serial.tools.list_ports  # type: ignore
    except ImportError:
        return None

    ARDUINO_VIDS = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4}
    ODRIVE_VIDS = {0x1209, 0x0483}

    ports = [
        p for p in serial.tools.list_ports.comports()
        if any(tag in p.device for tag in ("usbmodem", "ttyACM", "ttyUSB", "usbserial"))
    ]
    arduino = [p for p in ports if p.vid in ARDUINO_VIDS]
    if arduino:
        return arduino[0].device
    non_odrive = [p for p in ports if p.vid not in ODRIVE_VIDS]
    if non_odrive:
        return min(non_odrive, key=lambda p: len(p.device)).device
    return None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def latlon_to_local_xy_m(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    """
    Equirectangular local tangent-plane approximation in meters.
    Returns (x_east_m, y_north_m) relative to (lat0, lon0).
    """
    r = 6371000.0
    dlat = math.radians(lat - lat0)
    dlon = math.radians(lon - lon0)
    mean_lat = math.radians((lat + lat0) * 0.5)
    x = dlon * math.cos(mean_lat) * r
    y = dlat * r
    return x, y


@dataclass
class GpsFix:
    lat: float
    lon: float
    speed_mps: float
    course_deg: float
    fix_quality: int
    sats: int
    timestamp_s: float


class GpsReader:
    """Reads NMEA lines from serial and tracks the latest usable fix."""

    def __init__(self, port: str | None, baud: int, dry_run: bool):
        self._dry_run = dry_run
        self._ser = None
        self._fix: GpsFix | None = None
        self._last_course_deg = 0.0
        self._last_speed_mps = 0.0
        if dry_run or port is None:
            print("[gps] dry-run or no --gps-port; waiting for --mock-* guidance.")
            return

        import serial  # type: ignore

        print(f"[gps] opening {port} @ {baud}")
        self._ser = serial.Serial(port, baud, timeout=0.02)
        time.sleep(1.0)

    @property
    def latest_fix(self) -> GpsFix | None:
        return self._fix

    def poll(self) -> None:
        if self._ser is None:
            return
        # Small non-blocking drain so we keep loop timing stable.
        for _ in range(8):
            raw = self._ser.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="replace").strip()
            if not line.startswith("$"):
                continue
            try:
                msg = pynmea2.parse(line)
            except Exception:
                continue
            now = time.monotonic()
            if isinstance(msg, pynmea2.GGA):
                quality = int(getattr(msg, "gps_qual", 0) or 0)
                sats = int(getattr(msg, "num_sats", 0) or 0)
                lat = float(getattr(msg, "latitude", 0.0) or 0.0)
                lon = float(getattr(msg, "longitude", 0.0) or 0.0)
                if quality > 0 and lat != 0.0 and lon != 0.0:
                    self._fix = GpsFix(
                        lat=lat,
                        lon=lon,
                        speed_mps=self._last_speed_mps,
                        course_deg=self._last_course_deg,
                        fix_quality=quality,
                        sats=sats,
                        timestamp_s=now,
                    )
            elif isinstance(msg, pynmea2.RMC):
                speed_knots = float(getattr(msg, "spd_over_grnd", 0.0) or 0.0)
                course = float(getattr(msg, "true_course", self._last_course_deg) or self._last_course_deg)
                self._last_speed_mps = speed_knots * 0.514444
                self._last_course_deg = course
                if self._fix is not None:
                    self._fix.speed_mps = self._last_speed_mps
                    self._fix.course_deg = self._last_course_deg

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass


@dataclass
class _ReplayAnchor:
    rel_t: float
    lat: float
    lon: float


def _load_gps_anchors(gps_path: Path) -> list[_ReplayAnchor]:
    """Load GPS anchors from ``gps.json`` (anchor list) or ``gps.jsonl`` (stream rows)."""
    anchors: list[_ReplayAnchor] = []
    if gps_path.suffix.lower() == ".jsonl":
        with gps_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                schema = str(row.get("_schema", ""))
                if schema.startswith("caddy.") and "lat" not in row and "lat_deg" not in row:
                    continue
                lat = row.get("lat_deg", row.get("lat"))
                lon = row.get("lon_deg", row.get("lon"))
                rel_t = row.get("rel_t")
                if lat is None or lon is None or rel_t is None:
                    continue
                anchors.append(
                    _ReplayAnchor(rel_t=float(rel_t), lat=float(lat), lon=float(lon))
                )
    else:
        with gps_path.open(encoding="utf-8") as f:
            data = json.load(f)
        for row in data.get("anchors", []):
            try:
                anchors.append(
                    _ReplayAnchor(
                        rel_t=float(row["rel_t"]),
                        lat=float(row["lat"]),
                        lon=float(row["lon"]),
                    )
                )
            except Exception:
                continue
    anchors.sort(key=lambda a: a.rel_t)
    return anchors


class ReplayGps:
    """Replays interpolated GPS fixes from gps.json anchors or gps.jsonl streams."""

    def __init__(self, gps_json_path: Path, replay_rate: float = 1.0):
        anchors = _load_gps_anchors(gps_json_path)
        if len(anchors) < 2:
            raise ValueError(f"gps replay file has insufficient anchors: {gps_json_path}")
        self.anchors = anchors
        self.replay_rate = max(0.01, replay_rate)
        self.idx = 0
        self._start_mono: float | None = None
        self._done = False
        self._last_fix: GpsFix | None = None
        self._last_rel_t = 0.0
        print(f"[gps] replay loaded {len(anchors)} anchors from {gps_json_path}")

    @property
    def done(self) -> bool:
        return self._done

    @property
    def last_rel_t(self) -> float:
        return self._last_rel_t

    def poll(self, now_s: float) -> GpsFix:
        if self._start_mono is None:
            self._start_mono = now_s
        rel_t = (now_s - self._start_mono) * self.replay_rate
        self._last_rel_t = rel_t

        if rel_t >= self.anchors[-1].rel_t:
            self._done = True
            self._last_rel_t = self.anchors[-1].rel_t
            a = self.anchors[-2]
            b = self.anchors[-1]
            course_deg = bearing_deg(a.lat, a.lon, b.lat, b.lon)
            speed = haversine_m(a.lat, a.lon, b.lat, b.lon) / max(1e-3, b.rel_t - a.rel_t)
            self._last_fix = GpsFix(
                lat=b.lat,
                lon=b.lon,
                speed_mps=speed,
                course_deg=course_deg,
                fix_quality=1,
                sats=12,
                timestamp_s=now_s,
            )
            return self._last_fix

        while self.idx + 1 < len(self.anchors) and self.anchors[self.idx + 1].rel_t <= rel_t:
            self.idx += 1

        a = self.anchors[self.idx]
        b = self.anchors[min(self.idx + 1, len(self.anchors) - 1)]
        dt = max(1e-3, b.rel_t - a.rel_t)
        alpha = clamp((rel_t - a.rel_t) / dt, 0.0, 1.0)
        lat = a.lat + (b.lat - a.lat) * alpha
        lon = a.lon + (b.lon - a.lon) * alpha
        course_deg = bearing_deg(a.lat, a.lon, b.lat, b.lon)
        speed = haversine_m(a.lat, a.lon, b.lat, b.lon) / dt
        self._last_fix = GpsFix(
            lat=lat,
            lon=lon,
            speed_mps=speed,
            course_deg=course_deg,
            fix_quality=1,
            sats=12,
            timestamp_s=now_s,
        )
        return self._last_fix


@dataclass
class ReplaySignals:
    ego_speed_mps: float = 0.0
    yaw_rate_rad_s: float = 0.0
    curvature_inv_m: float = 0.0
    steer_deg_meas: float = 0.0
    gas_frac_meas: float = 0.0
    brake_frac_meas: float = 0.0


class JsonlReplaySeries:
    """
    rel_t-indexed numeric replay source from jsonl files.

    Fields are linearly interpolated between nearest samples by `rel_t`.
    """

    def __init__(self, path: Path, fields: dict[str, float]):
        self.path = path
        self._fields = fields
        self._times: list[float] = []
        self._rows: list[dict[str, float]] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                rel_t = row.get("rel_t")
                if rel_t is None:
                    continue
                try:
                    rel_t_f = float(rel_t)
                except Exception:
                    continue
                values: dict[str, float] = {}
                for key, default in fields.items():
                    try:
                        values[key] = float(row.get(key, default))
                    except Exception:
                        values[key] = float(default)
                self._times.append(rel_t_f)
                self._rows.append(values)
        if not self._times:
            raise ValueError(f"no rel_t rows found in replay jsonl: {path}")
        print(f"[replay] loaded {len(self._times)} rows from {path.name}")

    def sample(self, rel_t: float) -> dict[str, float]:
        if rel_t <= self._times[0]:
            return dict(self._rows[0])
        if rel_t >= self._times[-1]:
            return dict(self._rows[-1])
        idx = bisect.bisect_right(self._times, rel_t)
        i0 = max(0, idx - 1)
        i1 = min(len(self._times) - 1, idx)
        t0 = self._times[i0]
        t1 = self._times[i1]
        if t1 <= t0 + 1e-6:
            return dict(self._rows[i0])
        a = clamp((rel_t - t0) / (t1 - t0), 0.0, 1.0)
        out: dict[str, float] = {}
        for key in self._fields:
            v0 = self._rows[i0][key]
            v1 = self._rows[i1][key]
            out[key] = v0 + (v1 - v0) * a
        return out


HEARTBEAT_TIMEOUT_S = 0.30
STEERING_WATCHDOG_S = 0.30
TRAP_VEL_MAX = 8.0
TRAP_ACCEL_MAX = 15.0
TRAP_DECEL_MAX = 15.0
# Steering current-headroom blend borrowed from pi-drive PS5 steering path.
STEER_CURRENT_BLEND_MIN = 0.45
STEER_CURRENT_HARD_CAP_A = 80.0
STICK_DLX_REF = 10.0
VEL_CMD_ACCEL_REF = 120.0


class PedalLink:
    """Minimal host side of the Mega pedal protocol (G/B/S + heartbeat health)."""

    def __init__(self, port: str | None, baud: int = 115200, dry_run: bool = False):
        self.ser = None
        self.dry_run = dry_run
        self.faulted = False
        self.fault_reason: str | None = None
        self.last_ok_s = time.monotonic()
        self.estop_active = False
        self._rx_buf = bytearray()

        if dry_run:
            print("[pedals] dry-run: serial disabled.")
            return

        import serial  # type: ignore

        resolved = port or find_arduino_port()
        if resolved is None:
            raise RuntimeError("couldn't auto-detect Arduino Mega; pass --arduino-port")
        print(f"[pedals] opening {resolved} @ {baud} baud")
        self.ser = serial.Serial(resolved, baud, timeout=0.5)
        time.sleep(2.0)

    @property
    def heartbeat_age_s(self) -> float:
        return time.monotonic() - self.last_ok_s

    def _mark_fault(self, reason: str) -> None:
        if self.faulted:
            return
        self.faulted = True
        self.fault_reason = reason
        print(f"[pedals] FAULT: {reason}")

    def send(self, gas: float, brake: float) -> None:
        gas = clamp(gas, 0.0, GAS_POT_MAX)
        brake = clamp(brake, 0.0, BRAKE_POT_MAX)
        if self.dry_run:
            self.last_ok_s = time.monotonic()
            return
        if self.ser is None or self.faulted:
            return
        payload = f"G {gas:.3f}\nB {brake:.3f}\n".encode("ascii")
        try:
            self.ser.write(payload)
            self.last_ok_s = time.monotonic()
        except Exception as e:
            self._mark_fault(f"serial write failed: {e!r}")

    def poll(self) -> None:
        if self.dry_run or self.ser is None or self.faulted:
            return
        try:
            pending = self.ser.in_waiting
        except Exception as e:
            self._mark_fault(f"in_waiting failed: {e!r}")
            return
        if pending <= 0:
            return
        try:
            self._rx_buf.extend(self.ser.read(pending))
        except Exception as e:
            self._mark_fault(f"serial read failed: {e!r}")
            return
        while b"\n" in self._rx_buf:
            line, _, rest = self._rx_buf.partition(b"\n")
            self._rx_buf = bytearray(rest)
            text = line.decode("ascii", errors="replace").strip()
            if text.startswith("EVT,ESTOP,"):
                active = text.endswith(",1")
                if active != self.estop_active:
                    self.estop_active = active
                    state = "ENGAGED" if active else "released"
                    print(f"[pedals] E-STOP {state}")

    def stop(self) -> None:
        if self.dry_run or self.ser is None:
            return
        for _ in range(3):
            try:
                self.ser.write(b"S\n")
                time.sleep(0.02)
            except Exception:
                break

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass


def _odrive_cfg(obj: object) -> object:
    if hasattr(obj, "config"):
        return obj.config
    return obj


def _motor_amp_limits(axis: object) -> tuple[float | None, float | None]:
    """Return ``(current_soft_max, current_hard_max)`` in amps when available."""
    motor = getattr(axis, "motor", None)
    if motor is None or not hasattr(motor, "config"):
        return None, None
    motor_cfg = motor.config
    if hasattr(motor_cfg, "current_soft_max") and hasattr(motor_cfg, "current_hard_max"):
        return float(motor_cfg.current_soft_max), float(motor_cfg.current_hard_max)
    return None, None


def _set_motor_current_soft_max(axis: object, value: float) -> None:
    motor = getattr(axis, "motor", None)
    if motor is not None and hasattr(motor, "config") and hasattr(motor.config, "current_soft_max"):
        motor.config.current_soft_max = value


class SteeringLink:
    """Minimal ODrive steering wrapper in POSITION + TRAP_TRAJ mode."""

    def __init__(self, dry_run: bool = False, stick_steering: str = "absolute"):
        del stick_steering
        self.dry_run = dry_run
        self.odrv = None
        self.axis = None
        self.start_pos = 0.0
        self._watchdog_enabled = False
        self._axis_cfg = None
        self._watchdog_available = False
        self._AxisState = None
        self._InputMode = None
        self._saved_current_soft: float | None = None
        self._saved_current_hard: float | None = None
        self._prev_target_motor = 0.0
        self._prev_vel_cmd_motor = 0.0

        if dry_run:
            print("[steering] dry-run: ODrive disabled.")
            return

        import odrive  # type: ignore
        from odrive.enums import AxisState, ControlMode, InputMode  # type: ignore

        self._AxisState = AxisState
        self._InputMode = InputMode

        print("[steering] connecting to ODrive...")
        self.odrv = odrive.find_any(timeout=10)
        self.axis = self.odrv.axis0
        self._axis_cfg = _odrive_cfg(self.axis)
        print(f"[steering] connected serial={self.odrv.serial_number} vbus={self.odrv.vbus_voltage:.1f}V")

        if self.axis.active_errors != 0:
            self.odrv.clear_errors()
            time.sleep(0.3)

        controller_cfg = _odrive_cfg(self.axis.controller)
        trap_cfg = _odrive_cfg(self.axis.trap_traj)
        controller_cfg.control_mode = ControlMode.POSITION_CONTROL
        controller_cfg.input_mode = InputMode.TRAP_TRAJ
        trap_cfg.vel_limit = TRAP_VEL_MAX
        trap_cfg.accel_limit = TRAP_ACCEL_MAX
        trap_cfg.decel_limit = TRAP_DECEL_MAX
        self._saved_current_soft, self._saved_current_hard = _motor_amp_limits(self.axis)
        if self._saved_current_soft is not None and self._saved_current_hard is not None:
            print(
                "[steering] motor current_soft_max="
                f"{self._saved_current_soft:.2f}A current_hard_max={self._saved_current_hard:.2f}A "
                "(dynamic steering torque headroom enabled)"
            )
        else:
            print("[steering] motor amp limits unavailable; dynamic steering torque headroom disabled")

        self.axis.requested_state = AxisState.CLOSED_LOOP_CONTROL
        time.sleep(0.35)
        if self.axis.current_state != AxisState.CLOSED_LOOP_CONTROL:
            raise RuntimeError(
                f"ODrive failed closed-loop: state={self.axis.current_state}, disarm={self.axis.disarm_reason}"
            )
        self.start_pos = float(self.axis.pos_estimate)
        print(f"[steering] zero reference set at {self.start_pos:.4f} turns")

        self._watchdog_available = (
            hasattr(self._axis_cfg, "enable_watchdog")
            and hasattr(self.axis, "watchdog_feed")
        )
        if self._watchdog_available and hasattr(self._axis_cfg, "watchdog_timeout"):
            self._axis_cfg.watchdog_timeout = STEERING_WATCHDOG_S

    def column_deg_estimate(self) -> float:
        """Column angle estimate relative to startup, from ODrive encoder."""
        if self.dry_run or self.axis is None:
            return 0.0
        return float(motor_turns_to_steering_deg(self.axis.pos_estimate - self.start_pos))

    def _apply_dynamic_current(self, demand: float) -> None:
        """
        Raise current_soft_max toward current_hard_max when steering demand spikes.

        This follows the pi-drive actuation strategy so the wheel tracks turn-in
        commands under higher tire-load without permanently increasing current.
        """
        if self.dry_run or self.axis is None:
            return
        if self._saved_current_soft is None or self._saved_current_hard is None:
            return
        demand = clamp(float(demand), 0.0, 1.0)
        soft0 = self._saved_current_soft
        hard = min(self._saved_current_hard, STEER_CURRENT_HARD_CAP_A)
        if hard <= soft0 * 1.01:
            return
        span = hard - soft0
        headroom = STEER_CURRENT_BLEND_MIN + (1.0 - STEER_CURRENT_BLEND_MIN) * demand
        target_soft = soft0 + span * headroom
        target_soft = min(hard, max(soft0, target_soft))
        try:
            _set_motor_current_soft_max(self.axis, target_soft)
        except Exception:
            pass

    def _current_demand(
        self,
        lx: float,
        dlx_dt: float,
        vel_cmd_motor: float,
        prev_vel_cmd_motor: float,
        dt_s: float,
    ) -> float:
        a = abs(lx)
        b = min(1.0, abs(dlx_dt) / STICK_DLX_REF)
        c = 0.0
        if dt_s > 1e-6:
            c = min(1.0, abs(vel_cmd_motor - prev_vel_cmd_motor) / dt_s / VEL_CMD_ACCEL_REF)
        return max(a, 0.55 * b + 0.55 * c)

    def command_deg(
        self,
        column_deg: float,
        lx: float = 0.0,
        dlx_dt: float = 0.0,
        dt_s: float = 0.05,
    ) -> None:
        if self.dry_run or self.axis is None:
            return
        column_deg = clamp(column_deg, STEERING_MIN_DEG, STEERING_MAX_DEG)
        target_motor = steering_deg_to_motor_turns(column_deg)
        vel_cmd_motor = (target_motor - self._prev_target_motor) / max(dt_s, 1e-6)
        self._prev_target_motor = target_motor

        target = self.start_pos + target_motor
        self.axis.controller.input_pos = target
        if self._watchdog_enabled:
            try:
                self.axis.watchdog_feed()
            except Exception:
                pass
        demand = self._current_demand(
            lx=lx,
            dlx_dt=dlx_dt,
            vel_cmd_motor=vel_cmd_motor,
            prev_vel_cmd_motor=self._prev_vel_cmd_motor,
            dt_s=dt_s,
        )
        self._prev_vel_cmd_motor = vel_cmd_motor
        self._apply_dynamic_current(demand)

    def arm_watchdog(self) -> None:
        if self.dry_run or self.axis is None or not self._watchdog_available:
            return
        self.axis.watchdog_feed()
        self._axis_cfg.enable_watchdog = True
        self._watchdog_enabled = True
        print(f"[steering] watchdog armed ({STEERING_WATCHDOG_S * 1000:.0f} ms)")

    def stop(self) -> None:
        if self.dry_run or self.axis is None:
            return
        if self._watchdog_enabled:
            try:
                self._axis_cfg.enable_watchdog = False
            except Exception:
                pass
            self._watchdog_enabled = False
        try:
            self.axis.controller.input_pos = self.start_pos
            time.sleep(0.2)
            if self._saved_current_soft is not None:
                _set_motor_current_soft_max(self.axis, self._saved_current_soft)
            self.axis.controller.config.input_mode = self._InputMode.PASSTHROUGH
            self.axis.requested_state = self._AxisState.IDLE
        except Exception as e:
            print(f"[steering] stop failed: {e}")


class KeepAlive(threading.Thread):
    """Feeds pedal + ODrive watchdogs when main loop jitter spikes."""

    def __init__(
        self,
        pedals: PedalLink | None,
        steering: SteeringLink | None,
        lock: threading.Lock,
        hz: float = 50.0,
    ):
        super().__init__(daemon=True, name="cart-keepalive")
        self.pedals = pedals
        self.steering = steering
        self.lock = lock
        self.period = 1.0 / hz
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        next_t = time.monotonic() + self.period
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_t:
                self.stop_event.wait(timeout=next_t - now)
                if self.stop_event.is_set():
                    break
            next_t += self.period
            with self.lock:
                p = self.pedals
                if p is not None and p.ser is not None and not p.faulted and not p.dry_run:
                    try:
                        p.ser.write(b"H\n")
                        p.last_ok_s = time.monotonic()
                    except Exception:
                        pass
                s = self.steering
                if s is not None and not s.dry_run and s._watchdog_enabled and s.axis is not None:
                    try:
                        s.axis.watchdog_feed()
                    except Exception:
                        pass


class WaypointManager:
    def __init__(
        self,
        waypoints: Iterable[tuple[float, float]],
        arrive_radius_m: float,
        lookahead_points: int = 10,
        snap_window: int = 220,
    ):
        self.waypoints = list(waypoints)
        self.arrive_radius_m = arrive_radius_m
        self.lookahead_points = max(1, int(lookahead_points))
        self.snap_window = max(30, int(snap_window))
        self.idx = 0

    @classmethod
    def from_csv(
        cls,
        path: Path,
        arrive_radius_m: float,
        lookahead_points: int = 10,
        snap_window: int = 220,
    ) -> "WaypointManager":
        points: list[tuple[float, float]] = []
        with path.open() as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                if row[0].strip().lower() == "lat":
                    continue
                if len(row) < 2:
                    continue
                points.append((float(row[0]), float(row[1])))
        if not points:
            raise ValueError(f"no waypoints in {path}")
        return cls(
            points,
            arrive_radius_m=arrive_radius_m,
            lookahead_points=lookahead_points,
            snap_window=snap_window,
        )

    @classmethod
    def from_map_route_json(
        cls,
        path: Path,
        arrive_radius_m: float,
        lookahead_points: int = 10,
        snap_window: int = 220,
    ) -> "WaypointManager":
        with path.open() as f:
            data = json.load(f)
        rows = data.get("route_latlon", [])
        points: list[tuple[float, float]] = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 2:
                continue
            points.append((float(row[0]), float(row[1])))
        if not points:
            raise ValueError(f"no route_latlon points in {path}")
        return cls(
            points,
            arrive_radius_m=arrive_radius_m,
            lookahead_points=lookahead_points,
            snap_window=snap_window,
        )

    @classmethod
    def from_gps_jsonl(
        cls,
        path: Path,
        arrive_radius_m: float,
        min_spacing_m: float = 3.0,
        lookahead_points: int = 10,
        snap_window: int = 220,
    ) -> "WaypointManager":
        anchors = _load_gps_anchors(path)
        if len(anchors) < 2:
            raise ValueError(f"gps jsonl has insufficient points: {path}")
        points: list[tuple[float, float]] = [(anchors[0].lat, anchors[0].lon)]
        since_last = 0.0
        for i in range(1, len(anchors)):
            a = anchors[i - 1]
            b = anchors[i]
            since_last += haversine_m(a.lat, a.lon, b.lat, b.lon)
            if since_last >= min_spacing_m:
                points.append((b.lat, b.lon))
                since_last = 0.0
        last = anchors[-1]
        if points[-1] != (last.lat, last.lon):
            points.append((last.lat, last.lon))
        print(f"[route] built {len(points)} waypoints from {path.name}")
        return cls(
            points,
            arrive_radius_m=arrive_radius_m,
            lookahead_points=lookahead_points,
            snap_window=snap_window,
        )

    @property
    def done(self) -> bool:
        return self.idx >= len(self.waypoints)

    def guidance(self, fix: GpsFix) -> tuple[float, float, bool]:
        """
        Returns:
            (goal_distance_m, heading_error_deg, arrived_all)
        """
        if self.done:
            return 0.0, 0.0, True

        n = len(self.waypoints)
        if self.idx == 0:
            search_lo = 0
            search_hi = n
        else:
            search_lo = max(0, self.idx - 30)
            search_hi = min(n, self.idx + self.snap_window)
        best_idx = self.idx
        best_dist = float("inf")
        for i in range(search_lo, search_hi):
            lat_i, lon_i = self.waypoints[i]
            d = haversine_m(fix.lat, fix.lon, lat_i, lon_i)
            if d < best_dist:
                best_dist = d
                best_idx = i

        if best_idx > self.idx:
            self.idx = best_idx

        while self.idx + 1 < n:
            lat_i, lon_i = self.waypoints[self.idx]
            d_i = haversine_m(fix.lat, fix.lon, lat_i, lon_i)
            if d_i > self.arrive_radius_m:
                break
            self.idx += 1

        if self.done:
            return 0.0, 0.0, True

        target_idx = min(n - 1, self.idx + self.lookahead_points)
        goal_lat, goal_lon = self.waypoints[target_idx]
        dist = haversine_m(fix.lat, fix.lon, goal_lat, goal_lon)
        goal_bearing = bearing_deg(fix.lat, fix.lon, goal_lat, goal_lon)
        heading_error = wrap_angle_deg(goal_bearing - fix.course_deg)
        return dist, heading_error, False

    def lateral_metrics(self, fix: GpsFix) -> tuple[float, float]:
        """
        Returns:
            (cross_track_error_m, route_segment_heading_deg)

        cross_track_error_m is signed relative to route segment direction:
          + positive: ego is left of route segment (needs right steer)
          - negative: ego is right of route segment (needs left steer)
        """
        n = len(self.waypoints)
        if n < 2:
            return 0.0, fix.course_deg
        seg_idx = min(max(self.idx, 0), n - 2)
        lat0, lon0 = self.waypoints[seg_idx]
        lat1, lon1 = self.waypoints[seg_idx + 1]
        sx, sy = latlon_to_local_xy_m(lat0, lon0, lat1, lon1)
        ex, ey = latlon_to_local_xy_m(lat0, lon0, fix.lat, fix.lon)
        seg_len = max(1e-3, math.hypot(sx, sy))
        cross_track = (sx * ey - sy * ex) / seg_len
        seg_heading = bearing_deg(lat0, lon0, lat1, lon1)
        return cross_track, seg_heading


class StereoDepth:
    def __init__(
        self,
        left_idx: int,
        right_idx: int,
        width: int,
        height: int,
        baseline_m: float,
        hfov_deg: float,
        dry_run: bool,
        disabled: bool,
        fallback_depth_m: float,
    ):
        self._dry_run = dry_run
        self._disabled = disabled
        self._left = None
        self._right = None
        self._w = width
        self._h = height
        self._fallback_depth_m = max(0.1, fallback_depth_m)
        self._baseline_m = baseline_m
        self._focal_px = (width / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=16 * 8,
            blockSize=5,
            P1=8 * 3 * 5**2,
            P2=32 * 3 * 5**2,
            disp12MaxDiff=1,
            uniquenessRatio=8,
            speckleWindowSize=50,
            speckleRange=2,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        if dry_run:
            print("[stereo] dry-run: cameras disabled.")
            return
        if disabled:
            print(f"[stereo] disabled: using fallback depth={self._fallback_depth_m:.1f} m")
            return
        self._left = cv2.VideoCapture(left_idx)
        self._right = cv2.VideoCapture(right_idx)
        for cap in (self._left, self._right):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._left.isOpened() or not self._right.isOpened():
            raise RuntimeError("could not open stereo camera pair")

    def grab(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
        """
        Returns:
            (left_bgr, right_bgr, depth_m, min_depth_center_m)
        """
        if self._dry_run or self._disabled or self._left is None or self._right is None:
            return None, None, None, self._fallback_depth_m
        ok_l, left = self._left.read()
        ok_r, right = self._right.read()
        if not ok_l or not ok_r:
            return left if ok_l else None, right if ok_r else None, None, 99.0

        lg = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        rg = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        disparity = self._sgbm.compute(lg, rg).astype(np.float32) / 16.0
        valid = disparity > 0.5
        depth = np.full_like(disparity, np.nan, dtype=np.float32)
        depth[valid] = (self._focal_px * self._baseline_m) / disparity[valid]

        h, w = depth.shape[:2]
        roi = depth[int(h * 0.35): int(h * 0.85), int(w * 0.30): int(w * 0.70)]
        finite = roi[np.isfinite(roi)]
        min_depth = float(np.percentile(finite, 15)) if finite.size else 99.0
        return left, right, depth, min_depth

    def close(self) -> None:
        for cap in (self._left, self._right):
            if cap is not None:
                cap.release()


class VideoReplayFeed:
    """Treat an mp4 as a live camera source."""

    def __init__(self, path: Path, loop: bool):
        self.path = path
        self.loop = loop
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"failed to open video feed: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        print(f"[video] opened {path.name} ({fps:.1f} fps)")

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if ok and frame is not None:
            return frame
        if not self.loop:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


@dataclass
class LaneSignal:
    offset_norm: float
    confidence: float
    valid: bool
    roi_y0: int | None = None
    lane_center_x: int | None = None
    left_x: int | None = None
    right_x: int | None = None
    roi_poly: list[list[int]] | None = None


class LaneDetector:
    """Road-ROI lane estimator with temporal smoothing and short dropout hold."""

    def __init__(self, smooth_alpha: float = 0.25):
        self.smooth_alpha = clamp(smooth_alpha, 0.05, 1.0)
        self.prev_center_x: float | None = None
        self.prev_lane_width: float | None = None
        self.missing_frames = 0
        self.max_hold_frames = 10

    @staticmethod
    def _weighted_mean(pairs: list[tuple[float, float]]) -> float:
        total_w = sum(w for _, w in pairs)
        if total_w <= 1e-6:
            return float(np.mean([x for x, _ in pairs]))
        return sum(x * w for x, w in pairs) / total_w

    def infer(self, frame_bgr: np.ndarray | None) -> LaneSignal:
        if frame_bgr is None:
            return LaneSignal(0.0, 0.0, False)

        h, w = frame_bgr.shape[:2]
        y0 = int(h * 0.52)
        roi = frame_bgr[y0:, :]
        rh, rw = roi.shape[:2]

        hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        l = hls[:, :, 1]
        s = hls[:, :, 2]

        white_mask = ((l >= 175) & (s <= 145)).astype(np.uint8) * 255
        yellow_mask = cv2.inRange(hsv, (14, 70, 70), (42, 255, 255))
        mask = cv2.bitwise_or(white_mask, yellow_mask)

        road_roi = np.zeros((rh, rw), dtype=np.uint8)
        poly = np.array(
            [
                [int(0.06 * rw), rh - 1],
                [int(0.94 * rw), rh - 1],
                [int(0.62 * rw), int(0.24 * rh)],
                [int(0.38 * rw), int(0.24 * rh)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(road_roi, [poly], 255)
        mask = cv2.bitwise_and(mask, road_roi)
        mask = cv2.medianBlur(mask, 5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
        edges = cv2.Canny(mask, 60, 170)

        lines = cv2.HoughLinesP(
            edges,
            rho=1.0,
            theta=np.pi / 180.0,
            threshold=30,
            minLineLength=max(24, rw // 11),
            maxLineGap=25,
        )
        if lines is None:
            if self.prev_center_x is not None and self.missing_frames < self.max_hold_frames:
                self.missing_frames += 1
                offset = clamp((self.prev_center_x - (rw / 2.0)) / (rw / 2.0), -1.0, 1.0)
                decay_conf = max(0.16, 0.34 - 0.02 * self.missing_frames)
                return LaneSignal(
                    offset_norm=offset,
                    confidence=decay_conf,
                    valid=True,
                    roi_y0=y0,
                    lane_center_x=int(round(self.prev_center_x)),
                    roi_poly=poly.tolist(),
                )
            return LaneSignal(0.0, 0.0, False, roi_y0=y0, roi_poly=poly.tolist())
        self.missing_frames = 0

        y_ref = rh - 1
        left_candidates: list[tuple[float, float]] = []
        right_candidates: list[tuple[float, float]] = []
        for ln in lines[:, 0]:
            x1, y1, x2, y2 = map(float, ln)
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1e-3:
                continue
            slope = dy / dx
            abs_slope = abs(slope)
            if abs_slope < 0.35 or abs_slope > 4.0:
                continue
            x_at_bottom = x1 + ((y_ref - y1) / slope)
            seg_len = float(np.hypot(dx, dy))
            if slope < 0 and x_at_bottom < 0.60 * rw:
                left_candidates.append((x_at_bottom, seg_len))
            elif slope > 0 and x_at_bottom > 0.40 * rw:
                right_candidates.append((x_at_bottom, seg_len))

        left_x = self._weighted_mean(left_candidates) if left_candidates else None
        right_x = self._weighted_mean(right_candidates) if right_candidates else None
        lane_width = None
        if left_x is not None and right_x is not None:
            width = right_x - left_x
            if 0.18 * rw <= width <= 0.88 * rw:
                lane_width = width
                self.prev_lane_width = width
        if lane_width is None:
            lane_width = self.prev_lane_width if self.prev_lane_width is not None else 0.42 * rw

        lane_center_x = None
        if left_x is not None and right_x is not None and right_x > left_x:
            lane_center_x = 0.5 * (left_x + right_x)
        elif left_x is not None:
            lane_center_x = left_x + 0.5 * lane_width
        elif right_x is not None:
            lane_center_x = right_x - 0.5 * lane_width
        elif self.prev_center_x is not None:
            lane_center_x = self.prev_center_x
        if lane_center_x is None:
            return LaneSignal(0.0, 0.0, False, roi_y0=y0, roi_poly=poly.tolist())

        lane_center_x = clamp(lane_center_x, 0.0, float(rw - 1))
        if self.prev_center_x is None:
            smoothed_center = lane_center_x
        else:
            smoothed_center = (1.0 - self.smooth_alpha) * self.prev_center_x + self.smooth_alpha * lane_center_x
        self.prev_center_x = smoothed_center

        offset = clamp((smoothed_center - (rw / 2.0)) / (rw / 2.0), -1.0, 1.0)
        side_count = int(left_x is not None) + int(right_x is not None)
        raw_conf = 0.25 + 0.35 * side_count + 0.40 * clamp(len(lines) / 26.0, 0.0, 1.0)
        if side_count < 2:
            raw_conf *= 0.75
        conf = clamp(raw_conf, 0.0, 1.0)
        return LaneSignal(
            offset_norm=offset,
            confidence=conf,
            valid=(conf >= 0.22),
            roi_y0=y0,
            lane_center_x=int(round(smoothed_center)),
            left_x=None if left_x is None else int(round(left_x)),
            right_x=None if right_x is None else int(round(right_x)),
            roi_poly=poly.tolist(),
        )


class SunnypilotLaneCentering:
    """
    Sunnypilot-style lateral helper: lookahead + PID on lane-center error.

    This is not a drop-in openpilot/sunnypilot stack; it is a lightweight
    controller with similar control primitives adapted to this golf cart loop.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        lookahead_gain: float,
        min_conf: float,
        i_limit: float,
        max_correction: float,
        heading_ff_gain: float,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lookahead_gain = lookahead_gain
        self.min_conf = min_conf
        self.i_limit = i_limit
        self.max_correction = max_correction
        self.heading_ff_gain = heading_ff_gain
        self._i_term = 0.0
        self._prev_error = 0.0
        self._has_prev = False

    def reset(self) -> None:
        self._i_term = 0.0
        self._prev_error = 0.0
        self._has_prev = False

    def update(
        self,
        lane: LaneSignal,
        heading_error_deg: float,
        speed_mps: float,
        dt_s: float,
    ) -> tuple[float, bool]:
        """
        Returns (steer_correction_norm, active).
        """
        if (not lane.valid) or lane.confidence < self.min_conf:
            self._i_term *= 0.85
            self._has_prev = False
            return 0.0, False

        dt = max(1e-3, dt_s)
        # Positive lane offset means lane center is right of image center.
        lane_err = lane.offset_norm
        lookahead_err = lane_err + self.lookahead_gain * clamp(speed_mps / 6.0, 0.0, 1.0) * lane_err
        conf_gain = clamp((lane.confidence - self.min_conf) / max(1e-3, 1.0 - self.min_conf), 0.0, 1.0)
        speed_gain = clamp(0.55 + 0.45 * clamp(speed_mps / 5.0, 0.0, 1.0), 0.55, 1.0)
        error = lookahead_err * conf_gain * speed_gain

        self._i_term = clamp(self._i_term + error * dt, -self.i_limit, self.i_limit)
        d_err = 0.0
        if self._has_prev:
            d_err = (error - self._prev_error) / dt
        self._prev_error = error
        self._has_prev = True

        pid = self.kp * error + self.ki * self._i_term + self.kd * d_err
        heading_ff = self.heading_ff_gain * clamp(heading_error_deg / 35.0, -1.0, 1.0)
        correction = clamp(pid + heading_ff, -self.max_correction, self.max_correction)
        return correction, True


class RouteStanleyController:
    """
    Route-first Stanley-style lateral controller.

    Uses route heading error + signed cross-track error to generate a steer
    correction independent of camera lane quality.
    """

    def __init__(
        self,
        k_heading: float,
        k_cross_track: float,
        max_cross_track_m: float,
        soft_speed_mps: float,
        deadband_m: float,
        max_correction: float,
        lowpass_tau_s: float,
    ):
        self.k_heading = max(0.0, k_heading)
        self.k_cross_track = max(0.0, k_cross_track)
        self.max_cross_track_m = max(0.1, max_cross_track_m)
        self.soft_speed_mps = max(0.1, soft_speed_mps)
        self.deadband_m = max(0.0, deadband_m)
        self.max_correction = max(0.05, max_correction)
        self.lowpass_tau_s = max(0.01, lowpass_tau_s)
        self._prev = 0.0
        self._has_prev = False

    def reset(self) -> None:
        self._prev = 0.0
        self._has_prev = False

    def update(
        self,
        heading_error_deg: float,
        cross_track_error_m: float,
        speed_mps: float,
        dt_s: float,
        route_done: bool,
    ) -> tuple[float, bool]:
        if route_done:
            self.reset()
            return 0.0, False

        v = max(0.0, speed_mps)
        dt = max(1e-3, dt_s)
        cte = clamp(cross_track_error_m, -self.max_cross_track_m, self.max_cross_track_m)
        if abs(cte) < self.deadband_m:
            cte = 0.0

        heading_term = self.k_heading * clamp(heading_error_deg / 45.0, -1.0, 1.0)
        # Positive crosstrack means ego is left of route -> steer right (negative in our sign convention).
        cte_term_rad = math.atan2(-self.k_cross_track * cte, v + self.soft_speed_mps)
        cte_term = clamp(math.degrees(cte_term_rad) / 35.0, -1.0, 1.0)
        target = clamp(heading_term + cte_term, -self.max_correction, self.max_correction)

        if not self._has_prev:
            self._prev = target
            self._has_prev = True
            return target, True

        alpha = 1.0 - math.exp(-dt / self.lowpass_tau_s)
        out = (1.0 - alpha) * self._prev + alpha * target
        self._prev = out
        return out, True


@dataclass
class YoloDetection:
    cls_id: int
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int


class YoloDetector:
    """ONNX YOLO detector hook (optional; no-op if model path absent)."""

    def __init__(self, onnx_path: Path | None, imgsz: int, conf_thresh: float, nms_thresh: float):
        self.enabled = onnx_path is not None
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.model = None
        if self.enabled:
            print(f"[yolo] loading ONNX model: {onnx_path}")
            try:
                self.model = YOLO(str(onnx_path))
            except Exception as e:
                print(f"[yolo] failed to load model: {e!r}")
                self.enabled = False
        else:
            print("[yolo] disabled (no --yolo-onnx provided).")

    def infer(self, frame_bgr: np.ndarray | None) -> list[YoloDetection]:
        if not self.enabled or frame_bgr is None or self.model is None:
            return []
        try:
            result = self.model.predict(
                frame_bgr,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                iou=self.nms_thresh,
                verbose=False,
            )[0]
        except Exception:
            return []

        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy()
        dets: list[YoloDetection] = []
        for box, conf, cls_id in zip(xyxy, confs, cls_ids):
            x1, y1, x2, y2 = [int(v) for v in box]
            dets.append(
                YoloDetection(
                    cls_id=int(cls_id),
                    conf=float(conf),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return dets


HAZARD_CLASS_IDS = {0, 1, 2, 3, 5, 7}  # person/bicycle/car/motorcycle/bus/truck


def yolo_hazard_score(
    dets: list[YoloDetection],
    frame_shape: tuple[int, int, int],
    conf_thresh: float,
    center_band_ratio: float = 0.32,
) -> float:
    ph, pw = frame_shape[:2]
    cx0 = int((0.5 - 0.5 * center_band_ratio) * pw)
    cx1 = int((0.5 + 0.5 * center_band_ratio) * pw)
    best = 0.0
    for d in dets:
        if d.cls_id not in HAZARD_CLASS_IDS or d.conf < conf_thresh:
            continue
        cx = 0.5 * (d.x1 + d.x2)
        cy = 0.5 * (d.y1 + d.y2)
        if not (cx0 <= cx <= cx1 and cy <= 0.94 * ph):
            continue
        area_ratio = max(0.0, (d.x2 - d.x1) * (d.y2 - d.y1)) / max(1.0, pw * ph)
        min_area = 0.0018 if d.cls_id in (0, 1, 3) else 0.0045
        if area_ratio < min_area:
            continue
        area_term = clamp((area_ratio - min_area) / 0.04, 0.0, 1.0)
        center_term = 1.0 - abs(cx - 0.5 * pw) / max(1.0, 0.5 * pw)
        best = max(best, clamp(0.65 * d.conf + 0.25 * area_term + 0.10 * center_term, 0.0, 1.0))
    return best


class HazardDebouncer:
    def __init__(self, trigger_frames: int, release_frames: int):
        self.trigger_frames = max(1, trigger_frames)
        self.release_frames = max(1, release_frames)
        self._hit_streak = 0
        self._clear_streak = 0
        self.active = False

    def update(self, raw_hazard: bool) -> bool:
        if raw_hazard:
            self._hit_streak += 1
            self._clear_streak = 0
            if self._hit_streak >= self.trigger_frames:
                self.active = True
        else:
            self._clear_streak += 1
            self._hit_streak = 0
            if self._clear_streak >= self.release_frames:
                self.active = False
        return self.active


def yolo_stop_sign_score(
    dets: list[YoloDetection],
    frame_shape: tuple[int, int, int],
    conf_thresh: float,
    center_band_ratio: float = 0.40,
    min_area_ratio: float = 0.004,
) -> float:
    ph, pw = frame_shape[:2]
    cx0 = int((0.5 - 0.5 * center_band_ratio) * pw)
    cx1 = int((0.5 + 0.5 * center_band_ratio) * pw)
    score = 0.0
    for d in dets:
        # COCO class 11 is stop sign.
        if d.cls_id != 11 or d.conf < conf_thresh:
            continue
        cx = 0.5 * (d.x1 + d.x2)
        cy = 0.5 * (d.y1 + d.y2)
        area_ratio = max(0.0, (d.x2 - d.x1) * (d.y2 - d.y1)) / max(1.0, pw * ph)
        if area_ratio < min_area_ratio:
            continue
        if not (cx0 <= cx <= cx1 and cy <= 0.90 * ph):
            continue
        # Larger, centered stop-sign boxes score higher.
        area_term = clamp((area_ratio - min_area_ratio) / 0.03, 0.0, 1.0)
        center_term = 1.0 - abs(cx - 0.5 * pw) / max(1.0, 0.5 * pw)
        score = max(score, clamp(0.55 * d.conf + 0.30 * area_term + 0.15 * center_term, 0.0, 1.0))
    return score


class SteeringCommandFilter:
    """Sunnypilot/autoware-inspired steering smoothing and rate limiting."""

    def __init__(self, max_rate_deg_s: float, tau_s: float):
        self.max_rate_deg_s = max(5.0, max_rate_deg_s)
        self.tau_s = max(0.01, tau_s)
        self._prev_deg = 0.0
        self._inited = False

    def reset(self) -> None:
        self._prev_deg = 0.0
        self._inited = False

    def update(self, target_deg: float, speed_mps: float, dt_s: float) -> float:
        dt = max(1e-3, dt_s)
        if not self._inited:
            self._prev_deg = target_deg
            self._inited = True
            return target_deg
        # Reduce steer slew authority at higher speed.
        speed_scale = clamp(1.0 - 0.55 * clamp(speed_mps / 5.5, 0.0, 1.0), 0.45, 1.0)
        max_delta = self.max_rate_deg_s * speed_scale * dt
        limited = clamp(target_deg, self._prev_deg - max_delta, self._prev_deg + max_delta)
        alpha = 1.0 - math.exp(-dt / self.tau_s)
        out = (1.0 - alpha) * self._prev_deg + alpha * limited
        self._prev_deg = out
        return out


def draw_predicted_trajectory(
    frame_bgr: np.ndarray,
    steer_norm: float,
    speed_mps: float,
    brake_norm: float,
) -> None:
    """
    Draw a lightweight ego trajectory preview into image space.
    """
    h, w = frame_bgr.shape[:2]
    base_x = int(0.5 * w)
    base_y = h - 1
    speed_gain = clamp(speed_mps / 4.0, 0.0, 1.0)
    forward_scale = (0.35 + 0.65 * speed_gain) * (0.45 if brake_norm > 0.5 else 1.0)

    pts: list[tuple[int, int]] = []
    for i in range(1, 19):
        t = i / 18.0
        forward_px = t * (0.55 * h) * forward_scale
        lateral_px = steer_norm * (t**2) * (0.30 * w)
        px = int(round(base_x + lateral_px))
        py = int(round(base_y - forward_px))
        px = int(clamp(px, 0, w - 1))
        py = int(clamp(py, 0, h - 1))
        pts.append((px, py))

    if len(pts) >= 2:
        color = (30, 220, 30) if brake_norm < 0.5 else (40, 120, 255)
        cv2.polylines(frame_bgr, [np.array(pts, dtype=np.int32)], isClosed=False, color=color, thickness=3)
        cv2.circle(frame_bgr, pts[-1], 5, color, -1)


class StopSignDetector:
    """Heuristic stop-sign detector based on red octagon-like blobs."""

    def __init__(self, min_area_ratio: float = 0.002):
        self.min_area_ratio = min_area_ratio

    def score(self, frame_bgr: np.ndarray | None) -> float:
        if frame_bgr is None:
            return 0.0
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Red wraps hue around 0/180 in HSV.
        mask1 = cv2.inRange(hsv, (0, 80, 60), (10, 255, 255))
        mask2 = cv2.inRange(hsv, (165, 80, 60), (179, 255, 255))
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.medianBlur(mask, 5)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame_bgr.shape[:2]
        img_area = float(h * w)
        best = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area <= 0:
                continue
            area_ratio = area / img_area
            if area_ratio < self.min_area_ratio:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            vertices = len(approx)
            if 6 <= vertices <= 10:
                # Shape+area proxy score: 0..1
                best = max(best, clamp(area_ratio * 150.0, 0.0, 1.0))
        return best


@dataclass
class PolicyCommand:
    steer_norm: float   # -1..1
    speed_mps: float    # >=0
    brake_norm: float   # 0..1


class E2EPolicy:
    """
    End-to-end trajectory policy.

    If --policy-onnx is provided, the network input is:
      [heading_error_deg, goal_distance_m, ego_speed_mps, stop_sign_score, min_depth_m]

    and output is expected as:
      [steer_norm, speed_norm, brake_norm]
    """

    def __init__(self, onnx_path: Path | None, max_speed_mps: float):
        self.max_speed_mps = max_speed_mps
        self.net = None
        if onnx_path is not None:
            print(f"[policy] loading ONNX model: {onnx_path}")
            self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        else:
            print("[policy] no ONNX provided; using heuristic E2E fallback.")

    def infer(
        self,
        heading_error_deg: float,
        goal_distance_m: float,
        ego_speed_mps: float,
        stop_sign_score: float,
        min_depth_m: float,
    ) -> PolicyCommand:
        if self.net is None:
            # Heuristic fallback behaves like a small trajectory proposal head.
            steer_norm = clamp(heading_error_deg / 75.0, -1.0, 1.0)
            curve_penalty = 1.0 - 0.5 * abs(steer_norm)
            distance_gain = clamp(goal_distance_m / 12.0, 0.35, 1.0)
            speed = self.max_speed_mps * curve_penalty * distance_gain
            return PolicyCommand(steer_norm=steer_norm, speed_mps=speed, brake_norm=0.0)

        features = np.array(
            [[heading_error_deg, goal_distance_m, ego_speed_mps, stop_sign_score, min_depth_m]],
            dtype=np.float32,
        )
        self.net.setInput(features)
        raw = self.net.forward().reshape(-1)
        if raw.size < 3:
            raise RuntimeError("policy output must contain at least 3 scalars")
        steer_norm = clamp(float(raw[0]), -1.0, 1.0)
        speed_norm = clamp(float(raw[1]), 0.0, 1.0)
        brake_norm = clamp(float(raw[2]), 0.0, 1.0)
        return PolicyCommand(
            steer_norm=steer_norm,
            speed_mps=speed_norm * self.max_speed_mps,
            brake_norm=brake_norm,
        )


def to_planner_output(cmd: PolicyCommand, source: str) -> PlannerOutput:
    return PlannerOutput(
        steer_norm=clamp(cmd.steer_norm, -1.0, 1.0),
        speed_mps=max(0.0, cmd.speed_mps),
        brake_norm=clamp(cmd.brake_norm, 0.0, 1.0),
        confidence=1.0,
        source=source,
        latency_ms=0.0,
        healthy=True,
        health_reason="ok",
    )


def planner_output_to_command(out: PlannerOutput) -> PolicyCommand:
    return PolicyCommand(
        steer_norm=clamp(out.steer_norm, -1.0, 1.0),
        speed_mps=max(0.0, out.speed_mps),
        brake_norm=clamp(out.brake_norm, 0.0, 1.0),
    )


class StopSignStateMachine:
    def __init__(self, detect_threshold: float, wait_s: float, cooldown_s: float, max_stopping_s: float):
        self.detect_threshold = detect_threshold
        self.wait_s = wait_s
        self.cooldown_s = cooldown_s
        self.max_stopping_s = max(0.5, max_stopping_s)
        self.state = "searching"
        self.until_s = 0.0
        self._state_entered_s = 0.0

    def update(self, stop_score: float, speed_mps: float, now_s: float) -> bool:
        """
        Returns True while vehicle must remain stopped.
        """
        if self.state == "searching":
            if stop_score >= self.detect_threshold:
                self.state = "approaching"
                self._state_entered_s = now_s
            return False

        if self.state == "approaching":
            if stop_score < 0.30 * self.detect_threshold:
                self.state = "searching"
                self._state_entered_s = now_s
                return False
            # Trigger stop once the sign is confidently observed.
            if stop_score >= self.detect_threshold * 1.25:
                self.state = "stopping"
                self._state_entered_s = now_s
            return self.state == "stopping"

        if self.state == "stopping":
            # Hold full stop until cart is effectively stationary.
            # In replay, measured speed may not respond to commanded brake, so
            # force progress after a bounded stopping window.
            if speed_mps <= 0.20 or (now_s - self._state_entered_s) >= self.max_stopping_s:
                self.state = "waiting"
                self.until_s = now_s + self.wait_s
                self._state_entered_s = now_s
            return True

        if self.state == "waiting":
            if now_s >= self.until_s:
                self.state = "cooldown"
                self.until_s = now_s + self.cooldown_s
                self._state_entered_s = now_s
                return False
            return True

        if self.state == "cooldown":
            if now_s >= self.until_s:
                self.state = "searching"
                self._state_entered_s = now_s
            return False

        self.state = "searching"
        self._state_entered_s = now_s
        return False


class SafetySupervisor:
    def __init__(self, stop_distance_m: float, caution_distance_m: float):
        self.stop_distance_m = stop_distance_m
        self.caution_distance_m = caution_distance_m

    def apply(
        self,
        cmd: PolicyCommand,
        min_depth_m: float,
        must_stop_for_sign: bool,
        yolo_hazard: bool,
        route_done: bool,
    ) -> tuple[PolicyCommand, str]:
        reason = "ok"
        out = PolicyCommand(cmd.steer_norm, cmd.speed_mps, cmd.brake_norm)

        if route_done:
            return PolicyCommand(out.steer_norm, 0.0, 1.0), "route_done"
        if must_stop_for_sign:
            return PolicyCommand(out.steer_norm, 0.0, 1.0), "stop_sign"
        if yolo_hazard:
            return PolicyCommand(out.steer_norm, 0.0, 1.0), "yolo_hazard"
        if min_depth_m <= self.stop_distance_m:
            return PolicyCommand(out.steer_norm, 0.0, 1.0), "obstacle_stop"
        if min_depth_m <= self.caution_distance_m:
            out.speed_mps = min(out.speed_mps, 1.4)
            reason = "obstacle_caution"

        if out.brake_norm > 0.55:
            out.speed_mps = 0.0
        return out, reason


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waypoints", type=Path, default=None, help="CSV with lat,lon rows.")
    ap.add_argument("--map-route-json", type=Path, default=None, help="map_route.json with route_latlon.")
    ap.add_argument("--arrive-radius-m", type=float, default=2.0, help="Waypoint hit radius (m).")
    ap.add_argument("--route-lookahead-points", type=int, default=10, help="Waypoint lookahead for route bearing target.")
    ap.add_argument("--route-snap-window", type=int, default=220, help="Forward waypoint search window for nearest snap.")

    ap.add_argument("--gps-port", default=None, help="NMEA serial port (e.g. /dev/ttyUSB0).")
    ap.add_argument("--gps-baud", type=int, default=115200, help="GPS/NMEA serial baud.")
    ap.add_argument("--replay-gps-json", type=Path, default=None, help="gps.json or gps.jsonl replay source.")
    ap.add_argument(
        "--auto-caddy",
        action="store_true",
        help="Load latest Caddy-Training-Data session (videos, gps.jsonl, RealSense depth, ego/control).",
    )
    ap.add_argument("--caddy-session", type=Path, default=None, help="Caddy-Training-Data-* directory override.")
    ap.add_argument(
        "--use-realsense-depth",
        action="store_true",
        help="Replay Intel RealSense depth for obstacle ranging + BEV (implies --no-stereo).",
    )
    ap.add_argument("--bev-inset", action="store_true", help="Draw depth-BEV inset on debug/overlay video.")
    ap.add_argument("--replay-ego-jsonl", type=Path, default=None, help="ego.jsonl replay source with yaw-rate/curvature/speed.")
    ap.add_argument("--replay-control-jsonl", type=Path, default=None, help="control.jsonl replay source with steering/gas/brake telemetry.")
    ap.add_argument("--auto-load-replay-signals", action="store_true", help="Auto-load ego/control jsonl next to --replay-gps-json when present.")
    ap.add_argument("--replay-rate", type=float, default=1.0, help="Replay speed multiplier.")
    ap.add_argument("--mock-lat", type=float, default=None, help="Fallback/mock current latitude.")
    ap.add_argument("--mock-lon", type=float, default=None, help="Fallback/mock current longitude.")
    ap.add_argument("--mock-course-deg", type=float, default=0.0, help="Fallback heading when GPS has no course.")
    ap.add_argument("--mock-speed-mps", type=float, default=0.0, help="Fallback speed when GPS is absent.")

    ap.add_argument("--left-cam", type=int, default=0, help="Left stereo camera index.")
    ap.add_argument("--right-cam", type=int, default=1, help="Right stereo camera index.")
    ap.add_argument("--cam-width", type=int, default=640)
    ap.add_argument("--cam-height", type=int, default=480)
    ap.add_argument("--front-wide-video", type=Path, default=None, help="Replay front-wide camera video.")
    ap.add_argument("--front-narrow-video", type=Path, default=None, help="Replay front-narrow camera video.")
    ap.add_argument("--left-video", type=Path, default=None, help="Replay left camera video.")
    ap.add_argument("--right-video", type=Path, default=None, help="Replay right camera video.")
    ap.add_argument("--video-loop", action="store_true", help="Loop replay videos on EOF.")
    ap.add_argument("--stereo-baseline-m", type=float, default=0.18, help="Physical baseline between stereo cameras.")
    ap.add_argument("--stereo-hfov-deg", type=float, default=120.0, help="Approx horizontal FOV for depth scaling.")
    ap.add_argument("--no-stereo", action="store_true", help="Disable stereo camera ingest; use depth fallback.")
    ap.add_argument("--depth-fallback-m", type=float, default=99.0, help="Synthetic depth when stereo is disabled.")

    ap.add_argument("--policy-onnx", type=Path, default=None, help="Optional ONNX policy model.")
    ap.add_argument(
        "--planner-mode",
        choices=("legacy", "shadow", "hybrid", "primary"),
        default="shadow",
        help=(
            "Planner arbitration mode. "
            "legacy=existing E2E policy only, "
            "shadow=run UniAD planner without actuation authority, "
            "hybrid=use UniAD when healthy else fallback, "
            "primary=prefer UniAD with fallback guards."
        ),
    )
    ap.add_argument(
        "--uniad-onnx",
        type=Path,
        default=None,
        help="Optional UniAD-style planner ONNX. If absent, shadow planner runs heuristic fallback.",
    )
    ap.add_argument("--uniad-min-confidence", type=float, default=0.55, help="Minimum planner confidence for control authority.")
    ap.add_argument("--uniad-stale-timeout-s", type=float, default=0.25, help="Max age of successful UniAD output before fallback.")
    ap.add_argument("--uniad-max-latency-ms", type=float, default=80.0, help="Max allowed planner inference latency before fallback.")
    ap.add_argument("--uniad-hybrid-weight", type=float, default=0.70, help="Blending weight for UniAD in hybrid mode.")
    ap.add_argument("--uniad-warmup-runs", type=int, default=2, help="Number of warmup inferences on startup.")
    ap.add_argument("--uniad-input-width", type=int, default=512, help="UniAD camera tensor width.")
    ap.add_argument("--uniad-input-height", type=int, default=320, help="UniAD camera tensor height.")
    ap.add_argument("--uniad-horizon-steps", type=int, default=8, help="UniAD planning horizon steps.")
    ap.add_argument("--uniad-occupancy-cell-m", type=float, default=0.4, help="Meters per occupancy cell in planner postprocess.")
    ap.add_argument("--uniad-occupancy-stop-risk", type=float, default=0.70, help="Risk threshold for occupancy-based hazard stop.")
    ap.add_argument("--uniad-occupancy-emergency-risk", type=float, default=0.86, help="Emergency occupancy risk threshold.")
    ap.add_argument("--uniad-min-ttc-s", type=float, default=2.0, help="Min time-to-collision before emergency braking.")
    ap.add_argument("--uniad-motion-occupancy-radius-m", type=float, default=0.9, help="Radius used when rasterizing motion forecasts into occupancy.")
    ap.add_argument("--uniad-motion-occupancy-risk", type=float, default=0.74, help="Risk assigned to motion-derived occupancy cells.")
    ap.add_argument(
        "--jetson-opt",
        action="store_true",
        help="Enable Jetson-oriented ONNX Runtime provider chain (TensorRT/CUDA/CPU).",
    )
    ap.add_argument("--prefer-fp16", action="store_true", help="Use FP16 planner input tensors when possible.")
    ap.add_argument("--yolo-onnx", type=Path, default=None, help="Optional YOLO ONNX model for object detection.")
    ap.add_argument(
        "--yolo-objects",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When YOLO is loaded, draw all detected objects with distance on the preview.",
    )
    ap.add_argument(
        "--hazard-source",
        choices=("uniad", "yolo", "hybrid"),
        default="uniad",
        help="Hazard stop source: UniAD occupancy, YOLO, or either.",
    )
    ap.add_argument("--yolo-imgsz", type=int, default=640, help="YOLO network input size.")
    ap.add_argument("--yolo-conf-thresh", type=float, default=0.30, help="YOLO confidence threshold.")
    ap.add_argument("--yolo-nms-thresh", type=float, default=0.45, help="YOLO NMS threshold.")
    ap.add_argument("--yolo-hazard-risk-thresh", type=float, default=0.58, help="Risk threshold for YOLO hazard activation.")
    ap.add_argument("--yolo-hazard-center-band", type=float, default=0.32, help="Center-band ratio for YOLO hazard gating.")
    ap.add_argument("--yolo-hazard-trigger-frames", type=int, default=2, help="Consecutive hazard frames required before asserting hazard.")
    ap.add_argument("--yolo-hazard-release-frames", type=int, default=3, help="Consecutive clear frames required before clearing hazard.")
    ap.add_argument(
        "--yolo-hazard-cameras",
        choices=("front_only", "all"),
        default="front_only",
        help="Cameras considered for YOLO hazard gating.",
    )
    ap.add_argument(
        "--stop-sign-source",
        choices=("off", "heuristic", "yolo", "hybrid"),
        default="yolo",
        help="Stop-sign trigger source; yolo/hybrid require --yolo-onnx.",
    )
    ap.add_argument("--stop-threshold", type=float, default=0.45, help="Stop-sign detector threshold.")
    ap.add_argument("--stop-wait-s", type=float, default=3.0, help="Full-stop dwell time.")
    ap.add_argument("--stop-cooldown-s", type=float, default=8.0, help="Re-trigger suppression window.")
    ap.add_argument("--stop-max-stopping-s", type=float, default=2.5, help="Max time to remain in stopping state before progressing.")
    ap.add_argument("--stop-yolo-center-band", type=float, default=0.40, help="Center-band ratio for YOLO stop-sign gating.")
    ap.add_argument("--stop-yolo-min-area-ratio", type=float, default=0.004, help="Minimum YOLO stop-sign area ratio.")
    ap.add_argument("--obstacle-stop-m", type=float, default=2.0, help="Depth threshold for emergency stop.")
    ap.add_argument("--obstacle-caution-m", type=float, default=4.0, help="Depth threshold for slowing.")
    ap.add_argument(
        "--lane-controller",
        choices=("blend", "sunnypilot", "route_stanley"),
        default="sunnypilot",
        help="Lane-centering controller mode.",
    )
    ap.add_argument("--lane-min-conf", type=float, default=0.25, help="Min lane confidence to engage lane centering.")
    ap.add_argument("--lane-kp", type=float, default=0.55, help="Lane PID proportional gain.")
    ap.add_argument("--lane-ki", type=float, default=0.06, help="Lane PID integral gain.")
    ap.add_argument("--lane-kd", type=float, default=0.04, help="Lane PID derivative gain.")
    ap.add_argument("--lane-lookahead-gain", type=float, default=0.55, help="Lane lookahead gain.")
    ap.add_argument("--lane-i-limit", type=float, default=0.45, help="Lane integral clamp.")
    ap.add_argument("--lane-max-correction", type=float, default=0.45, help="Max lane steer correction in norm units.")
    ap.add_argument("--lane-heading-ff-gain", type=float, default=0.03, help="Heading feed-forward gain in lane controller.")
    ap.add_argument(
        "--lane-source",
        choices=("auto", "front_narrow", "front_wide", "left", "right"),
        default="auto",
        help="Camera feed to use for lane centering.",
    )
    ap.add_argument(
        "--lane-route-gate-deg",
        type=float,
        default=45.0,
        help="If |heading error| exceeds this, down-weight route steering while lane is active.",
    )
    ap.add_argument(
        "--lane-route-weight-gated",
        type=float,
        default=0.25,
        help="Route steering weight when heading error gate is active (0..1).",
    )
    ap.add_argument(
        "--route-stanley-k-heading",
        type=float,
        default=0.75,
        help="Heading-error gain for route_stanley controller.",
    )
    ap.add_argument(
        "--route-stanley-k-cross-track",
        type=float,
        default=1.40,
        help="Cross-track gain for route_stanley controller.",
    )
    ap.add_argument(
        "--route-stanley-max-cross-track-m",
        type=float,
        default=3.0,
        help="Clamp cross-track error magnitude used by route_stanley.",
    )
    ap.add_argument(
        "--route-stanley-soft-speed-mps",
        type=float,
        default=0.7,
        help="Soft speed in denominator for Stanley cross-track term.",
    )
    ap.add_argument(
        "--route-stanley-deadband-m",
        type=float,
        default=0.10,
        help="Cross-track deadband in meters.",
    )
    ap.add_argument(
        "--route-stanley-max-correction",
        type=float,
        default=0.60,
        help="Max normalized steer correction from route_stanley.",
    )
    ap.add_argument(
        "--route-stanley-lowpass-tau-s",
        type=float,
        default=0.35,
        help="Low-pass smoothing time constant for route_stanley output.",
    )
    ap.add_argument(
        "--route-stanley-policy-weight",
        type=float,
        default=0.20,
        help="Weight kept from base policy when route_stanley is active (0..1).",
    )

    ap.add_argument("--max-speed-mps", type=float, default=4.0, help="Planner speed ceiling (~9 mph default).")
    ap.add_argument(
        "--steer-max-deg",
        type=float,
        default=min(90.0, STEERING_MAX_DEG, -STEERING_MIN_DEG),
        help="Soft steering authority in degrees.",
    )
    ap.add_argument("--hz", type=float, default=20.0, help="Control loop frequency.")
    ap.add_argument("--steer-rate-limit-deg-s", type=float, default=45.0, help="Steering command slew-rate limit in deg/s.")
    ap.add_argument("--steer-filter-tau-s", type=float, default=0.28, help="Low-pass time constant for steering command smoothing.")
    ap.add_argument(
        "--steer-actuation-source",
        choices=("off", "auto", "replay", "odrive"),
        default="auto",
        help="Steering measurement source used for command tracking compensation.",
    )
    ap.add_argument(
        "--steer-actuation-kp",
        type=float,
        default=0.10,
        help="Proportional gain for steering command-vs-measured tracking compensation.",
    )
    ap.add_argument(
        "--steer-actuation-deadband-deg",
        type=float,
        default=2.0,
        help="Ignore steering tracking error magnitudes below this threshold.",
    )
    ap.add_argument(
        "--steer-actuation-max-corr-deg",
        type=float,
        default=12.0,
        help="Clamp for steering tracking compensation in degrees.",
    )
    ap.add_argument("--max-runtime-s", type=float, default=0.0, help="Optional stop after this many seconds.")
    ap.add_argument("--telemetry-log", type=Path, default=None, help="Optional JSONL telemetry path for KPI benchmarking.")
    ap.add_argument("--telemetry-flush-interval-s", type=float, default=1.0, help="Telemetry flush interval in seconds.")
    ap.add_argument("--run-tag", default="baseline", help="Tag stored in telemetry rows for benchmark grouping.")
    ap.add_argument("--overlay-video-out", type=Path, default=None, help="Optional output path for overlay MP4.")
    ap.add_argument("--overlay-video-fps", type=float, default=10.0, help="FPS for overlay video output.")
    ap.add_argument("--show", action="store_true", help="Show debug camera window.")

    ap.add_argument("--mode", choices=("full", "steering", "pedals"), default="full")
    ap.add_argument("--arduino-port", default=None, help="Pedal controller serial device.")
    ap.add_argument("--dry-run", action="store_true", help="No hardware actuation.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from golfcart_data import (
            apply_caddy_defaults_to_args,
            is_caddy_session,
            replay_gps_path,
            resolve_caddy_session,
            resolve_data_root,
        )
        from realsense_depth_replay import RealSenseDepthReplay
    except ImportError:
        apply_caddy_defaults_to_args = None
        is_caddy_session = None
        replay_gps_path = None
        resolve_data_root = None
        resolve_caddy_session = None
        RealSenseDepthReplay = None

    if args.auto_caddy and apply_caddy_defaults_to_args is not None:
        apply_caddy_defaults_to_args(args)
        args.auto_load_replay_signals = True
        args.use_realsense_depth = True
        args.bev_inset = True
        args.no_stereo = True
        print("[caddy] auto-loaded session paths")

    if args.use_realsense_depth:
        args.no_stereo = True

    if args.waypoints is None and args.map_route_json is None:
        gps_route: Path | None = None
        if args.replay_gps_json is not None:
            gps_route = args.replay_gps_json
        elif args.auto_caddy and replay_gps_path is not None:
            gps_route = replay_gps_path(args.caddy_session)
        if gps_route is not None and gps_route.suffix.lower() == ".jsonl":
            route = WaypointManager.from_gps_jsonl(
                gps_route,
                arrive_radius_m=args.arrive_radius_m,
                lookahead_points=args.route_lookahead_points,
                snap_window=args.route_snap_window,
            )
        else:
            raise SystemExit("pass --waypoints, --map-route-json, or --auto-caddy with gps.jsonl")
    elif args.map_route_json is not None:
        route = WaypointManager.from_map_route_json(
            args.map_route_json,
            arrive_radius_m=args.arrive_radius_m,
            lookahead_points=args.route_lookahead_points,
            snap_window=args.route_snap_window,
        )
    else:
        route = WaypointManager.from_csv(
            args.waypoints,
            arrive_radius_m=args.arrive_radius_m,
            lookahead_points=args.route_lookahead_points,
            snap_window=args.route_snap_window,
        )

    replay_gps: ReplayGps | None = None
    replay_ego: JsonlReplaySeries | None = None
    replay_control: JsonlReplaySeries | None = None
    gps: GpsReader | None = None
    if args.replay_gps_json is not None:
        replay_gps = ReplayGps(args.replay_gps_json, replay_rate=args.replay_rate)
        auto_ego = args.replay_gps_json.parent / "ego.jsonl"
        auto_control = args.replay_gps_json.parent / "control.jsonl"
        ego_path = args.replay_ego_jsonl
        control_path = args.replay_control_jsonl
        if args.auto_load_replay_signals:
            if ego_path is None and auto_ego.exists():
                ego_path = auto_ego
            if control_path is None and auto_control.exists():
                control_path = auto_control
        if ego_path is not None and ego_path.exists():
            replay_ego = JsonlReplaySeries(
                ego_path,
                fields={
                    "speed_mps": 0.0,
                    "yaw_rate_rad_s": 0.0,
                    "curvature_inv_m": 0.0,
                },
            )
        if control_path is not None and control_path.exists():
            replay_control = JsonlReplaySeries(
                control_path,
                fields={
                    "steer_deg": 0.0,
                    "gas_frac": 0.0,
                    "brake_frac": 0.0,
                },
            )
    else:
        gps = GpsReader(args.gps_port, args.gps_baud, dry_run=args.dry_run)
    stereo = StereoDepth(
        left_idx=args.left_cam,
        right_idx=args.right_cam,
        width=args.cam_width,
        height=args.cam_height,
        baseline_m=args.stereo_baseline_m,
        hfov_deg=args.stereo_hfov_deg,
        dry_run=args.dry_run,
        disabled=args.no_stereo,
        fallback_depth_m=args.depth_fallback_m,
    )
    realsense_replay = None
    if args.use_realsense_depth:
        if RealSenseDepthReplay is None:
            raise SystemExit("RealSense replay requires scripts/realsense_depth_replay.py on PYTHONPATH")
        session = args.caddy_session
        if session is None and resolve_caddy_session is not None:
            session = resolve_caddy_session()
        realsense_replay = RealSenseDepthReplay(
            session_dir=session,
            replay_rate=args.replay_rate,
        )
    stop_detector = StopSignDetector()
    lane_detector = LaneDetector()
    lane_controller = SunnypilotLaneCentering(
        kp=args.lane_kp,
        ki=args.lane_ki,
        kd=args.lane_kd,
        lookahead_gain=args.lane_lookahead_gain,
        min_conf=args.lane_min_conf,
        i_limit=args.lane_i_limit,
        max_correction=args.lane_max_correction,
        heading_ff_gain=args.lane_heading_ff_gain,
    )
    route_stanley_controller = RouteStanleyController(
        k_heading=args.route_stanley_k_heading,
        k_cross_track=args.route_stanley_k_cross_track,
        max_cross_track_m=args.route_stanley_max_cross_track_m,
        soft_speed_mps=args.route_stanley_soft_speed_mps,
        deadband_m=args.route_stanley_deadband_m,
        max_correction=args.route_stanley_max_correction,
        lowpass_tau_s=args.route_stanley_lowpass_tau_s,
    )
    yolo = YoloDetector(
        onnx_path=args.yolo_onnx,
        imgsz=args.yolo_imgsz,
        conf_thresh=args.yolo_conf_thresh,
        nms_thresh=args.yolo_nms_thresh,
    )
    if args.stop_sign_source in ("yolo", "hybrid") and not yolo.enabled:
        print("[stop] YOLO stop-sign source selected but detector is disabled; stop-sign score will stay zero.")
    if args.hazard_source in ("yolo", "hybrid") and not yolo.enabled:
        print("[hazard] YOLO hazard source selected but detector is disabled; YOLO hazards will stay false.")
    policy = E2EPolicy(onnx_path=args.policy_onnx, max_speed_mps=args.max_speed_mps)
    planner_mode: PlannerMode = args.planner_mode
    uniad = UniADShadowPlanner(
        UniADRuntimeConfig(
            onnx_path=args.uniad_onnx,
            max_speed_mps=args.max_speed_mps,
            min_confidence=args.uniad_min_confidence,
            stale_timeout_s=args.uniad_stale_timeout_s,
            max_latency_ms=args.uniad_max_latency_ms,
            enable_jetson_optimizations=args.jetson_opt,
            prefer_fp16=args.prefer_fp16,
            warmup_runs=args.uniad_warmup_runs,
            trt_cache_dir=PROJECT_ROOT / "artifacts" / "trt_cache",
            input_width=args.uniad_input_width,
            input_height=args.uniad_input_height,
            horizon_steps=args.uniad_horizon_steps,
            occupancy_cell_m=args.uniad_occupancy_cell_m,
            occupancy_stop_risk=args.uniad_occupancy_stop_risk,
            occupancy_emergency_risk=args.uniad_occupancy_emergency_risk,
            min_ttc_s=args.uniad_min_ttc_s,
            motion_occupancy_radius_m=args.uniad_motion_occupancy_radius_m,
            motion_occupancy_risk=args.uniad_motion_occupancy_risk,
        )
    )
    stop_sm = StopSignStateMachine(
        detect_threshold=args.stop_threshold,
        wait_s=args.stop_wait_s,
        cooldown_s=args.stop_cooldown_s,
        max_stopping_s=args.stop_max_stopping_s,
    )
    safety = SafetySupervisor(
        stop_distance_m=args.obstacle_stop_m,
        caution_distance_m=args.obstacle_caution_m,
    )

    control_steering = args.mode in ("full", "steering")
    control_pedals = args.mode in ("full", "pedals")
    gas_cap = effective_gas_cap(FSD_GAS_LIMIT)
    print(f"[limits] effective FSD gas cap = {gas_cap:.3f}")
    print(f"[stack] canonical_runtime={CANONICAL_RUNTIME_STACK} planner_mode={planner_mode}")

    pedals: PedalLink | None = None
    steering: SteeringLink | None = None
    keepalive: KeepAlive | None = None
    steer_filter = SteeringCommandFilter(
        max_rate_deg_s=args.steer_rate_limit_deg_s,
        tau_s=args.steer_filter_tau_s,
    )
    prev_steer_norm_cmd = 0.0
    yolo_hazard_debouncer = HazardDebouncer(
        trigger_frames=args.yolo_hazard_trigger_frames,
        release_frames=args.yolo_hazard_release_frames,
    )
    overlay_writer: cv2.VideoWriter | None = None
    overlay_written = 0
    telemetry = TelemetryLogger(args.telemetry_log)
    video_feeds: dict[str, VideoReplayFeed] = {}
    hw_lock = threading.Lock()
    loop_dt = 1.0 / args.hz
    last_print = 0.0
    last_flush = time.monotonic()
    run_started = time.monotonic()
    prev_loop_started = run_started
    if args.overlay_video_out is not None:
        args.overlay_video_out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[overlay] will write video to {args.overlay_video_out}")

    try:
        for name, path in (
            ("front_wide", args.front_wide_video),
            ("front_narrow", args.front_narrow_video),
            ("left", args.left_video),
            ("right", args.right_video),
        ):
            if path is not None:
                video_feeds[name] = VideoReplayFeed(path, loop=args.video_loop)
        if control_pedals:
            pedals = PedalLink(args.arduino_port, dry_run=args.dry_run)
        if control_steering:
            steering = SteeringLink(dry_run=args.dry_run, stick_steering="absolute")
            steering.arm_watchdog()
        keepalive = KeepAlive(pedals, steering, hw_lock, hz=max(20.0, args.hz))
        keepalive.start()

        while True:
            if args.max_runtime_s > 0.0 and (time.monotonic() - run_started) >= args.max_runtime_s:
                print(f"[main] max runtime reached ({args.max_runtime_s:.1f}s).")
                break

            t0 = time.monotonic()

            if replay_gps is not None:
                fix = replay_gps.poll(t0)
            else:
                assert gps is not None
                gps.poll()
                fix = gps.latest_fix
            if fix is None:
                if args.mock_lat is None or args.mock_lon is None:
                    print("[gps] no fix yet. Provide --mock-lat/--mock-lon or connect GPS.")
                    time.sleep(0.2)
                    continue
                fix = GpsFix(
                    lat=args.mock_lat,
                    lon=args.mock_lon,
                    speed_mps=args.mock_speed_mps,
                    course_deg=args.mock_course_deg,
                    fix_quality=0,
                    sats=0,
                    timestamp_s=t0,
                )

            left, _right, stereo_depth, min_depth_m = stereo.grab()
            depth_source = "stereo" if not args.no_stereo else "fallback"
            perception_depth_m: np.ndarray | None = stereo_depth
            bev_frame = None
            if realsense_replay is not None:
                rs_color, rs_depth, rs_min, bev_frame = realsense_replay.grab(t0)
                min_depth_m = rs_min
                depth_source = "realsense"
                if rs_depth is not None:
                    perception_depth_m = rs_depth
                if rs_color is not None:
                    left = rs_color

            replay_frames: dict[str, np.ndarray] = {}
            for name, feed in video_feeds.items():
                frame = feed.read()
                if frame is not None:
                    replay_frames[name] = frame
            if video_feeds and not replay_frames:
                print("[video] all replay feeds ended.")
                break

            perception_frame = left
            perception_name = "stereo"
            if perception_frame is None:
                for candidate in ("front_wide", "front_narrow", "left", "right"):
                    if candidate in replay_frames:
                        perception_frame = replay_frames[candidate]
                        perception_name = candidate
                        break
            if perception_frame is None and replay_frames:
                perception_name, perception_frame = next(iter(replay_frames.items()))

            stop_score_heuristic = stop_detector.score(perception_frame) if args.stop_sign_source in ("heuristic", "hybrid") else 0.0
            stop_score_yolo = 0.0
            lane_source_name = perception_name
            lane_frame = perception_frame
            if args.lane_source != "auto":
                candidate = replay_frames.get(args.lane_source)
                if candidate is not None:
                    lane_source_name = args.lane_source
                    lane_frame = candidate
            else:
                if "front_narrow" in replay_frames:
                    lane_source_name = "front_narrow"
                    lane_frame = replay_frames["front_narrow"]
                elif "front_wide" in replay_frames:
                    lane_source_name = "front_wide"
                    lane_frame = replay_frames["front_wide"]
                elif perception_frame is left and perception_frame is not None:
                    lane_source_name = "stereo"
                    lane_frame = perception_frame
            lane = lane_detector.infer(lane_frame)
            primary_yolo_dets: list[YoloDetection] = []
            object_dets: list[PredDetection] = []
            yolo_total_dets = 0
            yolo_hazard_score_max = 0.0
            yolo_hazard_raw = False
            yolo_hazard = False
            need_yolo = args.hazard_source in ("yolo", "hybrid") or args.stop_sign_source in ("yolo", "hybrid")
            need_vis = args.show or args.overlay_video_out is not None
            run_yolo = yolo.enabled and perception_frame is not None and (
                need_yolo or (args.yolo_objects and need_vis)
            )
            if run_yolo:
                primary_yolo_dets = yolo.infer(perception_frame)
                yolo_total_dets = len(primary_yolo_dets)
                if perception_frame is not None:
                    check_primary_hazard = args.yolo_hazard_cameras == "all" or perception_name in ("front_wide", "front_narrow", "stereo")
                    if check_primary_hazard:
                        yolo_hazard_score_max = max(
                            yolo_hazard_score_max,
                            yolo_hazard_score(
                                primary_yolo_dets,
                                perception_frame.shape,
                                conf_thresh=args.yolo_conf_thresh,
                                center_band_ratio=args.yolo_hazard_center_band,
                            ),
                        )
                if perception_frame is not None:
                    stop_score_yolo = max(
                        stop_score_yolo,
                        yolo_stop_sign_score(
                            primary_yolo_dets,
                            perception_frame.shape,
                            conf_thresh=max(0.20, args.yolo_conf_thresh),
                            center_band_ratio=args.stop_yolo_center_band,
                            min_area_ratio=args.stop_yolo_min_area_ratio,
                        ),
                    )
                for name, frame in replay_frames.items():
                    if name == perception_name:
                        continue
                    dets = yolo.infer(frame)
                    yolo_total_dets += len(dets)
                    check_this_cam = args.yolo_hazard_cameras == "all" or name in ("front_wide", "front_narrow")
                    if check_this_cam:
                        yolo_hazard_score_max = max(
                            yolo_hazard_score_max,
                            yolo_hazard_score(
                                dets,
                                frame.shape,
                                conf_thresh=args.yolo_conf_thresh,
                                center_band_ratio=args.yolo_hazard_center_band,
                            ),
                        )
                    if name in ("front_wide", "front_narrow"):
                        stop_score_yolo = max(
                            stop_score_yolo,
                            yolo_stop_sign_score(
                                dets,
                                frame.shape,
                                conf_thresh=max(0.20, args.yolo_conf_thresh),
                                center_band_ratio=args.stop_yolo_center_band,
                                min_area_ratio=args.stop_yolo_min_area_ratio,
                            ),
                        )
                yolo_hazard_raw = yolo_hazard_score_max >= args.yolo_hazard_risk_thresh
                yolo_hazard = yolo_hazard_debouncer.update(yolo_hazard_raw)

            if run_yolo and args.yolo_objects and perception_frame is not None:
                yolo_names = getattr(yolo.model, "names", None) if yolo.model is not None else None
                raw_objects = [
                    PredDetection(
                        cls_id=d.cls_id,
                        conf=d.conf,
                        x1=d.x1,
                        y1=d.y1,
                        x2=d.x2,
                        y2=d.y2,
                        name=str((yolo_names or {}).get(d.cls_id, d.cls_id)),
                    )
                    for d in primary_yolo_dets
                ]
                rs_splat = realsense_replay._splat if realsense_replay is not None else None
                object_dets = enrich_detections_metric(
                    raw_objects,
                    depth_m=perception_depth_m,
                    splat=rs_splat,
                )

            if args.stop_sign_source == "off":
                stop_score = 0.0
            elif args.stop_sign_source == "heuristic":
                stop_score = stop_score_heuristic
            elif args.stop_sign_source == "yolo":
                stop_score = stop_score_yolo
            else:
                stop_score = max(stop_score_heuristic, stop_score_yolo)
            goal_dist_m, heading_error_deg, route_done = route.guidance(fix)
            route_crosstrack_m, route_seg_heading_deg = route.lateral_metrics(fix)
            loop_now_dt_s = max(1e-3, t0 - prev_loop_started)
            prev_loop_started = t0
            replay_rel_t = replay_gps.last_rel_t if replay_gps is not None else None
            signals = ReplaySignals(ego_speed_mps=fix.speed_mps)
            if replay_rel_t is not None and replay_ego is not None:
                ego_vals = replay_ego.sample(replay_rel_t)
                signals.ego_speed_mps = ego_vals.get("speed_mps", fix.speed_mps)
                signals.yaw_rate_rad_s = ego_vals.get("yaw_rate_rad_s", 0.0)
                signals.curvature_inv_m = ego_vals.get("curvature_inv_m", 0.0)
            if replay_rel_t is not None and replay_control is not None:
                ctl_vals = replay_control.sample(replay_rel_t)
                signals.steer_deg_meas = ctl_vals.get("steer_deg", 0.0)
                signals.gas_frac_meas = clamp(ctl_vals.get("gas_frac", 0.0), 0.0, 1.0)
                signals.brake_frac_meas = clamp(ctl_vals.get("brake_frac", 0.0), 0.0, 1.0)
            steer_deg_meas = signals.steer_deg_meas
            steer_meas_source = "none"
            odrive_steer_deg: float | None = None
            if steering is not None and not steering.dry_run:
                odrive_steer_deg = steering.column_deg_estimate()
            if args.steer_actuation_source == "replay":
                if replay_control is not None:
                    steer_meas_source = "replay"
            elif args.steer_actuation_source == "odrive":
                if odrive_steer_deg is not None:
                    steer_deg_meas = odrive_steer_deg
                    steer_meas_source = "odrive"
            elif args.steer_actuation_source == "auto":
                if odrive_steer_deg is not None:
                    steer_deg_meas = odrive_steer_deg
                    steer_meas_source = "odrive"
                elif replay_control is not None:
                    steer_meas_source = "replay"
            ego_speed_for_infer = signals.ego_speed_mps if replay_ego is not None else fix.speed_mps

            base_cmd = policy.infer(
                heading_error_deg=heading_error_deg,
                goal_distance_m=goal_dist_m,
                ego_speed_mps=ego_speed_for_infer,
                stop_sign_score=stop_score,
                min_depth_m=min_depth_m,
            )
            lane_corr = 0.0
            lane_active = False
            if args.lane_controller == "sunnypilot":
                lane_corr, lane_active = lane_controller.update(
                    lane=lane,
                    heading_error_deg=heading_error_deg,
                    speed_mps=ego_speed_for_infer,
                    dt_s=loop_dt,
                )
                if lane_active:
                    route_weight = 1.0
                    if abs(heading_error_deg) >= args.lane_route_gate_deg:
                        route_weight = clamp(args.lane_route_weight_gated, 0.0, 1.0)
                    base_cmd.steer_norm = clamp(base_cmd.steer_norm * route_weight + lane_corr, -1.0, 1.0)
                route_stanley_controller.reset()
            elif args.lane_controller == "route_stanley":
                lane_corr, lane_active = route_stanley_controller.update(
                    heading_error_deg=heading_error_deg,
                    cross_track_error_m=route_crosstrack_m,
                    speed_mps=ego_speed_for_infer,
                    dt_s=loop_dt,
                    route_done=route_done,
                )
                if lane_active:
                    policy_weight = clamp(args.route_stanley_policy_weight, 0.0, 1.0)
                    base_cmd.steer_norm = clamp(base_cmd.steer_norm * policy_weight + lane_corr, -1.0, 1.0)
                lane_controller.reset()
            elif lane.valid and lane.confidence >= args.lane_min_conf:
                # Legacy blend mode for comparison/backwards compatibility.
                lane_corr = 0.28 * lane.offset_norm
                blended = 0.72 * base_cmd.steer_norm + 0.28 * lane.offset_norm
                base_cmd.steer_norm = clamp(blended, -1.0, 1.0)
                lane_active = True
                lane_controller.reset()
                route_stanley_controller.reset()
            else:
                lane_controller.reset()
                route_stanley_controller.reset()
            planner_input = PlannerInput(
                heading_error_deg=heading_error_deg,
                goal_distance_m=goal_dist_m,
                ego_speed_mps=ego_speed_for_infer,
                stop_sign_score=stop_score,
                min_depth_m=min_depth_m,
                lane_offset_norm=lane.offset_norm,
                lane_confidence=lane.confidence,
                yaw_rate_rad_s=signals.yaw_rate_rad_s,
                curvature_inv_m=signals.curvature_inv_m,
                steer_deg_meas=steer_deg_meas,
                gas_frac_meas=signals.gas_frac_meas,
                brake_frac_meas=signals.brake_frac_meas,
                fix_quality=fix.fix_quality,
                satellites=fix.sats,
                route_done=route_done,
                dt_s=loop_now_dt_s,
            )
            baseline_out = to_planner_output(base_cmd, source="legacy_policy")
            uniad_frames = dict(replay_frames)
            if perception_frame is not None:
                uniad_frames.setdefault(perception_name, perception_frame)
                uniad_frames["perception"] = perception_frame
            shadow_state = uniad.infer_fullstack(planner_input, camera_frames=uniad_frames)
            shadow_out = shadow_state.planner
            gated_shadow = uniad.health_gate(shadow_out, baseline_out)
            shadow_has_real_model = gated_shadow.source.startswith("uniad_onnx")

            selected_out = baseline_out
            planner_decision = "legacy_only"
            if planner_mode == "shadow":
                selected_out = baseline_out
                planner_decision = f"shadow:{shadow_out.source}:{shadow_out.health_reason}"
            elif planner_mode == "hybrid":
                if gated_shadow.healthy:
                    blend_w = clamp(args.uniad_hybrid_weight, 0.0, 1.0)
                    selected_out = PlannerOutput(
                        steer_norm=clamp(
                            blend_w * gated_shadow.steer_norm + (1.0 - blend_w) * baseline_out.steer_norm,
                            -1.0,
                            1.0,
                        ),
                        speed_mps=max(
                            0.0,
                            blend_w * gated_shadow.speed_mps + (1.0 - blend_w) * baseline_out.speed_mps,
                        ),
                        brake_norm=clamp(
                            blend_w * gated_shadow.brake_norm + (1.0 - blend_w) * baseline_out.brake_norm,
                            0.0,
                            1.0,
                        ),
                        confidence=gated_shadow.confidence,
                        source="hybrid_blend",
                        latency_ms=gated_shadow.latency_ms,
                        healthy=True,
                        health_reason="ok",
                    )
                    planner_decision = f"hybrid_blend:{blend_w:.2f}"
                else:
                    selected_out = baseline_out
                    planner_decision = f"hybrid_fallback:{gated_shadow.health_reason}"
            elif planner_mode == "primary":
                if gated_shadow.healthy and shadow_has_real_model:
                    selected_out = gated_shadow
                    planner_decision = f"primary_uniad:{gated_shadow.source}"
                else:
                    selected_out = baseline_out
                    fallback_reason = gated_shadow.health_reason
                    if not shadow_has_real_model:
                        fallback_reason = f"no_real_uniad:{gated_shadow.source}"
                    planner_decision = f"primary_fallback:{fallback_reason}"

            if planner_mode != "legacy" and shadow_state.lane_confidence >= args.lane_min_conf:
                selected_out.steer_norm = clamp(selected_out.steer_norm - 0.20 * shadow_state.lane_offset_norm, -1.0, 1.0)
                planner_decision = f"{planner_decision}:map_lane"

            selected_cmd = planner_output_to_command(selected_out)
            uniad_hazard = (
                shadow_state.stop_risk >= args.uniad_occupancy_stop_risk
                or shadow_state.occupancy_ttc_s <= args.uniad_min_ttc_s
            )
            hazard_stop = uniad_hazard
            if args.hazard_source == "yolo":
                hazard_stop = yolo_hazard
            elif args.hazard_source == "hybrid":
                hazard_stop = yolo_hazard or uniad_hazard
            must_stop_for_sign = stop_sm.update(stop_score=stop_score, speed_mps=ego_speed_for_infer, now_s=t0)
            cmd, reason = safety.apply(
                selected_cmd,
                min_depth_m=min_depth_m,
                must_stop_for_sign=must_stop_for_sign,
                yolo_hazard=hazard_stop,
                route_done=route_done,
            )

            steer_limit_scale = clamp(1.0 - 0.45 * clamp(ego_speed_for_infer / 5.5, 0.0, 1.0), 0.45, 1.0)
            dynamic_steer_max_deg = args.steer_max_deg * steer_limit_scale
            target_steer_deg = clamp(cmd.steer_norm, -1.0, 1.0) * dynamic_steer_max_deg
            steer_actuation_corr_deg = 0.0
            if steer_meas_source != "none" and args.steer_actuation_kp > 0.0:
                steer_err = target_steer_deg - steer_deg_meas
                if abs(steer_err) >= args.steer_actuation_deadband_deg:
                    steer_actuation_corr_deg = clamp(
                        args.steer_actuation_kp * steer_err,
                        -args.steer_actuation_max_corr_deg,
                        args.steer_actuation_max_corr_deg,
                    )
                    target_steer_deg = clamp(
                        target_steer_deg + steer_actuation_corr_deg,
                        -dynamic_steer_max_deg,
                        dynamic_steer_max_deg,
                    )
            steer_deg = steer_filter.update(target_steer_deg, speed_mps=ego_speed_for_infer, dt_s=loop_now_dt_s)
            cmd.steer_norm = clamp(steer_deg / max(1e-3, args.steer_max_deg), -1.0, 1.0)
            steer_norm_rate = (cmd.steer_norm - prev_steer_norm_cmd) / max(1e-3, loop_now_dt_s)
            prev_steer_norm_cmd = cmd.steer_norm
            speed_norm = clamp(cmd.speed_mps / max(args.max_speed_mps, 1e-6), 0.0, 1.0)
            gas = speed_norm * gas_cap if cmd.brake_norm < 0.5 else 0.0
            brake = BRAKE_POT_MAX * cmd.brake_norm
            go_stop = "STOP" if (cmd.brake_norm >= 0.5 or cmd.speed_mps <= 0.20 or reason != "ok") else "GO"
            go_stop_color = (40, 80, 255) if go_stop == "STOP" else (40, 220, 60)

            if pedals is not None:
                with hw_lock:
                    pedals.poll()
                    pedals.send(gas, brake)
                if pedals.faulted or pedals.estop_active:
                    print("[main] pedal link fault or E-stop; stopping.")
                    break
            if steering is not None:
                with hw_lock:
                    steering.command_deg(
                        steer_deg,
                        lx=cmd.steer_norm,
                        dlx_dt=steer_norm_rate,
                        dt_s=loop_now_dt_s,
                    )

            if need_vis and (lane_frame is not None or perception_frame is not None):
                vis_frame = lane_frame if lane_frame is not None else perception_frame
                assert vis_frame is not None
                vis = vis_frame.copy()
                cv2.putText(vis, f"wp={route.idx + 1}/{len(route.waypoints)}  d={goal_dist_m:5.1f}m", (16, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    f"heading_err={heading_error_deg:+5.1f}deg  depth[{depth_source}]={min_depth_m:4.1f}m",
                    (16, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if args.bev_inset and realsense_replay is not None and bev_frame is not None:
                    panel = realsense_replay.render_bev_panel(bev_frame, size=min(220, vis.shape[0] - 20))
                    if panel is not None:
                        ph, pw = panel.shape[:2]
                        x0 = max(0, vis.shape[1] - pw - 12)
                        y0 = 12
                        vis[y0 : y0 + ph, x0 : x0 + pw] = panel
                cv2.putText(vis, f"stop[{args.stop_sign_source}]={stop_score:.2f} (h={stop_score_heuristic:.2f},y={stop_score_yolo:.2f})  state={stop_sm.state}", (16, 84),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, f"lane[{lane_source_name}] cam={lane.offset_norm:+.2f}/{lane.confidence:.2f} map={shadow_state.lane_offset_norm:+.2f}/{shadow_state.lane_confidence:.2f}", (16, 112),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, f"lane_ctl={args.lane_controller} active={int(lane_active)} corr={lane_corr:+.2f} route_xt={route_crosstrack_m:+.2f}m", (16, 136),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 240, 200), 2, cv2.LINE_AA)
                cv2.putText(vis, f"planner={planner_mode}/{planner_decision}", (16, 164),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 200, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, f"uniad c={shadow_out.confidence:.2f} lat={shadow_out.latency_ms:.1f}ms stop_risk={shadow_state.stop_risk:.2f} ttc={shadow_state.occupancy_ttc_s:.1f}s", (16, 188),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, f"hazard src={args.hazard_source} yolo={int(yolo_hazard)} raw={int(yolo_hazard_raw)} score={yolo_hazard_score_max:.2f} uniad={int(uniad_hazard)} active={int(hazard_stop)}", (16, 212),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    f"cmd steer={steer_deg:+5.1f}deg tgt={target_steer_deg:+5.1f} meas[{steer_meas_source}]={steer_deg_meas:+5.1f} corr={steer_actuation_corr_deg:+4.1f}",
                    (16, 236),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(vis, f"gas={gas:.2f}  brake={brake:.2f}", (16, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, f"safety={reason}", (16, 288),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 120), 2, cv2.LINE_AA)
                draw_predicted_trajectory(
                    vis,
                    steer_norm=cmd.steer_norm,
                    speed_mps=cmd.speed_mps,
                    brake_norm=cmd.brake_norm,
                )
                cv2.putText(
                    vis,
                    go_stop,
                    (max(16, vis.shape[1] - 190), 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    go_stop_color,
                    3,
                    cv2.LINE_AA,
                )
                if lane.roi_y0 is not None:
                    y0_lane = lane.roi_y0
                    vh, vw = vis.shape[:2]
                    cv2.line(vis, (vw // 2, y0_lane), (vw // 2, vh - 1), (90, 90, 90), 2)
                    if lane.roi_poly:
                        poly_pts = np.array(lane.roi_poly, dtype=np.int32).reshape(-1, 2)
                        poly_pts[:, 1] += y0_lane
                        cv2.polylines(vis, [poly_pts], isClosed=True, color=(150, 100, 40), thickness=2)
                    if lane.left_x is not None:
                        cv2.line(vis, (lane.left_x, y0_lane), (lane.left_x, vh - 1), (255, 180, 40), 2)
                    if lane.right_x is not None:
                        cv2.line(vis, (lane.right_x, y0_lane), (lane.right_x, vh - 1), (255, 180, 40), 2)
                    if lane.lane_center_x is not None:
                        ccol = (20, 220, 20) if lane.valid else (60, 160, 220)
                        cv2.line(vis, (lane.lane_center_x, y0_lane), (lane.lane_center_x, vh - 1), ccol, 3)

                if object_dets and vis_frame is perception_frame:
                    vis = draw_yolo_on_color(vis, object_dets)
                elif vis_frame is perception_frame:
                    for d in primary_yolo_dets[:12]:
                        cv2.rectangle(vis, (d.x1, d.y1), (d.x2, d.y2), (80, 240, 80), 2)
                        cv2.putText(
                            vis,
                            f"id={d.cls_id} {d.conf:.2f}",
                            (max(0, d.x1), max(14, d.y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (80, 240, 80),
                            1,
                            cv2.LINE_AA,
                        )
                else:
                    cv2.putText(
                        vis,
                        f"displaying lane source={lane_source_name} (yolo source={perception_name})",
                        (16, 292),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (180, 220, 255),
                        2,
                        cv2.LINE_AA,
                    )
                if args.overlay_video_out is not None:
                    if overlay_writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        out_fps = max(1.0, args.overlay_video_fps)
                        h_vis, w_vis = vis.shape[:2]
                        overlay_writer = cv2.VideoWriter(str(args.overlay_video_out), fourcc, out_fps, (w_vis, h_vis))
                        if overlay_writer.isOpened():
                            print(f"[overlay] recording {w_vis}x{h_vis} @ {out_fps:.1f} fps")
                        else:
                            print("[overlay] failed to open writer; disabling overlay video output")
                            overlay_writer = None
                            args.overlay_video_out = None
                    if overlay_writer is not None:
                        overlay_writer.write(vis)
                        overlay_written += 1
                if args.show:
                    cv2.imshow("e2e_autonomy", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break

            if t0 - last_print > 1.0:
                last_print = t0
                print(
                    f"[loop] wp={route.idx + 1}/{len(route.waypoints)} "
                    f"d={goal_dist_m:5.1f}m err={heading_error_deg:+5.1f}deg "
                    f"depth={min_depth_m:4.1f}m stop[{args.stop_sign_source}]={stop_score:.2f}/{stop_sm.state} "
                    f"replay(t={0.0 if replay_rel_t is None else replay_rel_t:5.2f}s,ego_v={ego_speed_for_infer:3.2f},yr={signals.yaw_rate_rad_s:+.3f},k={signals.curvature_inv_m:+.3f},steer[{steer_meas_source}]={steer_deg_meas:+.1f}) "
                    f"lane(src={lane_source_name},off={lane.offset_norm:+.2f},c={lane.confidence:.2f}) "
                    f"lane_ctl({args.lane_controller},active={int(lane_active)},corr={lane_corr:+.2f},route_xt={route_crosstrack_m:+.2f}m) "
                    f"haz(src={args.hazard_source},yolo={int(yolo_hazard)},raw={int(yolo_hazard_raw)},score={yolo_hazard_score_max:.2f},uniad={int(uniad_hazard)},active={int(hazard_stop)}) "
                    f"planner(mode={planner_mode},decision={planner_decision},shadow={shadow_out.health_reason},"
                    f"c={shadow_out.confidence:.2f},lat={shadow_out.latency_ms:.1f}ms,stop_risk={shadow_state.stop_risk:.2f},ttc={shadow_state.occupancy_ttc_s:.1f}) "
                    f"cmd(v={cmd.speed_mps:3.1f}mps, steer={steer_deg:+5.1f}deg,tgt={target_steer_deg:+5.1f},corr={steer_actuation_corr_deg:+4.1f}, brake={cmd.brake_norm:.2f}) "
                    f"safety={reason}"
                )

            loop_elapsed_s = time.monotonic() - t0
            telemetry.log(
                {
                    "run_tag": args.run_tag,
                    "loop_ts_mono_s": t0,
                    "loop_ms": loop_elapsed_s * 1000.0,
                    "waypoint_index": route.idx,
                    "waypoint_total": len(route.waypoints),
                    "goal_distance_m": goal_dist_m,
                    "heading_error_deg": heading_error_deg,
                    "route_cross_track_m": route_crosstrack_m,
                    "route_seg_heading_deg": route_seg_heading_deg,
                    "route_done": route_done,
                    "replay_rel_t": replay_rel_t,
                    "gps_fix_quality": fix.fix_quality,
                    "gps_sats": fix.sats,
                    "ego_speed_mps": fix.speed_mps,
                    "ego_speed_mps_infer": ego_speed_for_infer,
                    "ego_yaw_rate_rad_s": signals.yaw_rate_rad_s,
                    "ego_curvature_inv_m": signals.curvature_inv_m,
                    "control_steer_deg_meas": steer_deg_meas,
                    "control_steer_source": steer_meas_source,
                    "control_gas_frac_meas": signals.gas_frac_meas,
                    "control_brake_frac_meas": signals.brake_frac_meas,
                    "lane_source": lane_source_name,
                    "lane_offset_norm": lane.offset_norm,
                    "lane_confidence": lane.confidence,
                    "lane_map_offset_norm": shadow_state.lane_offset_norm,
                    "lane_map_confidence": shadow_state.lane_confidence,
                    "lane_active": lane_active,
                    "lane_correction": lane_corr,
                    "stop_score": stop_score,
                    "stop_score_heuristic": stop_score_heuristic,
                    "stop_score_yolo": stop_score_yolo,
                    "stop_sign_source": args.stop_sign_source,
                    "stop_state": stop_sm.state,
                    "must_stop_for_sign": must_stop_for_sign,
                    "min_depth_m": min_depth_m,
                    "depth_source": depth_source,
                    "bev_corridor_min_m": (
                        bev_frame.corridor_min_depth_m() if bev_frame is not None else None
                    ),
                    "yolo_total_dets": yolo_total_dets,
                    "yolo_hazard": yolo_hazard,
                    "yolo_hazard_raw": yolo_hazard_raw,
                    "yolo_hazard_score": yolo_hazard_score_max,
                    "uniad_hazard": uniad_hazard,
                    "hazard_source": args.hazard_source,
                    "hazard_stop_active": hazard_stop,
                    "planner_mode": planner_mode,
                    "planner_decision": planner_decision,
                    "planner_selected_source": selected_out.source,
                    "planner_selected_confidence": selected_out.confidence,
                    "planner_shadow_source": shadow_out.source,
                    "planner_shadow_confidence": shadow_out.confidence,
                    "planner_shadow_healthy": shadow_out.healthy,
                    "planner_shadow_health_reason": shadow_out.health_reason,
                    "planner_shadow_latency_ms": shadow_out.latency_ms,
                    "planner_stop_risk": shadow_state.stop_risk,
                    "planner_ttc_s": shadow_state.occupancy_ttc_s,
                    "planner_track_confidence": shadow_state.track_confidence,
                    "planner_map_confidence": shadow_state.map_confidence,
                    "planner_motion_confidence": shadow_state.motion_confidence,
                    "planner_motion_occ_max": shadow_state.details.get("motion_occ_max", 0.0),
                    "planner_occupancy_confidence": shadow_state.occupancy_confidence,
                    "planner_turn_confidence": shadow_state.turn_confidence,
                    "cmd_speed_mps": cmd.speed_mps,
                    "cmd_steer_norm": cmd.steer_norm,
                    "cmd_steer_deg": steer_deg,
                    "cmd_steer_deg_target": target_steer_deg,
                    "cmd_steer_actuation_corr_deg": steer_actuation_corr_deg,
                    "cmd_steer_norm_rate": steer_norm_rate,
                    "cmd_steer_dynamic_max_deg": dynamic_steer_max_deg,
                    "cmd_brake_norm": cmd.brake_norm,
                    "cmd_gas_pot": gas,
                    "cmd_brake_pot": brake,
                    "safety_reason": reason,
                }
            )
            if telemetry.enabled and (time.monotonic() - last_flush) >= args.telemetry_flush_interval_s:
                telemetry.flush()
                last_flush = time.monotonic()

            if replay_gps is not None and replay_gps.done:
                print("[main] replay finished.")
                break

            sleep_s = loop_dt - loop_elapsed_s
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[main] interrupted.")
    finally:
        if keepalive is not None:
            keepalive.stop()
            keepalive.join(timeout=1.0)
        if pedals is not None:
            pedals.stop()
            pedals.close()
        if steering is not None:
            steering.stop()
        stereo.close()
        if realsense_replay is not None:
            realsense_replay.close()
        for feed in video_feeds.values():
            feed.close()
        if gps is not None:
            gps.close()
        if overlay_writer is not None:
            overlay_writer.release()
            print(f"[overlay] wrote {overlay_written} frames to {args.overlay_video_out}")
        telemetry.close()
        cv2.destroyAllWindows()
        print("[main] done.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
