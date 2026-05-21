#!/usr/bin/env python3
"""
UniAD full-stack runtime adapter.

Implements a planning-oriented interface inspired by UniAD:
track/map/motion/occupancy/planning are parsed from model outputs and fused into
an occupancy-aware final ego command.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2

from autonomy_interfaces import PlannerInput, PlannerOutput

try:
    import onnxruntime as ort  # type: ignore
except Exception:  # pragma: no cover - onnxruntime is optional at runtime.
    ort = None


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass(slots=True)
class UniADRuntimeConfig:
    onnx_path: Path | None
    max_speed_mps: float
    min_confidence: float
    stale_timeout_s: float
    max_latency_ms: float
    enable_jetson_optimizations: bool
    prefer_fp16: bool
    warmup_runs: int
    trt_cache_dir: Path
    input_width: int = 512
    input_height: int = 320
    camera_count: int = 4
    horizon_steps: int = 8
    occupancy_cell_m: float = 0.4
    occupancy_stop_risk: float = 0.70
    occupancy_emergency_risk: float = 0.86
    min_ttc_s: float = 2.0
    motion_occupancy_radius_m: float = 0.9
    motion_occupancy_risk: float = 0.74


@dataclass(slots=True)
class UniADFullStackState:
    planner: PlannerOutput
    stop_risk: float
    occupancy_ttc_s: float
    lane_offset_norm: float
    lane_confidence: float
    turn_confidence: float
    occupancy_confidence: float
    motion_confidence: float
    track_confidence: float
    map_confidence: float
    details: dict[str, float | str]


class UniADShadowPlanner:
    """
    Lightweight adapter for UniAD-like planner outputs.

    If model loading fails, the planner remains available in heuristic mode so
    the rest of the runtime keeps functioning.
    """

    def __init__(self, config: UniADRuntimeConfig):
        self.config = config
        self._session = None
        self._input_name = "input"
        self._session_inputs: list[object] = []
        self._session_outputs: list[object] = []
        self._last_output: PlannerOutput | None = None
        self._last_state: UniADFullStackState | None = None
        self._last_success_ts = 0.0

        if config.onnx_path is None:
            print("[uniad] shadow planner disabled (no --uniad-onnx).")
            return
        if ort is None:
            print("[uniad] onnxruntime unavailable; shadow planner fallback only.")
            return
        self._load_session()
        self._warmup()

    @property
    def enabled(self) -> bool:
        return self._session is not None

    def _provider_chain(self) -> list[object]:
        providers: list[object] = []
        if self.config.enable_jetson_optimizations:
            self.config.trt_cache_dir.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": bool(self.config.prefer_fp16),
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(self.config.trt_cache_dir),
                    },
                )
            )
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        providers.append("CPUExecutionProvider")
        return providers

    def _load_session(self) -> None:
        assert ort is not None
        assert self.config.onnx_path is not None
        print(f"[uniad] loading ONNX planner: {self.config.onnx_path}")
        options = ort.SessionOptions()
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._session = ort.InferenceSession(
                str(self.config.onnx_path),
                sess_options=options,
                providers=self._provider_chain(),
            )
            self._session_inputs = list(self._session.get_inputs())
            self._session_outputs = list(self._session.get_outputs())
            self._input_name = self._session_inputs[0].name
            provider_names = ", ".join(self._session.get_providers())
            print(f"[uniad] providers={provider_names}")
        except Exception as exc:
            print(f"[uniad] failed to initialize runtime: {exc!r}")
            self._session = None

    def _warmup(self) -> None:
        if self._session is None:
            return
        dummy = np.zeros((1, 15), dtype=np.float16 if self.config.prefer_fp16 else np.float32)
        for _ in range(max(0, self.config.warmup_runs)):
            try:
                feeds = {}
                for spec in self._session_inputs:
                    name = str(spec.name)
                    shape = [d if isinstance(d, int) and d > 0 else 1 for d in spec.shape]
                    if len(shape) == 2:
                        feeds[name] = self._vector_to_shape(dummy, shape[1], dummy.dtype)
                    else:
                        feeds[name] = np.zeros(shape, dtype=dummy.dtype)
                self._session.run(None, feeds)
            except Exception:
                break

    def _feature_vector(self, sample: PlannerInput) -> np.ndarray:
        command_hint = _clamp(sample.heading_error_deg / 45.0, -1.0, 1.0)
        values = np.array(
            [
                sample.heading_error_deg,
                sample.goal_distance_m,
                sample.ego_speed_mps,
                sample.stop_sign_score,
                sample.min_depth_m,
                sample.lane_offset_norm,
                sample.lane_confidence,
                sample.yaw_rate_rad_s,
                sample.curvature_inv_m,
                sample.steer_deg_meas,
                sample.gas_frac_meas,
                sample.brake_frac_meas,
                float(sample.fix_quality),
                float(sample.satellites),
                command_hint,
            ],
            dtype=np.float32,
        ).reshape(1, -1)
        if self.config.prefer_fp16:
            return values.astype(np.float16)
        return values

    @staticmethod
    def _vector_to_shape(values: np.ndarray, width: int, dtype: np.dtype) -> np.ndarray:
        vec = np.asarray(values, dtype=dtype).reshape(1, -1)
        width = max(1, int(width))
        if vec.shape[1] == width:
            return vec
        out = np.zeros((1, width), dtype=dtype)
        copy_w = min(width, vec.shape[1])
        out[:, :copy_w] = vec[:, :copy_w]
        return out

    @staticmethod
    def _command_hint(heading_error_deg: float) -> np.ndarray:
        # [left, straight, right]
        if heading_error_deg <= -10.0:
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        if heading_error_deg >= 10.0:
            return np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
        return np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

    def _prepare_camera_tensor(self, camera_frames: dict[str, np.ndarray] | None) -> np.ndarray:
        names = ("front_narrow", "front_wide", "left", "right")
        slots: list[np.ndarray] = []
        for name in names:
            frame = camera_frames.get(name) if camera_frames is not None else None
            if frame is None and camera_frames is not None and "perception" in camera_frames:
                frame = camera_frames["perception"]
            if frame is None:
                img = np.zeros((self.config.input_height, self.config.input_width, 3), dtype=np.uint8)
            else:
                img = cv2.resize(frame, (self.config.input_width, self.config.input_height), interpolation=cv2.INTER_LINEAR)
            img = img.astype(np.float32) / 255.0
            img = img.transpose(2, 0, 1)  # CHW
            slots.append(img)
        tensor = np.stack(slots, axis=0)[None, ...]  # [1, cams, C, H, W]
        if self.config.prefer_fp16:
            return tensor.astype(np.float16)
        return tensor.astype(np.float32)

    def _build_feeds(self, sample: PlannerInput, camera_frames: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
        assert self._session is not None
        features = self._feature_vector(sample)
        command = self._command_hint(sample.heading_error_deg)
        images = self._prepare_camera_tensor(camera_frames)

        feeds: dict[str, np.ndarray] = {}
        for spec in self._session_inputs:
            name = str(spec.name)
            lname = name.lower()
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in spec.shape]
            if any(k in lname for k in ("img", "image", "camera", "rgb")):
                value = images
                if len(shape) == 4:
                    value = images[:, 0, :, :, :]
                feeds[name] = value
            elif any(k in lname for k in ("can", "ego", "state", "feature")):
                dtype = np.float16 if self.config.prefer_fp16 else np.float32
                if len(shape) == 2:
                    feeds[name] = self._vector_to_shape(features, shape[1], dtype)
                else:
                    feeds[name] = np.zeros(shape, dtype=dtype)
            elif any(k in lname for k in ("cmd", "command", "nav", "desire")):
                feeds[name] = command.astype(np.float16 if self.config.prefer_fp16 else np.float32)
            else:
                dtype = np.float16 if self.config.prefer_fp16 else np.float32
                feeds[name] = np.zeros(shape, dtype=dtype)
        return feeds

    @staticmethod
    def _select_tensor(outputs: dict[str, np.ndarray], keys: tuple[str, ...]) -> np.ndarray | None:
        for name, tensor in outputs.items():
            lname = name.lower()
            if any(key in lname for key in keys):
                return np.asarray(tensor)
        return None

    @staticmethod
    def _tensor_confidence(tensor: np.ndarray | None) -> float:
        if tensor is None:
            return 0.0
        arr = np.asarray(tensor)
        if arr.size == 0:
            return 0.0
        finite = np.isfinite(arr)
        if not np.any(finite):
            return 0.0
        valid_ratio = float(np.mean(finite))
        mag = float(np.mean(np.abs(arr[finite])))
        return _clamp(0.45 * valid_ratio + 0.55 * (1.0 - math.exp(-mag)), 0.0, 1.0)

    def _default_waypoints(self, sample: PlannerInput) -> np.ndarray:
        steps = max(4, self.config.horizon_steps)
        heading = math.radians(_clamp(sample.heading_error_deg, -45.0, 45.0))
        out = np.zeros((steps, 2), dtype=np.float32)
        for i in range(steps):
            fwd = (i + 1) * 1.2
            lat = math.tan(heading) * fwd
            out[i, 0] = lat
            out[i, 1] = fwd
        return out

    def _parse_waypoints(self, tensor: np.ndarray | None, sample: PlannerInput) -> np.ndarray:
        if tensor is None:
            return self._default_waypoints(sample)
        arr = np.asarray(tensor).squeeze()
        if arr.ndim == 3 and arr.shape[-1] == 2:
            return arr[0].astype(np.float32)
        if arr.ndim == 2 and arr.shape[-1] == 2:
            return arr.astype(np.float32)
        flat = arr.reshape(-1)
        if flat.size >= 6:
            pairs = flat[: (flat.size // 2) * 2].reshape(-1, 2)
            steps = min(max(4, self.config.horizon_steps), pairs.shape[0])
            return pairs[:steps].astype(np.float32)
        return self._default_waypoints(sample)

    def _normalize_occupancy(self, tensor: np.ndarray | None) -> np.ndarray | None:
        if tensor is None:
            return None
        arr = np.asarray(tensor).astype(np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            return None
        if np.nanmax(arr) > 1.0 or np.nanmin(arr) < 0.0:
            arr = 1.0 / (1.0 + np.exp(-arr))
        return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    def _motion_to_occupancy(
        self,
        tensor: np.ndarray | None,
        occ_shape: tuple[int, int, int] | None,
    ) -> np.ndarray | None:
        if tensor is None:
            return None
        arr = np.asarray(tensor, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.size == 0:
            return None
        if arr.ndim == 4 and arr.shape[-1] == 2:
            arr = arr[0]
        elif arr.ndim == 3 and arr.shape[-1] == 2:
            pass
        elif arr.ndim == 2 and arr.shape[-1] == 2:
            arr = arr[None, ...]
        else:
            flat = arr.reshape(-1)
            if flat.size < 2:
                return None
            pair_count = flat.size // 2
            steps = min(max(1, self.config.horizon_steps), pair_count)
            arr = flat[: steps * 2].reshape(1, steps, 2)

        if occ_shape is None:
            horizon = max(self.config.horizon_steps, arr.shape[1])
            occ_shape = (horizon, 80, 80)
        horizon, h, w = occ_shape
        out = np.zeros((horizon, h, w), dtype=np.float32)
        cx = w // 2
        cy = h - 1
        cell = max(1e-3, self.config.occupancy_cell_m)
        radius_px = max(1, int(round(self.config.motion_occupancy_radius_m / cell)))
        for agent in arr:
            if agent.ndim != 2 or agent.shape[1] != 2:
                continue
            for step, pt in enumerate(agent[:horizon]):
                if not np.all(np.isfinite(pt)):
                    continue
                lat_m = float(pt[0])
                fwd_m = float(pt[1])
                if fwd_m <= 0.0:
                    continue
                gx = int(round(cx + lat_m / cell))
                gy = int(round(cy - fwd_m / cell))
                if gx < 0 or gx >= w or gy < 0 or gy >= h:
                    continue
                risk = _clamp(self.config.motion_occupancy_risk - 0.04 * step, 0.2, 1.0)
                cv2.circle(out[step], (gx, gy), radius_px, float(risk), -1, cv2.LINE_AA)
        return out if np.any(out > 0.0) else None

    def _combine_occupancy_with_motion(
        self,
        occ: np.ndarray | None,
        motion_tensor: np.ndarray | None,
    ) -> tuple[np.ndarray | None, float]:
        motion_occ = self._motion_to_occupancy(motion_tensor, None if occ is None else occ.shape)
        motion_max = 0.0 if motion_occ is None else float(np.max(motion_occ))
        if occ is None:
            return motion_occ, motion_max
        if motion_occ is None:
            return occ, motion_max
        return np.maximum(occ, motion_occ), motion_max

    def _occupancy_cost(self, traj_xy: np.ndarray, occ: np.ndarray) -> float:
        horizon, h, w = occ.shape
        cx = w // 2
        cy = h - 1
        cell = max(1e-3, self.config.occupancy_cell_m)
        total = 0.0
        for i, pt in enumerate(traj_xy):
            t = min(i, horizon - 1)
            gx = int(round(cx + pt[0] / cell))
            gy = int(round(cy - pt[1] / cell))
            if gx < 0 or gx >= w or gy < 0 or gy >= h:
                total += 1.0
                continue
            risk = float(occ[t, gy, gx])
            total += risk
        return total / max(1, traj_xy.shape[0])

    def _refine_trajectory_with_occupancy(self, base: np.ndarray, occ: np.ndarray | None) -> tuple[np.ndarray, float]:
        if occ is None or base.size == 0:
            return base, 0.0
        best = base
        best_cost = float("inf")
        best_occ = float("inf")
        lateral_offsets = (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0)
        speed_scales = (0.8, 1.0, 1.2)
        lam_coord = 1.0
        lam_obs = 2.4
        for dlat in lateral_offsets:
            for scale in speed_scales:
                cand = base.copy()
                cand[:, 0] += dlat
                cand[:, 1] *= scale
                coord_cost = float(np.mean(np.linalg.norm(cand - base, axis=1)))
                occ_cost = self._occupancy_cost(cand, occ)
                total = lam_coord * coord_cost + lam_obs * occ_cost
                if total < best_cost:
                    best_cost = total
                    best_occ = occ_cost
                    best = cand
        return best, float(best_occ)

    def _occupancy_stop_metrics(self, occ: np.ndarray | None) -> tuple[float, float]:
        if occ is None:
            return 0.0, 99.0
        t, h, w = occ.shape
        cx = w // 2
        near_x = max(2, int(1.2 / self.config.occupancy_cell_m))
        near_y = max(2, int(5.0 / self.config.occupancy_cell_m))
        y0 = max(0, h - near_y)
        x0 = max(0, cx - near_x)
        x1 = min(w, cx + near_x + 1)
        max_risk = 0.0
        first_hit = None
        for i in range(t):
            roi = occ[i, y0:h, x0:x1]
            risk = float(np.max(roi)) if roi.size else 0.0
            max_risk = max(max_risk, risk)
            if first_hit is None and risk >= self.config.occupancy_stop_risk:
                first_hit = i
        ttc = 99.0 if first_hit is None else (first_hit + 1) * 0.5
        return _clamp(max_risk, 0.0, 1.0), ttc

    def _map_lane_signal(self, map_tensor: np.ndarray | None) -> tuple[float, float]:
        if map_tensor is None:
            return 0.0, 0.0
        arr = np.asarray(map_tensor).squeeze()
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            return 0.0, 0.0
        h, w = arr.shape
        if h < 4 or w < 8:
            return 0.0, 0.0
        row = arr[int(0.80 * h), :]
        if np.all(~np.isfinite(row)):
            return 0.0, 0.0
        probs = np.nan_to_num(row.astype(np.float32), nan=0.0)
        if np.max(probs) > 1.0 or np.min(probs) < 0.0:
            probs = 1.0 / (1.0 + np.exp(-probs))
        total = float(np.sum(probs))
        if total <= 1e-4:
            return 0.0, 0.0
        xs = np.arange(w, dtype=np.float32)
        center = float(np.sum(xs * probs) / total)
        offset = _clamp((center - (0.5 * (w - 1))) / max(1.0, 0.5 * (w - 1)), -1.0, 1.0)
        conf = _clamp(float(np.max(probs)), 0.0, 1.0)
        return offset, conf

    def _trajectory_to_control(
        self,
        traj_xy: np.ndarray,
        sample: PlannerInput,
        stop_risk: float,
        ttc_s: float,
    ) -> tuple[float, float, float, float]:
        if traj_xy.shape[0] < 2:
            steer, speed, brake, conf = self._heuristic_predict(sample)
            return steer, speed, brake, conf
        look_idx = min(3, traj_xy.shape[0] - 1)
        look = traj_xy[look_idx]
        heading = math.atan2(float(look[0]), max(0.2, float(look[1])))
        steer_norm = _clamp(heading / 0.55, -1.0, 1.0)

        curve_penalty = 1.0 - 0.58 * abs(steer_norm)
        risk_penalty = _clamp(1.0 - stop_risk, 0.05, 1.0)
        speed = self.config.max_speed_mps * _clamp(curve_penalty, 0.20, 1.0) * risk_penalty
        brake = 0.0
        if sample.route_done:
            speed = 0.0
            brake = 1.0
        elif stop_risk >= self.config.occupancy_emergency_risk or ttc_s <= self.config.min_ttc_s:
            speed = 0.0
            brake = 1.0
        elif stop_risk >= self.config.occupancy_stop_risk:
            brake = _clamp((stop_risk - self.config.occupancy_stop_risk) / 0.3, 0.0, 1.0)
            speed *= 0.35

        conf = _clamp(0.70 + 0.25 * (1.0 - abs(steer_norm)) - 0.25 * stop_risk, 0.0, 1.0)
        return steer_norm, speed, brake, conf

    def _heuristic_predict(self, sample: PlannerInput) -> tuple[float, float, float, float]:
        steer_prior = _clamp(sample.steer_deg_meas / 45.0, -1.0, 1.0)
        steer = _clamp(sample.heading_error_deg / 35.0 - 0.42 * sample.lane_offset_norm + 0.15 * steer_prior, -1.0, 1.0)
        lane_factor = 1.0 - 0.4 * abs(sample.lane_offset_norm)
        yaw_penalty = 1.0 - _clamp(abs(sample.yaw_rate_rad_s) / 0.8, 0.0, 0.6)
        speed = self.config.max_speed_mps * _clamp(lane_factor * yaw_penalty, 0.35, 1.0)
        if sample.gas_frac_meas > 0.05:
            speed = max(speed, self.config.max_speed_mps * _clamp(sample.gas_frac_meas, 0.0, 1.0))
        if sample.min_depth_m < 4.0:
            speed *= _clamp(sample.min_depth_m / 4.0, 0.0, 1.0)
        brake = 1.0 if sample.min_depth_m < 1.8 or sample.route_done else _clamp(sample.brake_frac_meas, 0.0, 1.0)
        conf = 0.45 + 0.35 * _clamp(sample.lane_confidence, 0.0, 1.0)
        if sample.fix_quality <= 0:
            conf *= 0.7
        return steer, speed, brake, _clamp(conf, 0.0, 1.0)

    def _parse_output(self, raw: np.ndarray) -> tuple[float, float, float, float]:
        flat = np.asarray(raw).reshape(-1)
        if flat.size < 3:
            raise ValueError("UniAD planner output needs at least 3 values")
        steer = _clamp(float(flat[0]), -1.0, 1.0)
        speed_norm = _clamp(float(flat[1]), 0.0, 1.0)
        brake = _clamp(float(flat[2]), 0.0, 1.0)
        confidence = _clamp(float(flat[3]), 0.0, 1.0) if flat.size >= 4 else 0.5
        return steer, speed_norm * self.config.max_speed_mps, brake, confidence

    @property
    def last_state(self) -> UniADFullStackState | None:
        return self._last_state

    def infer_fullstack(
        self,
        sample: PlannerInput,
        camera_frames: dict[str, np.ndarray] | None = None,
    ) -> UniADFullStackState:
        started = time.monotonic()
        steer = speed = brake = 0.0
        confidence = 0.0
        source = "uniad_fullstack_heuristic"
        healthy = False
        reason = "model_disabled"
        stop_risk = 0.0
        ttc_s = 99.0
        lane_offset = sample.lane_offset_norm
        lane_conf = sample.lane_confidence
        turn_conf = _clamp(abs(sample.heading_error_deg) / 35.0, 0.0, 1.0)
        occ_conf = 0.0
        motion_conf = 0.0
        track_conf = 0.0
        map_conf = 0.0
        details: dict[str, float | str] = {"planner_mode": "heuristic"}

        try:
            if self._session is None:
                steer, speed, brake, confidence = self._heuristic_predict(sample)
                source = "uniad_fallback"
                healthy = confidence >= self.config.min_confidence
                reason = "heuristic_fallback"
            else:
                feeds = self._build_feeds(sample, camera_frames)
                raw_outputs = self._session.run(None, feeds)
                names = [str(spec.name) for spec in self._session_outputs]
                out_map = {name: np.asarray(val) for name, val in zip(names, raw_outputs)}

                plan_tensor = self._select_tensor(out_map, ("plan", "waypoint", "trajectory", "ego_traj", "traj"))
                occ_tensor = self._select_tensor(out_map, ("occ", "occupancy"))
                motion_tensor = self._select_tensor(out_map, ("motion", "agent_traj", "future"))
                track_tensor = self._select_tensor(out_map, ("track", "det", "bbox"))
                map_tensor = self._select_tensor(out_map, ("map", "lane", "drivable"))
                conf_tensor = self._select_tensor(out_map, ("conf", "confidence", "score"))

                base_traj = self._parse_waypoints(plan_tensor, sample)
                occ_grid = self._normalize_occupancy(occ_tensor)
                occ_grid, motion_occ_max = self._combine_occupancy_with_motion(occ_grid, motion_tensor)
                refined_traj, occ_path_cost = self._refine_trajectory_with_occupancy(base_traj, occ_grid)
                stop_risk, ttc_s = self._occupancy_stop_metrics(occ_grid)

                lane_off_map, lane_conf_map = self._map_lane_signal(map_tensor)
                if lane_conf_map > lane_conf:
                    lane_offset = lane_off_map
                    lane_conf = lane_conf_map

                steer, speed, brake, traj_conf = self._trajectory_to_control(refined_traj, sample, stop_risk, ttc_s)
                parsed_conf = self._tensor_confidence(plan_tensor)
                extra_conf = float(np.asarray(conf_tensor).reshape(-1)[0]) if conf_tensor is not None else 0.0
                confidence = _clamp(max(traj_conf, parsed_conf, extra_conf), 0.0, 1.0)
                source = "uniad_onnx"
                healthy = confidence >= self.config.min_confidence
                reason = "ok" if healthy else "low_confidence"
                self._last_success_ts = time.monotonic()
                occ_conf = self._tensor_confidence(occ_grid)
                motion_conf = self._tensor_confidence(motion_tensor)
                track_conf = self._tensor_confidence(track_tensor)
                map_conf = max(self._tensor_confidence(map_tensor), lane_conf_map)
                turn_conf = _clamp(max(turn_conf, abs(steer)), 0.0, 1.0)
                details = {
                    "plan_tensor_rank": float(0 if plan_tensor is None else np.asarray(plan_tensor).ndim),
                    "occ_path_cost": float(occ_path_cost),
                    "motion_occ_max": float(motion_occ_max),
                    "waypoint_count": float(refined_traj.shape[0]),
                }
        except Exception as exc:
            steer, speed, brake, confidence = self._heuristic_predict(sample)
            source = "uniad_exception_fallback"
            healthy = False
            reason = f"inference_error:{type(exc).__name__}"

        latency_ms = (time.monotonic() - started) * 1000.0
        if latency_ms > self.config.max_latency_ms:
            healthy = False
            reason = "latency_budget_exceeded"

        now = time.monotonic()
        if self._last_success_ts > 0.0 and (now - self._last_success_ts) > self.config.stale_timeout_s:
            healthy = False
            reason = "stale_output"

        planner = PlannerOutput(
            steer_norm=_clamp(steer, -1.0, 1.0),
            speed_mps=max(0.0, speed),
            brake_norm=_clamp(brake, 0.0, 1.0),
            confidence=_clamp(confidence, 0.0, 1.0),
            source=source,
            latency_ms=latency_ms,
            healthy=healthy,
            health_reason=reason,
        )
        self._last_output = planner
        state = UniADFullStackState(
            planner=planner,
            stop_risk=_clamp(stop_risk, 0.0, 1.0),
            occupancy_ttc_s=max(0.0, ttc_s),
            lane_offset_norm=_clamp(lane_offset, -1.0, 1.0),
            lane_confidence=_clamp(lane_conf, 0.0, 1.0),
            turn_confidence=_clamp(turn_conf, 0.0, 1.0),
            occupancy_confidence=_clamp(occ_conf, 0.0, 1.0),
            motion_confidence=_clamp(motion_conf, 0.0, 1.0),
            track_confidence=_clamp(track_conf, 0.0, 1.0),
            map_confidence=_clamp(map_conf, 0.0, 1.0),
            details=details,
        )
        self._last_state = state
        return state

    def infer(
        self,
        sample: PlannerInput,
        camera_frames: dict[str, np.ndarray] | None = None,
    ) -> PlannerOutput:
        return self.infer_fullstack(sample=sample, camera_frames=camera_frames).planner

    def health_gate(self, shadow: PlannerOutput, baseline: PlannerOutput) -> PlannerOutput:
        """
        Keep primary command deterministic when planner health is degraded.
        """
        sane_numbers = (
            math.isfinite(shadow.steer_norm)
            and math.isfinite(shadow.speed_mps)
            and math.isfinite(shadow.brake_norm)
        )
        if not sane_numbers:
            return PlannerOutput(
                steer_norm=baseline.steer_norm,
                speed_mps=baseline.speed_mps,
                brake_norm=baseline.brake_norm,
                confidence=0.0,
                source=f"{baseline.source}:nan_guard",
                latency_ms=shadow.latency_ms,
                healthy=False,
                health_reason="nan_guard",
            )
        if not shadow.healthy:
            return PlannerOutput(
                steer_norm=baseline.steer_norm,
                speed_mps=baseline.speed_mps,
                brake_norm=baseline.brake_norm,
                confidence=shadow.confidence,
                source=f"{baseline.source}:fallback",
                latency_ms=shadow.latency_ms,
                healthy=False,
                health_reason=shadow.health_reason,
            )
        return shadow

