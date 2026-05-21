#!/usr/bin/env python3
"""
Run pretrained YOLO on 4 synchronized camera videos and emit one fused
prediction per timestep.

Outputs:
  - fused_predictions.jsonl (one row per frame, across all 4 feeds)
  - fused_view.mp4 (2x2 annotated camera grid with fused decision banner)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from golfcart_data import replay_videos, resolve_data_root


def parse_args() -> argparse.Namespace:
    videos = replay_videos()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Golf-cart dataset directory (default: drive-download, then golfcart-drive, then latest Caddy session).",
    )
    ap.add_argument("--front-wide", type=Path, default=videos.get("front_wide"))
    ap.add_argument("--front-narrow", type=Path, default=videos.get("front_narrow"))
    ap.add_argument("--left", type=Path, default=videos.get("cross_left"))
    ap.add_argument("--right", type=Path, default=videos.get("cross_right"))
    ap.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO model path/name.")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-frames", type=int, default=600, help="0 = all frames.")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--lane-source", choices=("front_wide", "front_narrow"), default="front_narrow")
    ap.add_argument("--stop-min-conf", type=float, default=0.35, help="Minimum YOLO confidence for stop sign.")
    ap.add_argument(
        "--stop-min-area-ratio",
        type=float,
        default=0.008,
        help="Stop sign must occupy at least this frame area ratio to be considered near.",
    )
    ap.add_argument(
        "--stop-center-band",
        type=float,
        default=0.34,
        help="Horizontal center band ratio for stop sign gating (0..1).",
    )
    ap.add_argument(
        "--stop-trigger-frames",
        type=int,
        default=4,
        help="Consecutive near-stop frames required to trigger STOP.",
    )
    ap.add_argument(
        "--stop-hold-frames",
        type=int,
        default=28,
        help="Frames to hold STOP once triggered.",
    )
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--output-dir", type=Path, default=root / "artifacts" / "yolo_pretrained_fused")
    args = ap.parse_args()
    if args.data_root is not None:
        v = replay_videos(args.data_root)
        args.front_wide = v["front_wide"]
        args.front_narrow = v["front_narrow"]
        args.left = v["cross_left"]
        args.right = v["cross_right"]
    return args


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    return cap


def draw_banner(img, text: str, color=(40, 180, 40)) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 42), (16, 16, 16), -1)
    cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def make_grid(frames: list) -> any:
    if len(frames) != 4:
        raise ValueError("expected 4 frames")
    # Normalize all tiles to same size.
    heights = [f.shape[0] for f in frames]
    widths = [f.shape[1] for f in frames]
    h = min(heights)
    w = min(widths)
    tiles = [cv2.resize(f, (w, h)) for f in frames]
    row1 = cv2.hconcat([tiles[0], tiles[1]])
    row2 = cv2.hconcat([tiles[2], tiles[3]])
    return cv2.vconcat([row1, row2])


@dataclass
class LaneSignal:
    offset_norm: float
    confidence: float
    valid: bool


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class LaneEstimator:
    """Road-ROI lane estimator with temporal smoothing."""

    def __init__(self, smooth_alpha: float = 0.25):
        self.smooth_alpha = clamp(smooth_alpha, 0.05, 1.0)
        self.prev_center_x: float | None = None
        self.prev_lane_width: float | None = None
        self.missing_frames = 0
        self.max_hold_frames = 10

    @staticmethod
    def _weighted_mean(pairs: list[tuple[float, float]]) -> float:
        if not pairs:
            raise ValueError("empty pairs")
        total_w = sum(w for _, w in pairs)
        if total_w <= 1e-6:
            return float(np.mean([x for x, _ in pairs]))
        return sum(x * w for x, w in pairs) / total_w

    def infer(self, frame_bgr: np.ndarray | None) -> tuple[LaneSignal, dict | None]:
        if frame_bgr is None:
            return LaneSignal(0.0, 0.0, False), None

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
                decay_conf = max(0.16, 0.34 - 0.02 * self.missing_frames)
                overlay = {
                    "y0": y0,
                    "roi_poly": poly.tolist(),
                    "lane_center_x": int(round(self.prev_center_x)),
                    "left_x": None,
                    "right_x": None,
                }
                offset = clamp((self.prev_center_x - (rw / 2.0)) / (rw / 2.0), -1.0, 1.0)
                return LaneSignal(offset_norm=offset, confidence=decay_conf, valid=True), overlay
            return LaneSignal(0.0, 0.0, False), {"y0": y0, "roi_poly": poly.tolist()}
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

        if lane_center_x is None:
            if self.prev_center_x is None:
                return LaneSignal(0.0, 0.0, False), {"y0": y0, "roi_poly": poly.tolist()}
            lane_center_x = self.prev_center_x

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
        valid = conf >= 0.22

        overlay = {
            "y0": y0,
            "roi_poly": poly.tolist(),
            "lane_center_x": int(round(smoothed_center)),
            "left_x": None if left_x is None else int(round(left_x)),
            "right_x": None if right_x is None else int(round(right_x)),
        }
        return LaneSignal(offset_norm=offset, confidence=conf, valid=valid), overlay


def draw_lane_overlay(frame_bgr: np.ndarray, overlay: dict | None, lane: LaneSignal) -> None:
    h, w = frame_bgr.shape[:2]
    y0 = int(h * 0.5) if overlay is None else int(overlay["y0"])
    cv2.line(frame_bgr, (w // 2, y0), (w // 2, h - 1), (90, 90, 90), 2)
    if overlay is not None and "roi_poly" in overlay:
        poly = np.array(overlay["roi_poly"], dtype=np.int32).reshape(-1, 2)
        poly[:, 1] += y0
        cv2.polylines(frame_bgr, [poly], isClosed=True, color=(140, 90, 30), thickness=2)
    if overlay is not None and lane.valid:
        x = int(overlay["lane_center_x"])
        cv2.line(frame_bgr, (x, y0), (x, h - 1), (20, 220, 20), 3)
        if overlay.get("left_x") is not None:
            lx = int(overlay["left_x"])
            cv2.line(frame_bgr, (lx, y0), (lx, h - 1), (255, 180, 40), 2)
        if overlay.get("right_x") is not None:
            rx = int(overlay["right_x"])
            cv2.line(frame_bgr, (rx, y0), (rx, h - 1), (255, 180, 40), 2)
        text = f"lane offset={lane.offset_norm:+.2f} conf={lane.confidence:.2f}"
        cv2.putText(frame_bgr, text, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 220, 20), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame_bgr, "lane: no reliable fit", (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 240), 2, cv2.LINE_AA)


class StopSignLogic:
    """
    Trigger STOP only for near stop signs (not far-away detections).
    Near-ness proxy: bbox area + center gating + confidence + temporal persistence.
    """

    def __init__(
        self,
        min_conf: float,
        min_area_ratio: float,
        center_band_ratio: float,
        trigger_frames: int,
        hold_frames: int,
    ):
        self.min_conf = min_conf
        self.min_area_ratio = min_area_ratio
        self.center_band_ratio = clamp(center_band_ratio, 0.1, 1.0)
        self.trigger_frames = max(1, trigger_frames)
        self.hold_frames = max(1, hold_frames)
        self.near_seen_streak = 0
        self.stop_hold_left = 0

    def update(self, front_dets: list[dict], frame_shape: tuple[int, int, int]) -> tuple[bool, str, dict]:
        h, w = frame_shape[:2]
        half_band = 0.5 * self.center_band_ratio
        cx0 = (0.5 - half_band) * w
        cx1 = (0.5 + half_band) * w

        near_match = None
        for d in front_dets:
            if d["class"] != "stop sign":
                continue
            conf = float(d["conf"])
            x1, y1, x2, y2 = d["xyxy"]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / max(1.0, w * h)
            cx = 0.5 * (x1 + x2)
            if conf >= self.min_conf and area_ratio >= self.min_area_ratio and cx0 <= cx <= cx1:
                near_match = {"conf": conf, "area_ratio": area_ratio, "cx": cx}
                break

        if self.stop_hold_left > 0:
            self.stop_hold_left -= 1
            meta = {"mode": "hold", "near_streak": self.near_seen_streak, "hold_left": self.stop_hold_left}
            return True, "stop_sign_near_hold", meta

        if near_match is not None:
            self.near_seen_streak += 1
        else:
            self.near_seen_streak = max(0, self.near_seen_streak - 1)

        if self.near_seen_streak >= self.trigger_frames:
            self.near_seen_streak = 0
            self.stop_hold_left = self.hold_frames
            meta = {"mode": "trigger", "match": near_match, "hold_left": self.stop_hold_left}
            return True, "stop_sign_near_trigger", meta

        meta = {"mode": "search", "match": near_match, "near_streak": self.near_seen_streak, "hold_left": self.stop_hold_left}
        return False, "stop_sign_far_or_absent", meta


def classify_decision(
    per_cam_dets: dict[str, list[dict]],
    must_stop_for_sign: bool,
    stop_reason: str,
    lane_signal: LaneSignal,
) -> tuple[str, str]:
    """Single fused prediction for all four feeds at one timestep."""
    vulnerable_conf = 0.0
    vehicle_conf = 0.0

    for cam, dets in per_cam_dets.items():
        for d in dets:
            name = d["class"]
            conf = d["conf"]
            if name in ("person", "bicycle", "motorcycle"):
                vulnerable_conf = max(vulnerable_conf, conf)
            if name in ("car", "bus", "truck"):
                vehicle_conf = max(vehicle_conf, conf)

    if must_stop_for_sign:
        return "STOP", stop_reason
    if vulnerable_conf >= 0.35:
        return "SLOW", "vulnerable_road_user"
    if vehicle_conf >= 0.45:
        return "SLOW", "vehicle_nearby"
    if not lane_signal.valid or lane_signal.confidence < 0.15:
        return "SLOW", "lane_uncertain"
    return "GO", "clear"


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "fused_predictions.jsonl"
    out_video = args.output_dir / "fused_view.mp4"

    caps = {
        "front_wide": open_video(args.front_wide),
        "front_narrow": open_video(args.front_narrow),
        "left": open_video(args.left),
        "right": open_video(args.right),
    }
    fps_vals = [caps[k].get(cv2.CAP_PROP_FPS) for k in caps]
    fps = min([x for x in fps_vals if x and x > 0] or [20.0])

    model = YOLO(args.model)
    stop_logic = StopSignLogic(
        min_conf=args.stop_min_conf,
        min_area_ratio=args.stop_min_area_ratio,
        center_band_ratio=args.stop_center_band,
        trigger_frames=args.stop_trigger_frames,
        hold_frames=args.stop_hold_frames,
    )
    lane_estimator = LaneEstimator()
    print(f"[model] using pretrained model: {args.model}")
    print(f"[out] jsonl={out_jsonl}")
    print(f"[out] video={out_video}")

    writer = None
    frame_idx = 0
    t0 = time.time()
    with out_jsonl.open("w") as jf:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
            frames = {}
            for name, cap in caps.items():
                ok, frame = cap.read()
                if not ok or frame is None:
                    frames = {}
                    break
                frames[name] = frame
            if not frames:
                break

            per_cam_dets: dict[str, list[dict]] = {}
            annotated = {}
            global_counts: Counter[str] = Counter()
            for name, frame in frames.items():
                result = model.predict(
                    source=frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=args.device,
                    verbose=False,
                )[0]
                dets = []
                if result.boxes is not None and len(result.boxes):
                    xyxy = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    clss = result.boxes.cls.cpu().numpy()
                    names = result.names
                    for box, conf, cls_id in zip(xyxy, confs, clss):
                        cls_name = str(names[int(cls_id)])
                        det = {
                            "class": cls_name,
                            "conf": float(conf),
                            "xyxy": [float(v) for v in box],
                        }
                        dets.append(det)
                        global_counts[cls_name] += 1
                per_cam_dets[name] = dets
                annotated[name] = result.plot()

            lane_signal, lane_overlay = lane_estimator.infer(frames.get(args.lane_source))
            if args.lane_source in annotated:
                draw_lane_overlay(annotated[args.lane_source], lane_overlay, lane_signal)

            front_stop_dets = per_cam_dets.get("front_wide", []) + per_cam_dets.get("front_narrow", [])
            must_stop_for_sign, stop_reason, stop_meta = stop_logic.update(
                front_dets=front_stop_dets,
                frame_shape=frames["front_wide"].shape,
            )
            decision, reason = classify_decision(
                per_cam_dets=per_cam_dets,
                must_stop_for_sign=must_stop_for_sign,
                stop_reason=stop_reason,
                lane_signal=lane_signal,
            )
            row = {
                "frame_idx": frame_idx,
                "prediction": decision,
                "reason": reason,
                "counts": dict(global_counts),
                "lane": {
                    "source": args.lane_source,
                    "offset_norm": lane_signal.offset_norm,
                    "confidence": lane_signal.confidence,
                    "valid": lane_signal.valid,
                },
                "stop_logic": {
                    "must_stop": must_stop_for_sign,
                    "reason": stop_reason,
                    "meta": stop_meta,
                },
                "cameras": per_cam_dets,
            }
            jf.write(json.dumps(row) + "\n")

            grid = make_grid(
                [
                    annotated["front_wide"],
                    annotated["front_narrow"],
                    annotated["left"],
                    annotated["right"],
                ]
            )
            banner_color = (40, 180, 40) if decision == "GO" else (20, 170, 230) if decision == "SLOW" else (40, 40, 240)
            draw_banner(
                grid,
                (
                    f"FUSED: {decision}  reason={reason}  frame={frame_idx}  "
                    f"lane={lane_signal.offset_norm:+.2f}/{lane_signal.confidence:.2f}"
                ),
                color=banner_color,
            )
            if writer is None:
                h, w = grid.shape[:2]
                writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(grid)

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"[progress] frame={frame_idx}")

    for cap in caps.values():
        cap.release()
    if writer is not None:
        writer.release()

    elapsed = time.time() - t0
    print(f"[done] frames={frame_idx} elapsed={elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
