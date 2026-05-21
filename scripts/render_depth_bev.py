#!/usr/bin/env python3
"""Render RealSense depth → metric BEV video with optional YOLO predictions."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from depth_bev import (
    BevGridSpec,
    DepthBevSplat,
    PredDetection,
    draw_predictions_on_bev,
    draw_yolo_on_color,
    enrich_detections,
)
from golfcart_data import is_caddy_session, list_caddy_sessions, resolve_caddy_session
from realsense_depth import RealSenseDepthStream

SOURCE_FPS = 30.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, default=None, help="Caddy-Training-Data-* directory.")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all frames.")
    ap.add_argument("--stride", type=int, default=3, help="Depth pixel subsample stride.")
    ap.add_argument("--frame-step", type=int, default=0, help="Process every Nth depth frame (0 = from --hz).")
    ap.add_argument("--hz", type=float, default=8.0, help="Target rate 5–10: sets frame-step and output fps.")
    ap.add_argument("--fps", type=float, default=0.0, help="Output fps (0 = use --hz).")
    ap.add_argument("--bev-size", type=int, default=400)
    ap.add_argument("--range-fwd-m", type=float, default=25.0)
    ap.add_argument("--range-side-m", type=float, default=12.0)
    ap.add_argument("--out", type=Path, default=None, help="Output mp4 path.")
    ap.add_argument("--no-color", action="store_true", help="Skip RGB panel.")
    ap.add_argument("--progress-every", type=int, default=250, help="Log progress every N frames.")
    ap.add_argument("--yolo", type=Path, default=None, help="YOLO weights (.pt or .onnx).")
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--yolo-iou", type=float, default=0.45)
    ap.add_argument("--yolo-imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu", help="YOLO device: cpu, mps, 0, ...")
    return ap.parse_args()


def finalize_h264(tmp_path: Path, out_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_path)],
        capture_output=True,
        check=False,
    )
    tmp_path.unlink(missing_ok=True)


def run_yolo(model: YOLO, frame_bgr: np.ndarray, conf: float, iou: float, imgsz: int) -> list[PredDetection]:
    result = model.predict(frame_bgr, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []
    names = result.names or {}
    dets: list[PredDetection] = []
    for box, c, cls_id in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
        result.boxes.cls.cpu().numpy(),
    ):
        x1, y1, x2, y2 = [int(v) for v in box]
        cid = int(cls_id)
        dets.append(
            PredDetection(
                cls_id=cid,
                conf=float(c),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                name=str(names.get(cid, cid)),
            )
        )
    return dets


def main() -> int:
    args = parse_args()
    session = resolve_caddy_session(args.session)
    if not is_caddy_session(session):
        print(f"Not a Caddy RealSense session: {session}", file=sys.stderr)
        print("Available:", [str(p) for p in list_caddy_sessions()], file=sys.stderr)
        return 1

    hz = max(5.0, min(10.0, args.hz))
    out_fps = args.fps if args.fps > 0 else hz
    frame_step = args.frame_step if args.frame_step > 0 else max(1, int(round(SOURCE_FPS / hz)))

    stream = RealSenseDepthStream(session)
    spec = BevGridSpec(
        range_fwd_m=args.range_fwd_m,
        range_side_m=args.range_side_m,
        bev_size=args.bev_size,
    )
    splat = DepthBevSplat.from_realsense_meta(stream.meta, spec=spec)

    yolo_model = None
    if args.yolo is not None:
        yolo_path = args.yolo.expanduser().resolve()
        if not yolo_path.is_file():
            print(f"YOLO model not found: {yolo_path}", file=sys.stderr)
            return 1
        print(f"[yolo] loading {yolo_path} on {args.device}")
        yolo_model = YOLO(str(yolo_path))

    color_path = session / "realsense_color_noaudio.mp4"
    cap = None
    if not args.no_color and color_path.is_file():
        cap = cv2.VideoCapture(str(color_path))
        if not cap.isOpened():
            cap = None

    out_path = args.out or (Path(__file__).resolve().parent.parent / "artifacts/inference/depth_bev_pred_8hz.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")

    n_total = len(stream)
    n_proc = n_total if args.max_frames <= 0 else min(args.max_frames, n_total)
    indices = list(range(0, n_proc, frame_step))

    print(f"Session: {session.name}")
    print(f"Output: {out_path}")
    print(f"Rate: {hz:.1f} Hz  frame_step={frame_step}  out_fps={out_fps:.1f}  frames={len(indices)}/{n_total}")
    print(f"YOLO: {'on' if yolo_model else 'off'}")

    writer: cv2.VideoWriter | None = None
    color_cursor = 0
    out_h, out_w = 480, 640 + 640 + args.bev_size
    blank_color = np.zeros((out_h, 640, 3), dtype=np.uint8)
    t0 = time.time()
    rendered = 0
    det_frames = 0
    total_dets = 0

    def _fit_panel(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    for k, idx in enumerate(indices):
        depth_m = stream.depth_meters(idx)
        bev = splat.splat(depth_m, stride=args.stride)
        bev_img = splat.render(bev)
        depth_vis = splat.render_depth_overlay(depth_m, max_m=14.0)

        min_d = bev.corridor_min_depth_m()
        label = f"t={idx / SOURCE_FPS:.1f}s  corridor={min_d:.1f}m"
        cv2.putText(depth_vis, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        color = blank_color.copy()
        if cap is not None:
            while color_cursor <= idx:
                ok, frame = cap.read()
                if not ok:
                    break
                color = frame
                color_cursor += 1

        if yolo_model is not None and color is not None:
            raw = run_yolo(yolo_model, color, args.yolo_conf, args.yolo_iou, args.yolo_imgsz)
            preds = enrich_detections(raw, depth_m, splat)
            if preds:
                det_frames += 1
                total_dets += len(preds)
            color = draw_yolo_on_color(color, preds)
            bev_img = draw_predictions_on_bev(bev_img, preds, spec)

        row = cv2.hconcat([
            _fit_panel(color, out_h, 640),
            _fit_panel(depth_vis, out_h, 640),
            _fit_panel(bev_img, out_h, args.bev_size),
        ])

        if writer is None:
            writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
            if not writer.isOpened():
                print(f"Failed to open video writer: {tmp_path}", file=sys.stderr)
                return 1
        writer.write(row)
        rendered += 1

        if args.progress_every > 0 and (k + 1) % args.progress_every == 0:
            elapsed = time.time() - t0
            fps_proc = (k + 1) / max(elapsed, 1e-3)
            eta = (len(indices) - k - 1) / max(fps_proc, 1e-3)
            print(f"  {k + 1}/{len(indices)}  {fps_proc:.1f} fps  ETA {eta / 60:.1f} min  dets={total_dets}")

    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()

    if rendered == 0:
        print("No frames rendered.", file=sys.stderr)
        return 1

    print(f"Encoding H.264 ({rendered} frames)...")
    finalize_h264(tmp_path, out_path)

    meta_out = {
        "session": str(session),
        "frames_rendered": rendered,
        "fps": out_fps,
        "hz": hz,
        "frame_step": frame_step,
        "duration_s": rendered / out_fps,
        "yolo": str(args.yolo) if args.yolo else None,
        "det_frames_with_objects": det_frames,
        "total_predictions": total_dets,
        "bev_spec": {
            "range_fwd_m": spec.range_fwd_m,
            "range_side_m": spec.range_side_m,
            "bev_size": spec.bev_size,
        },
    }
    (out_path.parent / (out_path.stem + "_meta.json")).write_text(json.dumps(meta_out, indent=2))
    print(
        f"Done. {rendered} frames, {det_frames} with detections ({total_dets} boxes) "
        f"in {(time.time() - t0) / 60:.1f} min → {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
