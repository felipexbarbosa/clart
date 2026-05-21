#!/usr/bin/env python3
"""YOLO object detection with bounding boxes and accurate metric distance.

Distance: RealSense depth at bbox foot (12th-percentile patch) → ego forward range
via calibrated unprojection. Color/depth frames are timestamp-synced on Caddy replay.

Usage:
  # Full Caddy session (headless, entire recording)
  uv run python scripts/object_detect_view.py --auto-caddy --headless \\
    --out artifacts/object_detect_full.mp4

  # Live USB camera
  uv run python scripts/object_detect_view.py --cam 0 --model yolo11n.pt
"""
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
    DepthBevSplat,
    draw_yolo_on_color,
    enrich_detections_metric,
    infer_yolo_detections,
)
from golfcart_data import is_caddy_session, resolve_caddy_session
from realsense_depth import RealSenseDepthStream

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CALIB = PROJECT_ROOT.parent / "drive-by-segmentation" / "camera_calibration.json"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--cam", type=int, default=None, help="OpenCV camera index (e.g. 0).")
    src.add_argument("--video", type=Path, default=None, help="Video file path.")
    src.add_argument("--auto-caddy", action="store_true", help="Replay latest Caddy RealSense session.")
    ap.add_argument("--session", type=Path, default=None, help="Caddy-Training-Data-* directory.")
    ap.add_argument("--model", type=Path, default=Path("yolo11n.pt"), help="YOLO .pt or .onnx weights.")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB, help="Monocular fallback calibration JSON.")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no-depth", action="store_true", help="Skip depth sensor; use calib only.")
    ap.add_argument("--headless", action="store_true", help="No GUI; required for long batch renders.")
    ap.add_argument("--out", type=Path, default=None, help="Output mp4 path.")
    ap.add_argument("--fps", type=float, default=0.0, help="Output fps (0 = match depth/color source).")
    ap.add_argument("--frame-step", type=int, default=1, help="Process every Nth depth frame.")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all frames.")
    ap.add_argument("--progress-every", type=int, default=300, help="Log progress every N frames.")
    return ap.parse_args()


def load_calib(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text())


def finalize_h264(tmp_path: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(tmp_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_path),
        ],
        capture_output=True,
        check=False,
    )
    tmp_path.unlink(missing_ok=True)


def run_caddy_batch(
    args: argparse.Namespace,
    model: YOLO,
    calib: dict | None,
) -> int:
    session = resolve_caddy_session(args.session)
    if not is_caddy_session(session):
        raise SystemExit(f"Not a Caddy RealSense session: {session}")

    stream = RealSenseDepthStream(session)
    splat = DepthBevSplat.from_realsense_meta(stream.meta)
    color_path = session / "realsense_color_noaudio.mp4"
    if not color_path.is_file():
        raise SystemExit(f"Missing color video: {color_path}")

    cap = cv2.VideoCapture(str(color_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {color_path}")

    source_fps = float(stream.fps) if stream.fps > 0 else 30.0
    out_fps = args.fps if args.fps > 0 else source_fps
    frame_step = max(1, args.frame_step)
    n_total = len(stream)
    n_proc = n_total if args.max_frames <= 0 else min(args.max_frames, n_total)
    indices = list(range(0, n_proc, frame_step))

    out_path = args.out or (PROJECT_ROOT / "artifacts" / "object_detect_full.mp4")
    out_path = out_path.expanduser().resolve()
    tmp_path = out_path.with_suffix(".tmp.mp4")

    def log(msg: str) -> None:
        print(msg, flush=True)

    log(f"[batch] session={session.name}")
    log(f"[batch] depth frames={n_total}  processing={len(indices)}  step={frame_step}  fps={out_fps:.1f}")
    log(f"[batch] output={out_path}")

    writer: cv2.VideoWriter | None = None
    color_cursor = 0
    t0 = time.time()
    rendered = 0
    total_dets = 0

    try:
        for k, depth_idx in enumerate(indices):
            depth_m = stream.depth_meters(depth_idx)
            rel_t = float(stream.timestamps[depth_idx]["rel_t"])

            color = None
            while color_cursor <= depth_idx:
                ok, frame = cap.read()
                if not ok:
                    break
                color = frame
                color_cursor += 1

            if color is None:
                print(f"[batch] color stream ended at depth idx {depth_idx}", file=sys.stderr)
                break

            dets = infer_yolo_detections(
                model, color, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
            )
            dets = enrich_detections_metric(
                dets, depth_m=depth_m, splat=splat, calib=calib, image_shape=color.shape[:2],
            )
            total_dets += len(dets)
            vis = draw_yolo_on_color(color, dets)
            cv2.putText(
                vis,
                f"t={rel_t:6.1f}s  n={len(dets)}  idx={depth_idx}",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(
                    str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h),
                )
                if not writer.isOpened():
                    raise SystemExit(f"Failed to open writer: {tmp_path}")
            writer.write(vis)
            rendered += 1

            if args.progress_every > 0 and (k + 1) % args.progress_every == 0:
                elapsed = time.time() - t0
                fps_proc = (k + 1) / max(elapsed, 1e-3)
                eta_s = (len(indices) - k - 1) / max(fps_proc, 1e-3)
                log(
                    f"[batch] {k + 1}/{len(indices)}  t={rel_t:.0f}s  "
                    f"{fps_proc:.2f} fps  ETA {eta_s / 60:.1f} min  dets={total_dets}"
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed = time.time() - t0
    log(f"[batch] rendered {rendered} frames in {elapsed / 60:.1f} min  total_dets={total_dets}")
    if rendered == 0:
        return 1
    log(f"[batch] encoding {out_path}")
    finalize_h264(tmp_path, out_path)
    log(f"[done] {out_path}")
    return 0


def run_live_loop(
    args: argparse.Namespace,
    model: YOLO,
    calib: dict | None,
    cap: cv2.VideoCapture,
    rs_stream: RealSenseDepthStream | None,
    splat: DepthBevSplat | None,
) -> int:
    writer: cv2.VideoWriter | None = None
    window = "Objects (q=quit)"
    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    frame_idx = 0
    t_prev = time.time()
    fps_ema = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            depth_m: np.ndarray | None = None
            if rs_stream is not None:
                rel_t = frame_idx / max(1.0, float(rs_stream.fps))
                depth_idx = rs_stream.nearest_index(rel_t)
                depth_m = rs_stream.depth_meters(depth_idx)

            dets = infer_yolo_detections(
                model, frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
            )
            dets = enrich_detections_metric(
                dets,
                depth_m=depth_m,
                splat=splat,
                calib=calib,
                image_shape=frame.shape[:2],
            )
            vis = draw_yolo_on_color(frame, dets)

            now = time.time()
            inst_fps = 1.0 / max(1e-6, now - t_prev)
            fps_ema = 0.9 * fps_ema + 0.1 * inst_fps
            t_prev = now
            cv2.putText(
                vis, f"{fps_ema:.1f} fps  objects={len(dets)}",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
            )

            if writer is None and args.out is not None:
                h, w = vis.shape[:2]
                out_fps = args.fps if args.fps > 0 else 30.0
                writer = cv2.VideoWriter(
                    str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h),
                )
            if writer is not None:
                writer.write(vis)

            if not args.headless:
                cv2.imshow(window, vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            frame_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print("[done]")
    return 0


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    print(f"[yolo] loading {model_path}")
    model = YOLO(str(model_path))
    calib = load_calib(args.calib.expanduser().resolve() if args.calib else None)

    if args.auto_caddy or args.session is not None:
        if args.headless or args.out is not None:
            return run_caddy_batch(args, model, calib)
        session = resolve_caddy_session(args.session)
        color_path = session / "realsense_color_noaudio.mp4"
        cap = cv2.VideoCapture(str(color_path))
        rs_stream = None if args.no_depth else RealSenseDepthStream(session)
        splat = None if rs_stream is None else DepthBevSplat.from_realsense_meta(rs_stream.meta)
        return run_live_loop(args, model, calib, cap, rs_stream, splat)

    if args.video is not None:
        cap = cv2.VideoCapture(str(args.video.expanduser().resolve()))
        return run_live_loop(args, model, calib, cap, None, None)

    cam_idx = 0 if args.cam is None else args.cam
    cap = cv2.VideoCapture(cam_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return run_live_loop(args, model, calib, cap, None, None)


if __name__ == "__main__":
    sys.exit(main())
