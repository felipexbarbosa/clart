#!/usr/bin/env python3
"""Caddy session: depth BEV + map route + planned trajectory + ego motion forecast.

Reuses drive-by-segmentation path planners (lane-aware centerline on road mask).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SEG_DIR = REPO_ROOT / "drive-by-segmentation"
if str(SEG_DIR) not in sys.path:
    sys.path.insert(0, str(SEG_DIR))

from path_planning import (  # noqa: E402
    get_ego_from_gps,
    lane_aware_centerline_path,
    localize_on_map_route,
    map_route_to_bev,
)
import render_trajectories as rt  # noqa: E402

from autonomy_interfaces import PlannerInput  # noqa: E402
from caddy_gps import (  # noqa: E402
    build_map_route_from_gps,
    ego_state_at_time,
    load_caddy_gps_jsonl,
    load_ego_jsonl,
)
from depth_bev import BevGridSpec, DepthBevSplat  # noqa: E402
from golfcart_data import is_caddy_session, resolve_caddy_session  # noqa: E402
from realsense_depth import RealSenseDepthStream  # noqa: E402
from replay_cameras import SyncedMultiCamReplay, build_four_camera_mosaic  # noqa: E402
from uniad_shadow import UniADShadowPlanner, UniADRuntimeConfig  # noqa: E402

SOURCE_FPS = 30.0
# ego.jsonl yaw_rate_rad_s (+Z in alpamayo / iPhone-derived frame) is opposite the
# ENU/GPS convention used for map route and BEV (+left = positive lateral).
CADDY_YAW_RATE_SIGN = -1.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, default=None)
    ap.add_argument("--hz", type=float, default=8.0, help="Output rate 5–10 Hz.")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--progress-every", type=int, default=250)
    ap.add_argument("--uniad-onnx", type=Path, default=None, help="Optional UniAD ONNX (uses 4-cam tensor).")
    ap.add_argument("--cam-panel-w", type=int, default=640, help="2×2 camera mosaic width.")
    ap.add_argument("--cam-panel-h", type=int, default=480, help="2×2 camera mosaic height.")
    return ap.parse_args()


def finalize_h264(tmp_path: Path, out_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_path)],
        capture_output=True,
        check=False,
    )
    tmp_path.unlink(missing_ok=True)


def depth_road_mask(bev_frame, bev_size: int) -> np.ndarray:
    """Free-space ahead from depth splat (proxy for drivable road)."""
    fwd_ok = (bev_frame.nearest_fwd_m > 0.4) & (bev_frame.nearest_fwd_m < 24.0)
    not_obstacle = ~bev_frame.obstacle_mask
    road = fwd_ok & not_obstacle
    road[bev_size - 6 : bev_size, bev_size // 2 - 8 : bev_size // 2 + 8] = True
    return road


def predict_ego_motion_bev(
    speed_mps: float,
    yaw_rate_rad_s: float,
    ego_yaw: float,
    ego_x: float,
    ego_y: float,
    bev_size: int,
    range_fwd: float,
    range_side: float,
    horizon_steps: int = 8,
    dt_s: float = 0.35,
) -> np.ndarray:
    """Bicycle rollout in ego-local, converted to BEV pixels (Nx2)."""
    heading = 0.0
    fwd, left = 0.0, 0.0
    world_pts: list[tuple[float, float]] = []
    c0, s0 = math.cos(ego_yaw), math.sin(ego_yaw)
    for _ in range(horizon_steps):
        heading += yaw_rate_rad_s * dt_s
        fwd += speed_mps * dt_s * math.cos(heading)
        left += speed_mps * dt_s * math.sin(heading)
        wx = ego_x + fwd * c0 - left * s0
        wy = ego_y + fwd * s0 + left * c0
        world_pts.append((wx, wy))
    if not world_pts:
        return np.zeros((0, 2), dtype=np.int32)
    wx = np.array([p[0] for p in world_pts])
    wy = np.array([p[1] for p in world_pts])
    bx, by = rt.world_to_bev_batch(wx, wy, ego_x, ego_y, ego_yaw, bev_size, range_fwd, range_side)
    return np.stack([bx, by], axis=1).astype(np.int32)


def draw_motion_rollout(bev_img: np.ndarray, motion_bev: np.ndarray) -> None:
    if motion_bev is None or len(motion_bev) < 2:
        return
    for i in range(len(motion_bev) - 1):
        p0 = tuple(motion_bev[i])
        p1 = tuple(motion_bev[i + 1])
        alpha = int(80 + 140 * (i + 1) / len(motion_bev))
        color = (0, alpha, 255)
        cv2.line(bev_img, p0, p1, color, 2, cv2.LINE_AA)
    cv2.putText(bev_img, "Motion forecast", (8, bev_img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1, cv2.LINE_AA)


def draw_planner_waypoints(bev_img: np.ndarray, waypoints_local: np.ndarray, spec: BevGridSpec) -> None:
    """UniAD / heuristic planner waypoints in ego-local (lat, fwd) → BEV."""
    if waypoints_local is None or len(waypoints_local) < 2:
        return
    # waypoints: col0=lat, col1=fwd
    left = waypoints_local[:, 0]
    fwd = waypoints_local[:, 1]
    bx, by = spec.local_to_bev(fwd, left)
    pts = np.column_stack([bx, by]).astype(np.int32)
    rt.draw_trajectory(bev_img, pts, (40, 220, 40), 2, "Plan")


def heading_error_to_route(map_route: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float) -> tuple[float, float]:
    idx, dist = localize_on_map_route(map_route, ego_x, ego_y)
    if idx + 1 >= len(map_route):
        return 0.0, dist
    dx = map_route[idx + 1, 0] - map_route[idx, 0]
    dy = map_route[idx + 1, 1] - map_route[idx, 1]
    route_heading = math.atan2(dy, dx)
    err = math.degrees(route_heading - ego_yaw)
    while err > 180:
        err -= 360
    while err < -180:
        err += 360
    goal = float(np.linalg.norm(map_route[-1] - np.array([ego_x, ego_y])))
    return err, goal


def main() -> int:
    args = parse_args()
    session = resolve_caddy_session(args.session)
    if not is_caddy_session(session):
        print(f"Not a Caddy session: {session}", file=sys.stderr)
        return 1

    hz = max(5.0, min(10.0, args.hz))
    frame_step = max(1, int(round(SOURCE_FPS / hz)))
    out_fps = hz

    gps_path = session / "gps.jsonl"
    ego_path = session / "ego.jsonl"
    gps_route, _ref_lat, _ref_lon = load_caddy_gps_jsonl(gps_path)
    map_route = build_map_route_from_gps(gps_route, spacing_m=4.0)
    egos = load_ego_jsonl(ego_path) if ego_path.is_file() else []

    stream = RealSenseDepthStream(session)
    spec = BevGridSpec(range_fwd_m=25.0, range_side_m=12.0, bev_size=400)
    splat = DepthBevSplat.from_realsense_meta(stream.meta, spec=spec)

    rt.BEV_SIZE = spec.bev_size
    rt.RANGE_FWD = spec.range_fwd_m
    rt.RANGE_SIDE = spec.range_side_m

    planner = UniADShadowPlanner(
        UniADRuntimeConfig(
            onnx_path=args.uniad_onnx,
            max_speed_mps=4.0,
            min_confidence=0.5,
            stale_timeout_s=0.5,
            max_latency_ms=80,
            enable_jetson_optimizations=False,
            prefer_fp16=False,
            warmup_runs=0,
            trt_cache_dir=Path("/tmp"),
        )
    )

    cam_replay = SyncedMultiCamReplay(session)
    print(f"Cameras: {', '.join(cam_replay.camera_keys) or 'none'}")
    if not cam_replay.camera_keys:
        print("Warning: no replay videos found; camera panel will be blank.", file=sys.stderr)
    out_path = args.out or (Path(__file__).resolve().parent.parent / "artifacts/inference/caddy_route_motion_8hz.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")

    n_total = len(stream)
    n_proc = n_total if args.max_frames <= 0 else min(args.max_frames, n_total)
    indices = list(range(0, n_proc, frame_step))

    print(f"Session: {session.name}")
    print(f"GPS route pts: {len(map_route)}  output: {out_path}")
    print(f"Rate: {hz} Hz  frames: {len(indices)}")

    writer = None
    cam_w, cam_h = args.cam_panel_w, args.cam_panel_h
    bev_panel = spec.bev_size
    out_h, out_w = cam_h, cam_w + bev_panel
    t0 = time.time()

    for k, idx in enumerate(indices):
        rel_t = idx / SOURCE_FPS
        depth_m = stream.depth_meters(idx)
        bev_frame = splat.splat(depth_m, stride=args.stride)
        road_mask = depth_road_mask(bev_frame, spec.bev_size)

        ego_x, ego_y, ego_yaw, ego_speed_gps = get_ego_from_gps(gps_route, rel_t)
        speed_mps, _yaw_rad, yaw_rate = ego_state_at_time(egos, rel_t)
        yaw_rate *= CADDY_YAW_RATE_SIGN
        if speed_mps <= 0.01:
            speed_mps = ego_speed_gps

        mr_bx, mr_by = map_route_to_bev(
            map_route, ego_x, ego_y, ego_yaw, spec.bev_size, spec.range_fwd_m, spec.range_side_m
        )
        lane_traj, lane_local = lane_aware_centerline_path(
            road_mask,
            bev_size=spec.bev_size,
            range_fwd=spec.range_fwd_m,
            range_side=spec.range_side_m,
            road_mask=road_mask,
            gps_bx=mr_bx,
            gps_by=mr_by,
            road_width_ft=20.0,
        )

        bev_vis = splat.render(bev_frame)
        rt.draw_map_route(bev_vis, map_route, ego_x, ego_y, ego_yaw)
        rt.draw_trajectory(bev_vis, lane_traj, (0, 255, 255), 3, "Predicted path")

        motion_bev = predict_ego_motion_bev(
            speed_mps, yaw_rate, ego_yaw, ego_x, ego_y,
            spec.bev_size, spec.range_fwd_m, spec.range_side_m,
        )
        draw_motion_rollout(bev_vis, motion_bev)

        heading_err, goal_m = heading_error_to_route(map_route, ego_x, ego_y, ego_yaw)
        pin = PlannerInput(
            heading_error_deg=heading_err,
            goal_distance_m=goal_m,
            ego_speed_mps=speed_mps,
            stop_sign_score=0.0,
            min_depth_m=bev_frame.corridor_min_depth_m(),
            lane_offset_norm=0.0,
            lane_confidence=0.0,
            yaw_rate_rad_s=yaw_rate,
            curvature_inv_m=0.0,
            steer_deg_meas=0.0,
            gas_frac_meas=0.0,
            brake_frac_meas=0.0,
            fix_quality=1,
            satellites=12,
            route_done=False,
            dt_s=1.0 / hz,
        )
        camera_frames = cam_replay.read_at_index(idx)
        planner.infer_fullstack(pin, camera_frames=camera_frames or None)
        wps = planner._default_waypoints(pin)
        draw_planner_waypoints(bev_vis, wps, spec)

        cam_mosaic = build_four_camera_mosaic(camera_frames, cam_w, cam_h)
        cv2.putText(
            cam_mosaic,
            f"t={rel_t:.1f}s  v={speed_mps:.1f}m/s  cams={len(camera_frames)}/4",
            (8, cam_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 255, 200),
            1,
            cv2.LINE_AA,
        )

        row = cv2.hconcat([cam_mosaic, cv2.resize(bev_vis, (bev_panel, cam_h))])
        if writer is None:
            writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
        writer.write(row)

        if args.progress_every > 0 and (k + 1) % args.progress_every == 0:
            elapsed = time.time() - t0
            print(f"  {k + 1}/{len(indices)}  {((k+1)/elapsed):.1f} fps  ETA {(len(indices)-k-1)/max((k+1)/elapsed,1e-3)/60:.1f} min")

    cam_replay.close()
    if writer:
        writer.release()
    print("Encoding H.264...")
    finalize_h264(tmp_path, out_path)
    print(f"Done → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
