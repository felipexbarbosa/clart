"""GPS / map-route helpers for Caddy training sessions (gps.jsonl)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def gps_to_local(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)
    x = dlon * 6371000 * math.cos(math.radians(ref_lat))
    y = dlat * 6371000
    return x, y


def load_caddy_gps_jsonl(path: Path) -> tuple[np.ndarray, float, float]:
    """Return ``gps_route`` Nx3 (rel_t, x_m, y_m) and reference lat/lon."""
    pts: list[tuple[float, float, float]] = []
    ref_lat: float | None = None
    ref_lon: float | None = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("_schema", "").startswith("caddy."):
                continue
            lat = row.get("lat_deg", row.get("lat"))
            lon = row.get("lon_deg", row.get("lon"))
            rel_t = row.get("rel_t")
            if lat is None or lon is None or rel_t is None:
                continue
            if ref_lat is None:
                ref_lat = float(lat)
                ref_lon = float(lon)
            x, y = gps_to_local(float(lat), float(lon), ref_lat, ref_lon)
            pts.append((float(rel_t), x, y))
    if ref_lat is None or len(pts) < 2:
        raise ValueError(f"insufficient GPS rows in {path}")
    arr = np.array(pts, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 0])]
    return arr, ref_lat, ref_lon


def build_map_route_from_gps(gps_route: np.ndarray, spacing_m: float = 4.0) -> np.ndarray:
    """Subsample driven GPS path into a map-style route (Nx2 world XY)."""
    xy = gps_route[:, 1:3]
    if len(xy) < 2:
        return xy.copy()
    out = [xy[0]]
    acc = 0.0
    for i in range(1, len(xy)):
        d = float(np.linalg.norm(xy[i] - xy[i - 1]))
        acc += d
        if acc >= spacing_m:
            out.append(xy[i])
            acc = 0.0
    if len(out) == 0 or not np.allclose(out[-1], xy[-1]):
        out.append(xy[-1])
    return np.array(out, dtype=np.float64)


def load_ego_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("_schema", "").startswith("caddy."):
                continue
            if "rel_t" in row:
                rows.append(row)
    rows.sort(key=lambda r: float(r["rel_t"]))
    return rows


def ego_state_at_time(egos: list[dict], t: float) -> tuple[float, float, float]:
    """Interpolate speed_mps and yaw_rate_rad_s at ``rel_t``."""
    if not egos:
        return 0.0, 0.0, 0.0
    if t <= float(egos[0]["rel_t"]):
        e = egos[0]
        return float(e.get("speed_mps", 0)), float(e.get("yaw_rad", 0)), float(e.get("yaw_rate_rad_s", 0))
    if t >= float(egos[-1]["rel_t"]):
        e = egos[-1]
        return float(e.get("speed_mps", 0)), float(e.get("yaw_rad", 0)), float(e.get("yaw_rate_rad_s", 0))
    for i in range(len(egos) - 1):
        e0, e1 = egos[i], egos[i + 1]
        t0, t1 = float(e0["rel_t"]), float(e1["rel_t"])
        if t0 <= t <= t1:
            a = (t - t0) / max(t1 - t0, 1e-6)
            speed = (1 - a) * float(e0.get("speed_mps", 0)) + a * float(e1.get("speed_mps", 0))
            yaw = (1 - a) * float(e0.get("yaw_rad", 0)) + a * float(e1.get("yaw_rad", 0))
            yaw_rate = (1 - a) * float(e0.get("yaw_rate_rad_s", 0)) + a * float(e1.get("yaw_rate_rad_s", 0))
            return speed, yaw, yaw_rate
    e = egos[-1]
    return float(e.get("speed_mps", 0)), float(e.get("yaw_rad", 0)), float(e.get("yaw_rate_rad_s", 0))
