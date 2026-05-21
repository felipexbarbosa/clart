"""Load Intel RealSense depth frames from Caddy training session exports."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from golfcart_data import is_caddy_session, resolve_caddy_session


class RealSenseDepthStream:
    """Memory-mapped uint16 depth aligned to color (see ``realsense_depth_meta.json``)."""

    def __init__(self, session_dir: Path | None = None) -> None:
        root = resolve_caddy_session(session_dir)
        if not is_caddy_session(root):
            raise FileNotFoundError(f"not a Caddy RealSense session: {root}")

        meta_path = root / "realsense_depth_meta.json"
        self.meta: dict = json.loads(meta_path.read_text())
        self.session_dir = root
        self.width = int(self.meta["width"])
        self.height = int(self.meta["height"])
        self.depth_scale_m = float(self.meta["depth_scale_m"])
        self.fps = float(self.meta.get("fps", 30))

        depth_name = self.meta.get("depth_file", "realsense_depth.bin")
        self.depth_path = root / depth_name
        if not self.depth_path.is_file():
            raise FileNotFoundError(self.depth_path)

        ts_name = self.meta.get("timestamps_file", "realsense_depth_ts.jsonl")
        self.timestamps: list[dict] = []
        with (root / ts_name).open() as f:
            for line in f:
                line = line.strip()
                if line:
                    self.timestamps.append(json.loads(line))

        n_frames = len(self.timestamps)
        expected = n_frames * self.width * self.height
        self._depth = np.memmap(
            self.depth_path,
            dtype=np.uint16,
            mode="r",
            shape=(n_frames, self.height, self.width),
        )
        if self._depth.size != expected:
            raise ValueError(
                f"depth.bin size mismatch: {self._depth.size} values vs "
                f"{n_frames} frames x {self.width}x{self.height}"
            )

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def intrinsics(self) -> dict:
        return dict(self.meta.get("intrinsics", {}))

    def depth_uint16(self, idx: int) -> np.ndarray:
        return np.asarray(self._depth[idx])

    def depth_meters(self, idx: int) -> np.ndarray:
        return self.depth_uint16(idx).astype(np.float32) * self.depth_scale_m

    def timestamp(self, idx: int) -> dict:
        return self.timestamps[idx]

    def nearest_index(self, rel_t: float) -> int:
        """Index of depth frame closest to session ``rel_t`` (seconds)."""
        best_i = 0
        best_dt = abs(float(self.timestamps[0]["rel_t"]) - rel_t)
        for i, row in enumerate(self.timestamps[1:], start=1):
            dt = abs(float(row["rel_t"]) - rel_t)
            if dt < best_dt:
                best_dt = dt
                best_i = i
        return best_i

    def point_cloud_xyz(self, idx: int, stride: int = 4) -> np.ndarray:
        """Camera-frame XYZ in metres for valid depth pixels (subsampled)."""
        depth = self.depth_meters(idx)
        intr = self.intrinsics
        fx, fy = float(intr["fx"]), float(intr["fy"])
        cx, cy = float(intr["ppx"]), float(intr["ppy"])
        v, u = np.mgrid[0 : self.height : stride, 0 : self.width : stride]
        z = depth[v, u]
        mask = z > 0.05
        u = u[mask].astype(np.float32)
        v = v[mask].astype(np.float32)
        z = z[mask]
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        return np.stack([x, y, z], axis=-1)
