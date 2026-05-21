"""Time-synced RealSense depth replay for autonomy loop (pairs with Caddy sessions)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from depth_bev import BevGridSpec, DepthBevFrame, DepthBevSplat
from golfcart_data import is_caddy_session, resolve_caddy_session
from realsense_depth import RealSenseDepthStream


class RealSenseDepthReplay:
    def __init__(
        self,
        session_dir: Path | None = None,
        replay_rate: float = 1.0,
        load_color_video: bool = True,
        bev_spec: BevGridSpec | None = None,
        splat_stride: int = 4,
    ) -> None:
        root = resolve_caddy_session(session_dir)
        if not is_caddy_session(root):
            raise FileNotFoundError(f"not a Caddy RealSense session: {root}")
        self.session_dir = root
        self.stream = RealSenseDepthStream(root)
        self.replay_rate = max(0.01, replay_rate)
        self.splat_stride = max(1, splat_stride)
        self._splat = DepthBevSplat.from_realsense_meta(
            self.stream.meta,
            spec=bev_spec or BevGridSpec(),
        )
        self._start_mono: float | None = None
        self._last_idx = 0
        self._last_bev: DepthBevFrame | None = None
        self._cap: cv2.VideoCapture | None = None
        if load_color_video:
            color = root / "realsense_color_noaudio.mp4"
            if color.is_file():
                self._cap = cv2.VideoCapture(str(color))
        print(
            f"[realsense] replay {len(self.stream)} depth frames @ {self.stream.fps:.0f} Hz "
            f"from {root.name}"
        )

    @property
    def done(self) -> bool:
        if self._start_mono is None:
            return False
        rel_t = (self._last_idx / max(1.0, self.stream.fps))
        last_rel = float(self.stream.timestamps[-1]["rel_t"])
        return rel_t >= last_rel

    def grab(self, now_s: float) -> tuple[np.ndarray | None, np.ndarray | None, float, DepthBevFrame | None]:
        """
        Returns:
            color_bgr, depth_m, min_depth_corridor_m, bev_frame
        """
        if self._start_mono is None:
            self._start_mono = now_s
        rel_t = (now_s - self._start_mono) * self.replay_rate
        idx = self.stream.nearest_index(rel_t)
        self._last_idx = idx

        depth_m = np.asarray(self.stream.depth_meters(idx))
        bev = self._splat.splat(depth_m, stride=self.splat_stride)
        self._last_bev = bev
        min_depth = bev.corridor_min_depth_m()

        h, w = depth_m.shape[:2]
        roi = depth_m[int(h * 0.35) : int(h * 0.85), int(w * 0.30) : int(w * 0.70)]
        finite = roi[(roi > 0.35) & (roi < 25.0) & np.isfinite(roi)]
        if finite.size:
            min_depth = min(min_depth, float(np.percentile(finite, 12)))

        color = None
        if self._cap is not None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, color = self._cap.read()
            if not ok:
                color = None
        return color, depth_m, min_depth, bev

    def render_bev_panel(self, bev: DepthBevFrame | None, size: int = 220) -> np.ndarray | None:
        if bev is None:
            return None
        img = self._splat.render(bev)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
