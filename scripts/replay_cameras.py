"""Synced replay of Caddy session multi-camera MP4s (frame index = depth @ 30 Hz)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from golfcart_data import replay_videos

# Order for 2×2 mosaic (top-left → bottom-right).
MOSAIC_ORDER: tuple[tuple[str, str], ...] = (
    ("front_wide", "Front wide"),
    ("front_narrow", "RealSense"),
    ("cross_left", "Left"),
    ("cross_right", "Right"),
)

# Keys expected by UniAD / e2e_autonomy camera tensor builder.
CADDY_TO_UNIAD: dict[str, str] = {
    "front_wide": "front_wide",
    "front_narrow": "front_narrow",
    "cross_left": "left",
    "cross_right": "right",
}


class SyncedMultiCamReplay:
    """Read all session cameras aligned to a shared frame index."""

    def __init__(self, session: Path):
        self.session = session
        self._paths = replay_videos(session)
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._cursor: dict[str, int] = {}
        self._last: dict[str, np.ndarray | None] = {}
        for key in CADDY_TO_UNIAD:
            path = self._paths.get(key)
            if path is None:
                continue
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                cap.release()
                continue
            self._caps[key] = cap
            self._cursor[key] = 0
            self._last[key] = None

    @property
    def camera_keys(self) -> list[str]:
        return list(self._caps.keys())

    def read_at_index(self, frame_idx: int) -> dict[str, np.ndarray]:
        """Return frames keyed for UniAD (``front_wide``, ``front_narrow``, ``left``, ``right``)."""
        out: dict[str, np.ndarray] = {}
        for caddy_key, cap in self._caps.items():
            uniad_key = CADDY_TO_UNIAD[caddy_key]
            while self._cursor[caddy_key] <= frame_idx:
                ok, frame = cap.read()
                self._cursor[caddy_key] += 1
                if not ok:
                    break
                self._last[caddy_key] = frame
            last = self._last[caddy_key]
            if last is not None:
                out[uniad_key] = last
        return out

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()


def build_four_camera_mosaic(
    frames: dict[str, np.ndarray],
    width: int,
    height: int,
) -> np.ndarray:
    """2×2 grid: front wide | RealSense / left | right."""
    tile_w, tile_h = width // 2, height // 2
    tiles: list[np.ndarray] = []
    for caddy_key, label in MOSAIC_ORDER:
        uniad_key = CADDY_TO_UNIAD[caddy_key]
        frame = frames.get(uniad_key)
        if frame is None:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        cv2.putText(
            tile,
            label,
            (6, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    top = cv2.hconcat([tiles[0], tiles[1]])
    bot = cv2.hconcat([tiles[2], tiles[3]])
    return cv2.vconcat([top, bot])
