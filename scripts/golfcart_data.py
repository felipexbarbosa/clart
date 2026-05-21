"""Canonical paths for golf-cart Drive / replay / RealSense training data.

Resolution order:
  1. ``GOLFCART_DATA_ROOT`` environment variable (if set)
  2. ``drive-download`` when it contains legacy 4-cam replay artifacts
  3. ``data/golfcart-drive`` when it contains replay artifacts
  4. Latest ``data/Caddy-Training-Data-*`` session (RealSense depth + multi-cam)

Use ``resolve_caddy_session()`` (or ``--auto-caddy`` / ``--use-realsense-depth``) to
opt into RealSense depth sessions explicitly.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DRIVE_FOLDER_ID = "1pnJoWX7b3_tOsX5HB40vDO5nTWBQ0bpp"
DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}"

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"
DEFAULT_SYNC_DIR = DATA_DIR / "golfcart-drive"
LEGACY_DRIVE_DIR = REPO_ROOT / "drive-download"
CADDY_SESSION_GLOB = "Caddy-Training-Data-*"

# Legacy drive-download layout
LEGACY_VIDEO_NAMES = (
    "front-wide.mp4",
    "front-narrow.mp4",
    "cross-left.mp4",
    "cross-right.mp4",
)
LEGACY_JSON_NAMES = (
    "gps.json",
    "ego.jsonl",
    "control.jsonl",
    "map_route.json",
)

# Caddy session: map standard replay keys → on-disk filenames
CADDY_VIDEO_ALIASES: dict[str, str] = {
    "front_wide": "front_noaudio.mp4",
    "front_narrow": "realsense_color_noaudio.mp4",
    "cross_left": "front-left_noaudio.mp4",
    "cross_right": "front-right_noaudio.mp4",
}
CADDY_JSON_ALIASES: dict[str, str] = {
    "gps.json": "gps.jsonl",
    "ego.jsonl": "ego.jsonl",
    "control.jsonl": "control.jsonl",
}


def list_caddy_sessions(data_dir: Path | None = None) -> list[Path]:
    base = (data_dir or DATA_DIR).expanduser().resolve()
    if not base.is_dir():
        return []
    sessions = [p for p in base.glob(CADDY_SESSION_GLOB) if p.is_dir()]
    return sorted(sessions, key=lambda p: p.name)


def is_caddy_session(root: Path) -> bool:
    return (root / "realsense_depth_meta.json").is_file()


def _looks_like_legacy_replay_root(root: Path) -> bool:
    if not root.is_dir():
        return False
    has_video = any((root / name).is_file() for name in LEGACY_VIDEO_NAMES)
    has_gps = (root / "gps.json").is_file() or (root / "gps.jsonl").is_file()
    return has_video or has_gps


def resolve_caddy_session(explicit: Path | None = None) -> Path:
    """Latest Caddy RealSense session, or an explicit ``Caddy-Training-Data-*`` path."""
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not is_caddy_session(root):
            raise FileNotFoundError(f"not a Caddy RealSense session: {root}")
        return root
    sessions = list_caddy_sessions()
    if not sessions:
        raise FileNotFoundError(
            f"no Caddy-Training-Data-* sessions under {DATA_DIR}; "
            "sync or download a RealSense session first"
        )
    return sessions[-1]


def resolve_data_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    env = os.environ.get("GOLFCART_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    if _looks_like_legacy_replay_root(LEGACY_DRIVE_DIR):
        return LEGACY_DRIVE_DIR.resolve()
    if _looks_like_legacy_replay_root(DEFAULT_SYNC_DIR):
        return DEFAULT_SYNC_DIR.resolve()
    sessions = list_caddy_sessions()
    if sessions:
        return sessions[-1]
    return LEGACY_DRIVE_DIR.resolve()


def replay_videos(root: Path | None = None) -> dict[str, Path]:
    """Logical camera keys → video paths (only entries that exist)."""
    base = resolve_data_root(root)
    out: dict[str, Path] = {}
    if is_caddy_session(base):
        for key, filename in CADDY_VIDEO_ALIASES.items():
            path = base / filename
            if path.is_file():
                out[key] = path
        return out
    for name in LEGACY_VIDEO_NAMES:
        path = base / name
        if path.is_file():
            key = name.replace(".mp4", "").replace("-", "_")
            out[key] = path
    return out


def replay_sidecars(root: Path | None = None) -> dict[str, Path]:
    base = resolve_data_root(root)
    out: dict[str, Path] = {}
    if is_caddy_session(base):
        for logical, filename in CADDY_JSON_ALIASES.items():
            path = base / filename
            if path.is_file():
                out[logical] = path
        for extra in ("timestamps.json", "realsense_depth_meta.json", "realsense_depth_ts.jsonl"):
            path = base / extra
            if path.is_file():
                out[extra] = path
        depth_bin = base / "realsense_depth.bin"
        if depth_bin.is_file():
            out["realsense_depth.bin"] = depth_bin
        return out
    for name in LEGACY_JSON_NAMES:
        path = base / name
        if path.is_file():
            out[name] = path
    return out


def inventory(root: Path | None = None) -> dict:
    base = resolve_data_root(root)
    inv: dict = {
        "data_root": str(base),
        "session_type": "caddy_realsense" if is_caddy_session(base) else "legacy_replay",
        "exists": base.is_dir(),
        "drive_folder_url": DRIVE_FOLDER_URL,
        "caddy_sessions": [str(p) for p in list_caddy_sessions()],
        "replay_videos": {},
        "replay_json": {},
        "realsense_depth": None,
    }
    if not base.is_dir():
        return inv

    for key, path in replay_videos(base).items():
        inv["replay_videos"][key] = {"path": str(path), "exists": True}

    for key, path in replay_sidecars(base).items():
        inv["replay_json"][key] = {"path": str(path), "exists": True}

    meta_path = base / "realsense_depth_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        ts_path = base / meta.get("timestamps_file", "realsense_depth_ts.jsonl")
        n_frames = sum(1 for line in ts_path.open() if line.strip()) if ts_path.is_file() else 0
        inv["realsense_depth"] = {
            "device": meta.get("device"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "fps": meta.get("fps"),
            "depth_scale_m": meta.get("depth_scale_m"),
            "num_frames": n_frames,
            "color_video": str(base / "realsense_color_noaudio.mp4"),
            "depth_bin": str(base / meta.get("depth_file", "realsense_depth.bin")),
        }
    return inv


def replay_gps_path(root: Path | None = None) -> Path | None:
    """Best GPS replay file for a session (``.json`` anchors or ``.jsonl`` stream)."""
    base = resolve_data_root(root)
    for name in ("gps.json", "gps.jsonl"):
        p = base / name
        if p.is_file():
            return p
    return None


def apply_caddy_defaults_to_args(args) -> None:
    """Fill argparse Namespace with paths from a Caddy session (in-place)."""
    try:
        root = resolve_caddy_session(getattr(args, "caddy_session", None))
    except FileNotFoundError:
        return
    videos = replay_videos(root)
    gps_p = replay_gps_path(root)
    if gps_p is not None and getattr(args, "replay_gps_json", None) is None:
        args.replay_gps_json = gps_p
    mapping = {
        "front_wide_video": "front_wide",
        "front_narrow_video": "front_narrow",
        "left_video": "cross_left",
        "right_video": "cross_right",
    }
    for attr, key in mapping.items():
        if getattr(args, attr, None) is None and key in videos:
            setattr(args, attr, videos[key])
    if getattr(args, "auto_load_replay_signals", False):
        ego = root / "ego.jsonl"
        ctl = root / "control.jsonl"
        if ego.is_file() and getattr(args, "replay_ego_jsonl", None) is None:
            args.replay_ego_jsonl = ego
        if ctl.is_file() and getattr(args, "replay_control_jsonl", None) is None:
            args.replay_control_jsonl = ctl


def print_inventory(root: Path | None = None) -> None:
    print(json.dumps(inventory(root), indent=2))


if __name__ == "__main__":
    print_inventory()
