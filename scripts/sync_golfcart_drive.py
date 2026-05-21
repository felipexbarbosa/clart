#!/usr/bin/env python3
"""Download or refresh golf-cart data from Google Drive.

Requires folder sharing: General access → Anyone with the link (Viewer).

Usage:
  uv run python scripts/sync_golfcart_drive.py
  uv run python scripts/sync_golfcart_drive.py --out ../data/golfcart-drive
  uv run python scripts/sync_golfcart_drive.py --inventory-only
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from golfcart_data import DEFAULT_SYNC_DIR, DRIVE_FOLDER_URL, print_inventory


def _have_gdown() -> bool:
    try:
        subprocess.run(["gdown", "--version"], capture_output=True, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SYNC_DIR,
        help="Local directory for Drive contents.",
    )
    ap.add_argument(
        "--inventory-only",
        action="store_true",
        help="Print golfcart_data.inventory() and exit.",
    )
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    if args.inventory_only:
        print_inventory(out if out.is_dir() else None)
        return 0

    out.mkdir(parents=True, exist_ok=True)

    if not _have_gdown():
        print("gdown is not installed. Install with: pip install gdown", file=sys.stderr)
        print(f"Or download manually into: {out}", file=sys.stderr)
        print(f"Drive folder: {DRIVE_FOLDER_URL}", file=sys.stderr)
        return 1

    print(f"Syncing {DRIVE_FOLDER_URL}")
    print(f"  → {out}")
    cmd = ["gdown", "--folder", DRIVE_FOLDER_URL, "-O", str(out)]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(
            "\nIf you see 401: open the folder in Drive → Share → "
            "'Anyone with the link' (Viewer), then retry.\n"
            "Alternatively copy the folder into the path above and run:\n"
            "  uv run python scripts/sync_golfcart_drive.py --inventory-only",
            file=sys.stderr,
        )
        return proc.returncode

    print_inventory(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
