#!/usr/bin/env python3
"""
JSONL telemetry logger for autonomy KPIs and benchmark replay.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TelemetryLogger:
    def __init__(self, path: Path | None):
        self.path = path
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")
            print(f"[telemetry] writing JSONL to {path}")

    @property
    def enabled(self) -> bool:
        return self._file is not None

    def log(self, payload: dict[str, Any]) -> None:
        if self._file is None:
            return
        payload = dict(payload)
        payload.setdefault("unix_time_s", time.time())
        self._file.write(json.dumps(payload, separators=(",", ":")) + "\n")

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

