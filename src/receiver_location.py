"""
receiver_location.py - Antenna location used for range features, the demo map and figures.

The exact antenna site is a private address and is not stored in this repository.
Put it in receiver_location.json in the project folder (ignored by git):

    {"lat": 29.xxxx, "lon": -81.xxxx}

Without that file a rounded location in the Daytona Beach area is used. Range-based
features then shift by up to about 2 nm, so rebuilt features and results differ slightly
from the published ones, which were computed with the exact location.
"""

from __future__ import annotations

import json
from pathlib import Path

ROUNDED = (29.2, -81.1)   # Daytona Beach area
LOCAL_FILE = Path(__file__).resolve().parent.parent / "receiver_location.json"


def load() -> tuple[float, float]:
    if LOCAL_FILE.exists():
        d = json.loads(LOCAL_FILE.read_text())
        return float(d["lat"]), float(d["lon"])
    return ROUNDED


RECEIVER = load()
