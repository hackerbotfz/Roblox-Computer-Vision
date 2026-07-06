#!/usr/bin/env python3
"""Download the MediaPipe hand-landmarker model ahead of time.

Useful for offline setup or building a Docker image with the model baked in.
The app also downloads it automatically on first run, so this is optional.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roblox_gesture_control.config import DEFAULT_MODEL_PATH, DEFAULT_MODEL_URL  # noqa: E402
from roblox_gesture_control.logging_config import configure_logging  # noqa: E402
from roblox_gesture_control.model_manager import ModelDownloadError, ensure_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the hand-landmarker model.")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--url", default=DEFAULT_MODEL_URL)
    args = parser.parse_args()

    configure_logging()
    try:
        ensure_model(args.output, args.url)
    except ModelDownloadError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
