"""Runtime configuration.

Settings come from three layers, applied in order of increasing priority:
defaults defined here, environment variables (RGC_*), then command-line flags.
Gesture bindings live separately in the gesture YAML (see gestures.py).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_type_hints

# Project layout: this file is src/roblox_gesture_control/config.py, so the
# repository root is two levels up. Used to locate the default model and config.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DEFAULT_GESTURES_PATH = PROJECT_ROOT / "config" / "gestures.yaml"
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

_ENV_PREFIX = "RGC_"


@dataclass
class AppConfig:
    camera_index: int = 0
    capture_width: int = 640
    capture_height: int = 480
    target_fps: int = 30

    detection_confidence: float = 0.75
    tracking_confidence: float = 0.75
    presence_confidence: float = 0.75

    # Frames with no hand release all keys immediately; this pause only applies
    # when the camera itself fails to return a frame, to avoid a busy loop.
    no_hand_timeout: float = 0.05

    model_path: Path = DEFAULT_MODEL_PATH
    model_url: str = DEFAULT_MODEL_URL
    gestures_path: Path = DEFAULT_GESTURES_PATH

    overlay_enabled: bool = True
    dry_run: bool = False
    debug: bool = False


_BOOL_TRUE = {"1", "true", "yes", "on"}


def _coerce(raw: str, field_type: type) -> object:
    if field_type is bool:
        return raw.strip().lower() in _BOOL_TRUE
    if field_type is Path:
        return Path(raw)
    return field_type(raw)


def apply_env(config: AppConfig, environ: dict[str, str] | None = None) -> AppConfig:
    """Override config fields from RGC_* environment variables."""
    environ = environ if environ is not None else dict(os.environ)
    # Resolve string annotations (PEP 563) to real types for coercion.
    hints = get_type_hints(AppConfig)
    for field in fields(config):
        env_key = _ENV_PREFIX + field.name.upper()
        if env_key in environ:
            setattr(config, field.name, _coerce(environ[env_key], hints[field.name]))
    return config
