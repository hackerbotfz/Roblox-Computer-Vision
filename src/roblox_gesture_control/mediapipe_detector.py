"""MediaPipe hand-landmarker wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .landmarks import HandLandmarks


class HandDetector:
    """Runs the MediaPipe HandLandmarker in VIDEO mode for a single hand."""

    def __init__(
        self,
        model_path: Path,
        detection_confidence: float,
        presence_confidence: float,
        tracking_confidence: float,
        num_hands: int = 1,
    ) -> None:
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> Any:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self._landmarker.detect_for_video(image, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def extract_landmarks(detection_result: Any) -> HandLandmarks | None:
    """Convert the first detected hand into a list of (x, y, z) tuples."""
    if not detection_result.hand_landmarks:
        return None
    return [(lm.x, lm.y, lm.z) for lm in detection_result.hand_landmarks[0]]
