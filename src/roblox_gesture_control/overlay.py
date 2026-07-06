"""Preview overlay: hand skeleton, active gesture, held keys and FPS."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .gestures import GestureBinding
from .landmarks import HAND_CONNECTIONS

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_IDLE_COLOR = (180, 180, 180)
_GREY = (150, 150, 150)
_WHITE = (220, 220, 220)


def _draw_hand(frame_bgr: np.ndarray, hand_landmarks_list: list) -> None:
    h, w = frame_bgr.shape[:2]
    for hand_landmarks in hand_landmarks_list:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[a], pts[b], (0, 200, 100), 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(frame_bgr, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (x, y), 4, (0, 150, 80), 1, cv2.LINE_AA)


def render(
    frame_bgr: np.ndarray,
    detection_result: Any,
    binding: GestureBinding | None,
    held_keys: frozenset[str],
    fps: float,
) -> None:
    if detection_result is not None and detection_result.hand_landmarks:
        _draw_hand(frame_bgr, detection_result.hand_landmarks)

    h, w = frame_bgr.shape[:2]
    label = binding.label if binding else "IDLE"
    color = binding.color if binding else _IDLE_COLOR

    cv2.putText(frame_bgr, label, (10, 40), _FONT, 1.0, color, 2, cv2.LINE_AA)

    key_str = " + ".join(sorted(held_keys)) if held_keys else "none"
    cv2.putText(frame_bgr, f"Keys: {key_str}", (10, 75), _FONT, 0.6, _WHITE, 1, cv2.LINE_AA)
    cv2.putText(frame_bgr, f"FPS: {fps:.1f}", (10, h - 10), _FONT, 0.5, _GREY, 1, cv2.LINE_AA)
    cv2.putText(frame_bgr, "Press Q to quit", (w - 160, h - 10), _FONT, 0.5, _GREY, 1, cv2.LINE_AA)
