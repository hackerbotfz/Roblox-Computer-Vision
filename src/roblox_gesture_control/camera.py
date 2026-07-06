"""Webcam capture and frame conversion."""

from __future__ import annotations

import sys

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class Camera:
    """Thin wrapper around cv2.VideoCapture that yields flipped RGB + BGR frames."""

    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        # DirectShow avoids slow start-up and MSMF warnings on Windows; other
        # platforms use the default backend.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            raise CameraError(
                f"Cannot open camera at index {index}. "
                "Check it is connected and not in use by another application."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (rgb, bgr) mirrored horizontally, or None on read failure.

        The frame is mirrored so the preview behaves like a mirror, which makes
        gestures feel natural to the user.
        """
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        bgr = cv2.flip(bgr, 1)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb, bgr

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> Camera:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
