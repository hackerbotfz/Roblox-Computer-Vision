"""Hand-landmark indices and geometry helpers.

MediaPipe returns 21 normalised landmarks per hand. Coordinates are in the
range 0-1 with the origin at the top-left of the frame, so y grows downward.
Keeping the raw index arithmetic in one place keeps the gesture rules readable.
"""

from __future__ import annotations

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

Landmark = tuple[float, float, float]
HandLandmarks = list[Landmark]

# (tip, pip) index pairs for the four non-thumb fingers, keyed by name.
FINGER_JOINTS: dict[str, tuple[int, int]] = {
    "index": (INDEX_TIP, INDEX_PIP),
    "middle": (MIDDLE_TIP, MIDDLE_PIP),
    "ring": (RING_TIP, RING_PIP),
    "pinky": (PINKY_TIP, PINKY_PIP),
}

# Landmark pairs used to draw the hand skeleton in the overlay.
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm
]


def finger_extended(landmarks: HandLandmarks, tip: int, pip: int) -> bool:
    """True when a finger tip sits above its middle joint (smaller y)."""
    return landmarks[tip][1] < landmarks[pip][1]


def thumb_extended(landmarks: HandLandmarks, threshold: float) -> bool:
    """True when the thumb is splayed sideways from its base.

    The thumb bends across the palm rather than curling like the other fingers,
    so we measure horizontal distance from the tip to the MCP joint instead of
    comparing vertical positions.
    """
    return abs(landmarks[THUMB_TIP][0] - landmarks[THUMB_MCP][0]) > threshold


def extended_fingers(landmarks: HandLandmarks) -> set[str]:
    """Names of the non-thumb fingers currently extended."""
    return {
        name
        for name, (tip, pip) in FINGER_JOINTS.items()
        if finger_extended(landmarks, tip, pip)
    }


def count_extended_fingers(landmarks: HandLandmarks) -> int:
    return len(extended_fingers(landmarks))
