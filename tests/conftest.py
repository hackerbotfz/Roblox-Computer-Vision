"""Helpers for building synthetic hand landmarks in tests."""

from __future__ import annotations

from roblox_gesture_control import landmarks as lm


def make_hand(
    extended: set[str] | None = None,
    thumb_out: bool = False,
) -> lm.HandLandmarks:
    """Build 21 landmarks with the named fingers extended.

    A finger counts as extended when its tip has a smaller y than its pip, so we
    place tips high (y=0.1) for extended fingers and low (y=0.9) for curled ones.
    The thumb is controlled by its horizontal distance from the MCP joint.
    """
    extended = extended or set()
    points: list[lm.Landmark] = [(0.5, 0.5, 0.0) for _ in range(21)]

    for name, (tip, pip) in lm.FINGER_JOINTS.items():
        tip_y = 0.1 if name in extended else 0.9
        points[pip] = (0.5, 0.5, 0.0)
        points[tip] = (0.5, tip_y, 0.0)

    # Thumb: place MCP at x=0.5, tip far away when "out", close when tucked.
    points[lm.THUMB_MCP] = (0.5, 0.5, 0.0)
    points[lm.THUMB_TIP] = (0.7 if thumb_out else 0.51, 0.5, 0.0)

    return points
