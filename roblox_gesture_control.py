"""
roblox_gesture_control.py
Hand gesture-to-keyboard controller for Roblox on Windows.
Uses MediaPipe hand landmarks to classify gestures and pydirectinput
to inject DirectInput-compatible keystrokes that game engines accept.

Required libraries:
    pip install opencv-python mediapipe pydirectinput

Python 3.9+ recommended.
"""

import sys
import time
import cv2
import mediapipe as mp
import pydirectinput


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

# Camera device index (0 = default webcam).
CAMERA_INDEX = 0

# Resolution sent to the capture device. Lower = faster inference.
CAPTURE_WIDTH  = 640
CAPTURE_HEIGHT = 480

# Minimum hand detection/tracking confidence thresholds.
DETECTION_CONFIDENCE  = 0.75
TRACKING_CONFIDENCE   = 0.75

# How long (seconds) between key-release checks when no hand is present.
NO_HAND_TIMEOUT = 0.05

# Keys this script is allowed to press. All others are always released.
CONTROLLED_KEYS = {"w", "a", "s", "d", "space"}

# Landmark indices used by gesture logic (MediaPipe hand model).
WRIST          = 0
THUMB_TIP      = 4
INDEX_TIP      = 8
INDEX_MCP      = 5
MIDDLE_TIP     = 12
MIDDLE_MCP     = 9
RING_TIP       = 16
RING_MCP       = 13
PINKY_TIP      = 20
PINKY_MCP      = 17
INDEX_PIP      = 6
MIDDLE_PIP     = 10
RING_PIP       = 14
PINKY_PIP      = 18
THUMB_IP       = 3
THUMB_MCP_LM   = 2


# ---------------------------------------------------------------------------
# KEY STATE MANAGER
# ---------------------------------------------------------------------------

class KeyStateManager:
    """
    Tracks which keys are currently held down and provides atomic
    transitions so a key is never double-pressed or missed on release.
    """

    def __init__(self):
        self._held: set[str] = set()

    def transition(self, desired: set[str]) -> None:
        """
        Press keys that are newly required; release keys no longer needed.
        Operates only on CONTROLLED_KEYS to avoid touching unrelated inputs.
        """
        desired = desired & CONTROLLED_KEYS
        to_release = self._held - desired
        to_press   = desired - self._held

        for key in to_release:
            _safe_key_up(key)

        for key in to_press:
            _safe_key_down(key)

        self._held = desired.copy()

    def release_all(self) -> None:
        """Unconditionally release every key this manager is holding."""
        for key in list(self._held):
            _safe_key_up(key)
        self._held.clear()

    @property
    def held(self) -> set[str]:
        return frozenset(self._held)


# ---------------------------------------------------------------------------
# PYDIRECTINPUT WRAPPERS
# ---------------------------------------------------------------------------

def _safe_key_down(key: str) -> None:
    """
    Wraps pydirectinput.keyDown with a try-except so a single bad key
    name never crashes the whole pipeline.
    """
    try:
        pydirectinput.keyDown(key)
    except Exception as exc:
        print(f"[WARN] keyDown failed for '{key}': {exc}")


def _safe_key_up(key: str) -> None:
    """Mirror of _safe_key_down for key release."""
    try:
        pydirectinput.keyUp(key)
    except Exception as exc:
        print(f"[WARN] keyUp failed for '{key}': {exc}")


# ---------------------------------------------------------------------------
# TRACKING PIPELINE: MediaPipe initialisation
# ---------------------------------------------------------------------------

def build_hand_detector():
    """
    Constructs and returns the MediaPipe Hands solution object.
    Separated so it can be cleanly closed in a finally block.
    """
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=DETECTION_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )
    return hands


def open_camera(index: int) -> cv2.VideoCapture:
    """
    Opens the camera and configures resolution. Raises RuntimeError on failure
    so callers can handle it without inspecting a half-initialised object.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)   # CAP_MSMF reduces latency on Windows.
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def read_frame(cap: cv2.VideoCapture):
    """
    Reads one frame. Returns (frame_rgb, frame_bgr) or (None, None) if the
    camera dropped the frame. Keeps BGR for display and RGB for MediaPipe.
    """
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None, None
    bgr = cv2.flip(bgr, 1)              # Mirror so left hand is on screen-left.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, bgr


def extract_landmarks(results):
    """
    Pulls the first detected hand's landmark list out of MediaPipe results.
    Returns a list of (x, y, z) tuples in normalised [0,1] image coordinates,
    or None when no hand was found.
    """
    if not results.multi_hand_landmarks:
        return None
    lm_list = results.multi_hand_landmarks[0].landmark
    return [(lm.x, lm.y, lm.z) for lm in lm_list]


# ---------------------------------------------------------------------------
# GESTURE INTERPRETATION LOGIC
# ---------------------------------------------------------------------------

def _finger_extended(landmarks: list, tip: int, pip: int) -> bool:
    """
    A finger is considered extended when its tip y-coordinate is above its
    PIP joint y-coordinate (smaller y = higher on screen in image space).
    """
    return landmarks[tip][1] < landmarks[pip][1]


def _thumb_extended(landmarks: list) -> bool:
    """
    The thumb extends horizontally, so check x-axis separation from MCP.
    Works for both left and right hands because the image is mirrored.
    """
    return abs(landmarks[THUMB_TIP][0] - landmarks[THUMB_MCP_LM][0]) > 0.08


def _count_extended_fingers(landmarks: list) -> int:
    """Returns the count of non-thumb fingers that are extended."""
    pairs = [
        (INDEX_TIP,  INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP,   RING_PIP),
        (PINKY_TIP,  PINKY_PIP),
    ]
    return sum(1 for tip, pip in pairs if _finger_extended(landmarks, tip, pip))


def _all_fingers_extended(landmarks: list) -> bool:
    return _count_extended_fingers(landmarks) == 4


def _all_fingers_closed(landmarks: list) -> bool:
    return _count_extended_fingers(landmarks) == 0


def _only_index_extended(landmarks: list) -> bool:
    return (
        _finger_extended(landmarks, INDEX_TIP, INDEX_PIP)
        and not _finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        and not _finger_extended(landmarks, RING_TIP, RING_PIP)
        and not _finger_extended(landmarks, PINKY_TIP, PINKY_PIP)
    )


def _only_index_and_middle(landmarks: list) -> bool:
    return (
        _finger_extended(landmarks, INDEX_TIP, INDEX_PIP)
        and _finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        and not _finger_extended(landmarks, RING_TIP, RING_PIP)
        and not _finger_extended(landmarks, PINKY_TIP, PINKY_PIP)
    )


def _pinky_only(landmarks: list) -> bool:
    return (
        not _finger_extended(landmarks, INDEX_TIP, INDEX_PIP)
        and not _finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        and not _finger_extended(landmarks, RING_TIP, RING_PIP)
        and _finger_extended(landmarks, PINKY_TIP, PINKY_PIP)
    )


def _hand_tilt_left(landmarks: list) -> bool:
    """
    Detects a leftward wrist tilt by comparing wrist x to index MCP x.
    A large positive delta means the wrist is to the right of the knuckles
    (hand tilted left from the player's perspective after mirroring).
    """
    wrist_x  = landmarks[WRIST][0]
    index_x  = landmarks[INDEX_MCP][0]
    return (index_x - wrist_x) > 0.06


def _hand_tilt_right(landmarks: list) -> bool:
    """Opposite of _hand_tilt_left."""
    wrist_x = landmarks[WRIST][0]
    index_x = landmarks[INDEX_MCP][0]
    return (wrist_x - index_x) > 0.06


def classify_gesture(landmarks: list) -> set[str]:
    """
    Maps a set of hand landmarks to the set of keys that should be held.

    Gesture table:
        Open palm (4 fingers up, flat)     -> W  (move forward)
        Fist (all fingers closed)          -> S  (move backward)
        Index finger only pointing up      -> A  (strafe left)
        Index + middle fingers up (peace)  -> D  (strafe right)
        Thumbs up (fist + thumb extended)  -> Space (jump)
        Pinky only extended                -> no keys (idle / explicit stop)

    Returns an empty set for any unrecognised gesture so that ambiguous
    hand shapes do not accidentally hold down stale keys.
    """
    if _all_fingers_extended(landmarks) and not _thumb_extended(landmarks):
        return {"w"}

    if _all_fingers_closed(landmarks) and not _thumb_extended(landmarks):
        return {"s"}

    if _only_index_extended(landmarks):
        return {"a"}

    if _only_index_and_middle(landmarks):
        return {"d"}

    if _all_fingers_closed(landmarks) and _thumb_extended(landmarks):
        return {"space"}

    # No confident match: release everything to avoid drifting.
    return set()


# ---------------------------------------------------------------------------
# OVERLAY RENDERER
# ---------------------------------------------------------------------------

_COLOURS = {
    "w":     (0,   200, 0),
    "a":     (200, 150, 0),
    "s":     (0,   0,   200),
    "d":     (0,   150, 200),
    "space": (200, 0,   200),
}

_GESTURE_LABELS = {
    frozenset({"w"}):     "FORWARD (W)",
    frozenset({"s"}):     "BACK    (S)",
    frozenset({"a"}):     "LEFT    (A)",
    frozenset({"d"}):     "RIGHT   (D)",
    frozenset({"space"}): "JUMP (Space)",
}

def render_overlay(frame_bgr, landmarks_raw, held_keys: set, fps: float) -> None:
    """
    Draws hand landmarks, the active gesture label, held keys, and FPS
    directly onto frame_bgr in place (no return value needed).
    """
    mp_draw = mp.solutions.drawing_utils

    if landmarks_raw:
        mp_draw.draw_landmarks(
            frame_bgr,
            landmarks_raw,
            mp.solutions.hands.HAND_CONNECTIONS,
        )

    label = _GESTURE_LABELS.get(frozenset(held_keys), "IDLE")
    colour = _COLOURS.get(next(iter(held_keys), None), (180, 180, 180))

    cv2.putText(frame_bgr, label, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)

    key_str = " + ".join(sorted(held_keys)) if held_keys else "none"
    cv2.putText(frame_bgr, f"Keys: {key_str}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.putText(frame_bgr, f"FPS: {fps:.1f}", (10, CAPTURE_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    cv2.putText(frame_bgr, "Press Q to quit", (CAPTURE_WIDTH - 160, CAPTURE_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

def run() -> None:
    """
    Orchestrates the full pipeline:
        1. Open camera.
        2. For each frame: detect hand, classify gesture, drive keys.
        3. On exit (Q key or error): release all keys and free resources.
    """
    print("Initialising camera...")
    try:
        cap = open_camera(CAMERA_INDEX)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        print("Check that your webcam is connected and not used by another app.")
        sys.exit(1)

    print("Initialising MediaPipe Hands...")
    detector   = build_hand_detector()
    key_mgr    = KeyStateManager()
    mp_hands   = mp.solutions.hands

    # FPS tracking uses a rolling window of frame timestamps.
    frame_times: list[float] = []
    fps = 0.0

    # pydirectinput requires a short pause between inputs by default.
    # Setting it to zero here because we manage timing ourselves.
    pydirectinput.PAUSE = 0.0

    print("Running. Show your hand to the webcam.")
    print("Press Q in the preview window to quit.\n")

    consecutive_read_failures = 0
    MAX_READ_FAILURES = 10

    try:
        while True:
            rgb, bgr = read_frame(cap)

            if rgb is None:
                consecutive_read_failures += 1
                print(f"[WARN] Frame read failed ({consecutive_read_failures}/{MAX_READ_FAILURES}).")
                if consecutive_read_failures >= MAX_READ_FAILURES:
                    print("[ERROR] Camera stopped responding. Exiting.")
                    break
                # Release keys so the character does not drift during bad reads.
                key_mgr.release_all()
                time.sleep(NO_HAND_TIMEOUT)
                continue

            consecutive_read_failures = 0

            # Run MediaPipe inference. Setting writeable=False avoids a copy.
            rgb.flags.writeable = False
            results = detector.process(rgb)
            rgb.flags.writeable = True

            landmarks = extract_landmarks(results)

            if landmarks is None:
                # No hand in frame: release all keys immediately.
                key_mgr.release_all()
                desired = set()
            else:
                desired = classify_gesture(landmarks)
                key_mgr.transition(desired)

            # FPS: keep last 30 frame timestamps for a stable rolling average.
            now = time.perf_counter()
            frame_times.append(now)
            if len(frame_times) > 30:
                frame_times.pop(0)
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            render_overlay(
                bgr,
                results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None,
                key_mgr.held,
                fps,
            )

            cv2.imshow("Roblox Gesture Control", bgr)

            # cv2.waitKey(1) is the standard OpenCV event pump on Windows.
            # Checking only for Q keeps the loop as tight as possible.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Q pressed. Exiting.")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        # Critical: always release keys before closing, even after exceptions.
        key_mgr.release_all()
        print("All keys released.")

        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Resources freed. Goodbye.")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run()
