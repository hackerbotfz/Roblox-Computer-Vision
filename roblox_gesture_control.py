import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import pydirectinput
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

CAMERA_INDEX = 0

CAPTURE_WIDTH  = 640
CAPTURE_HEIGHT = 480

DETECTION_CONFIDENCE  = 0.75
TRACKING_CONFIDENCE   = 0.75
PRESENCE_CONFIDENCE   = 0.75

NO_HAND_TIMEOUT = 0.05

CONTROLLED_KEYS = {"w", "a", "s", "d", "space"}

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

WRIST        = 0
THUMB_TIP    = 4
THUMB_IP     = 3
THUMB_MCP_LM = 2
INDEX_TIP    = 8
INDEX_PIP    = 6
INDEX_MCP    = 5
MIDDLE_TIP   = 12
MIDDLE_PIP   = 10
MIDDLE_MCP   = 9
RING_TIP     = 16
RING_PIP     = 14
RING_MCP     = 13
PINKY_TIP    = 20
PINKY_PIP    = 18
PINKY_MCP    = 17



def ensure_model() -> None:
    if MODEL_PATH.exists():
        return

    print(f"Model file not found. Downloading from:\n  {MODEL_URL}")
    print("This is a one-time ~8 MB download...")

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Model saved to: {MODEL_PATH}\n")
    except Exception as exc:
        print(f"[ERROR] Failed to download model: {exc}")
        print("Download it manually and place it next to this script:")
        print(f"  {MODEL_PATH}")
        sys.exit(1)


# KEY STATE MANAGER
class KeyStateManager:

    def __init__(self):
        self._held: set[str] = set()

    def transition(self, desired: set[str]) -> None:
        desired = desired & CONTROLLED_KEYS
        to_release = self._held - desired
        to_press   = desired - self._held

        for key in to_release:
            _safe_key_up(key)
        for key in to_press:
            _safe_key_down(key)

        self._held = desired.copy()

    def release_all(self) -> None:
        for key in list(self._held):
            _safe_key_up(key)
        self._held.clear()

    @property
    def held(self) -> frozenset[str]:
        return frozenset(self._held)


# PYDIRECTINPUT WRAPPERS
def _safe_key_down(key: str) -> None:
    try:
        pydirectinput.keyDown(key)
    except Exception as exc:
        print(f"[WARN] keyDown failed for '{key}': {exc}")


def _safe_key_up(key: str) -> None:
    try:
        pydirectinput.keyUp(key)
    except Exception as exc:
        print(f"[WARN] keyUp failed for '{key}': {exc}")


# CAMERA
def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def read_frame(cap: cv2.VideoCapture):
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None, None
    bgr = cv2.flip(bgr, 1)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, bgr


# MEDIAPIPE TASKS API DETECTOR
def build_hand_detector():
    ensure_model()

    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=DETECTION_CONFIDENCE,
        min_hand_presence_confidence=PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def extract_landmarks(detection_result) -> list | None:
    if not detection_result.hand_landmarks:
        return None
    lm_list: list[NormalizedLandmark] = detection_result.hand_landmarks[0]
    return [(lm.x, lm.y, lm.z) for lm in lm_list]


# GESTURE INTERPRETATION
def _finger_extended(landmarks: list, tip: int, pip: int) -> bool:
    return landmarks[tip][1] < landmarks[pip][1]


def _thumb_extended(landmarks: list) -> bool:
    return abs(landmarks[THUMB_TIP][0] - landmarks[THUMB_MCP_LM][0]) > 0.08


def _count_extended_fingers(landmarks: list) -> int:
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
        and not _finger_extended(landmarks, RING_TIP,   RING_PIP)
        and not _finger_extended(landmarks, PINKY_TIP,  PINKY_PIP)
    )


def _only_index_and_middle(landmarks: list) -> bool:
    return (
        _finger_extended(landmarks, INDEX_TIP,  INDEX_PIP)
        and _finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        and not _finger_extended(landmarks, RING_TIP,  RING_PIP)
        and not _finger_extended(landmarks, PINKY_TIP, PINKY_PIP)
    )


def classify_gesture(landmarks: list) -> set[str]:
    if _all_fingers_extended(landmarks) and not _thumb_extended(landmarks):
        return {"w"}

    if _all_fingers_closed(landmarks) and _thumb_extended(landmarks):
        return {"space"}

    if _all_fingers_closed(landmarks):
        return {"s"}

    if _only_index_extended(landmarks):
        return {"a"}

    if _only_index_and_middle(landmarks):
        return {"d"}

    return set()


# OVERLAY RENDERER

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

# Hand connection pairs for drawing (MediaPipe hand topology).
_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # thumb
    (0,5),(5,6),(6,7),(7,8),       # index
    (0,9),(9,10),(10,11),(11,12),  # middle
    (0,13),(13,14),(14,15),(15,16),# ring
    (0,17),(17,18),(18,19),(19,20),# pinky
    (5,9),(9,13),(13,17),          # palm
]


def _draw_landmarks_tasks(frame_bgr, hand_landmarks_list: list) -> None:
    h, w = frame_bgr.shape[:2]

    for hand_landmarks in hand_landmarks_list:
        # Convert normalised coords to pixel coords.
        pts = [
            (int(lm.x * w), int(lm.y * h))
            for lm in hand_landmarks
        ]

        # Draw connections first so dots render on top.
        for a, b in _HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[a], pts[b], (0, 200, 100), 2, cv2.LINE_AA)

        # Draw landmark dots.
        for x, y in pts:
            cv2.circle(frame_bgr, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (x, y), 4, (0, 150, 80),     1, cv2.LINE_AA)


def render_overlay(
    frame_bgr,
    detection_result,
    held_keys: frozenset,
    fps: float,
) -> None:
    if detection_result and detection_result.hand_landmarks:
        _draw_landmarks_tasks(frame_bgr, detection_result.hand_landmarks)

    label  = _GESTURE_LABELS.get(held_keys, "IDLE")
    first_key = next(iter(held_keys), "")
    colour = _COLOURS.get(first_key, (180, 180, 180))

    cv2.putText(frame_bgr, label, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)

    key_str = " + ".join(sorted(held_keys)) if held_keys else "none"
    cv2.putText(frame_bgr, f"Keys: {key_str}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.putText(frame_bgr, f"FPS: {fps:.1f}", (10, CAPTURE_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    cv2.putText(frame_bgr, "Press Q to quit", (CAPTURE_WIDTH - 160, CAPTURE_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)


# MAIN LOOP

def run() -> None:
    print("Initialising camera...")
    try:
        cap = open_camera(CAMERA_INDEX)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        print("Check that your webcam is connected and not used by another app.")
        sys.exit(1)

    print("Initialising MediaPipe HandLandmarker (Tasks API)...")
    detector = build_hand_detector()
    key_mgr  = KeyStateManager()

    frame_times: list[float] = []
    fps = 0.0
    frame_index = 0  # Tasks VIDEO mode requires a monotonically increasing timestamp.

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
                key_mgr.release_all()
                time.sleep(NO_HAND_TIMEOUT)
                continue

            consecutive_read_failures = 0

            # Build a MediaPipe Image from the RGB frame.
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # detect_for_video requires a timestamp in milliseconds.
            timestamp_ms = int(time.perf_counter() * 1000)
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)

            landmarks = extract_landmarks(detection_result)

            if landmarks is None:
                key_mgr.release_all()
                desired: set[str] = set()
            else:
                desired = classify_gesture(landmarks)
                key_mgr.transition(desired)

            # Rolling FPS over last 30 frames.
            now = time.perf_counter()
            frame_times.append(now)
            if len(frame_times) > 30:
                frame_times.pop(0)
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            assert bgr is not None
            render_overlay(bgr, detection_result, key_mgr.held, fps)
            cv2.imshow("Roblox Gesture Control", bgr)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Q pressed. Exiting.")
                break

            frame_index += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        key_mgr.release_all()
        print("All keys released.")
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Resources freed. Goodbye.")


# ENTRY POINT

if __name__ == "__main__":
    run()
