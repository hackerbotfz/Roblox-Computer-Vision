# Roblox Gesture Control

[![CI](https://github.com/hackerbotfz/Roblox-Computer-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/hackerbotfz/Roblox-Computer-Vision/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-000000.svg)

Control Roblox movement with hand gestures over a webcam. A camera frame goes
through MediaPipe's hand-landmarker, a small set of rules turns the 21 detected
landmarks into a gesture, and the gesture is mapped to keyboard input the game
reads as normal WASD/space presses.

The gesture-to-key mapping lives in a YAML file, so you can rebind movement or
add new gestures without touching the application code.

## Overview

Run the app, show your hand to the camera, and a preview window opens with the
detected hand skeleton, the active gesture, the keys currently held, and the
frame rate. Movement keys are pressed while a gesture is held and released the
moment it changes or your hand leaves the frame.

Default gestures:

| Gesture                         | Key     | Action  |
|---------------------------------|---------|---------|
| Open palm (thumb tucked in)     | `w`     | Forward |
| Fist                            | `s`     | Back    |
| Index finger only               | `a`     | Left    |
| Index + middle finger           | `d`     | Right   |
| Fist with thumb sticking out    | `space` | Jump    |

## Features

- Rule-based hand-gesture recognition on top of MediaPipe's hand landmarker.
- Gesture and key bindings defined in `config/gestures.yaml`; no code change
  needed to rebind or add gestures.
- Key-state controller that presses and releases only on change and always
  releases held keys on exit, so movement never sticks.
- Dry-run mode that detects gestures and logs the keys it *would* send without
  actually sending them.
- On-screen overlay with the hand skeleton, active gesture, held keys and FPS.
- Automatic one-time download of the MediaPipe model.
- Unit tests for the gesture rules, config loading and key-state logic.

## How it works

The pipeline runs once per frame:

1. `camera.py` captures a frame, mirrors it, and converts it to RGB.
2. `mediapipe_detector.py` runs the hand landmarker in video mode and returns
   up to 21 landmarks for one hand.
3. `landmarks.py` provides the geometry helpers (which fingers are extended,
   whether the thumb is splayed).
4. `gestures.py` runs the landmarks through the ordered list of gesture rules
   and returns the first match.
5. `input_controller.py` diffs the desired keys against the currently held keys
   and sends only the changes.
6. `overlay.py` draws the preview.

Finger detection is deliberately simple: a finger is "extended" when its tip
sits above its middle joint in the image, and the thumb is "extended" when its
tip is far enough sideways from its base. These are approximations that assume a
roughly upright, palm-facing hand — see [Limitations](#limitations).

## Repository structure

```
.
├── config/
│   └── gestures.yaml          # gesture -> key bindings and thresholds
├── models/                    # downloaded model lands here (git-ignored)
├── scripts/
│   └── download_model.py      # optional: pre-download the model
├── src/roblox_gesture_control/
│   ├── app.py                 # CLI and main loop
│   ├── camera.py              # capture and frame conversion
│   ├── mediapipe_detector.py  # hand-landmarker wrapper
│   ├── model_manager.py       # model download / path handling
│   ├── landmarks.py           # landmark indices and geometry helpers
│   ├── gestures.py            # gesture rules, registry and classifier
│   ├── input_controller.py    # key press/release state management
│   ├── overlay.py             # preview rendering
│   ├── config.py              # runtime settings (defaults, env, CLI)
│   └── logging_config.py
└── tests/
```

## Requirements

- Python 3.10+
- A webcam
- Windows for actual game control. Key events are sent with
  [`pydirectinput`](https://pypi.org/project/pydirectinput/), which works with
  DirectX games like Roblox and is Windows-only. The rest of the project
  (detection, tests, dry-run) runs on any platform.

## Installation

```bash
git clone https://github.com/hackerbotfz/Roblox-Computer-Vision.git
cd Roblox-Computer-Vision

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Or install as a package to get the `roblox-gesture-control` command:

```bash
pip install -e .
```

The hand-landmarker model (~8 MB) downloads automatically on first run. To fetch
it ahead of time:

```bash
python scripts/download_model.py
```

## Running the app

```bash
python -m roblox_gesture_control
```

or, if installed with `pip install -e .`:

```bash
roblox-gesture-control
```

Press **Q** in the preview window to quit. Every held key is released on exit.

### Command-line options

| Flag                   | Description                                        |
|------------------------|----------------------------------------------------|
| `--camera-index N`     | Webcam index (default 0).                          |
| `--config PATH`        | Path to a gesture YAML file.                       |
| `--model PATH`         | Path to the `hand_landmarker.task` model.          |
| `--dry-run`            | Detect gestures but do not send key events.        |
| `--no-overlay`         | Disable the preview window (quit with Ctrl+C).     |
| `--debug`              | Verbose logging.                                   |

Try it safely first:

```bash
python -m roblox_gesture_control --dry-run
```

## Configuration

Runtime settings (camera index, capture size, detection confidence, model and
config paths, overlay and dry-run) have defaults in `config.py`. They can be
overridden by `RGC_*` environment variables and then by command-line flags, in
that order of precedence. For example:

```bash
RGC_CAMERA_INDEX=1 RGC_DRY_RUN=true python -m roblox_gesture_control
```

Gesture bindings and thresholds live in `config/gestures.yaml`.

## Adding new gestures

A gesture has two parts: a **rule** (a Python predicate that inspects the
landmarks) and a **binding** (the YAML entry that maps a rule to keys).

To add a gesture:

1. Write a predicate in `src/roblox_gesture_control/gestures.py` and register it
   with the `@rule` decorator. It receives the landmarks and the thresholds and
   returns a bool:

   ```python
   @rule("three_fingers")
   def three_fingers(landmarks, thresholds):
       return lm.extended_fingers(landmarks) == {"index", "middle", "ring"}
   ```

2. Reference it in `config/gestures.yaml`:

   ```yaml
   - rule: three_fingers
     keys: [shift]
     label: "SPRINT"
     color: [0, 180, 180]
   ```

Bindings are checked top to bottom and the first match wins, so put more
specific gestures above more general ones (for example, `open_palm` before
`fist`). The app only ever presses keys that appear in the loaded bindings.

## Docker

The included image is for **validation, not gameplay**. It builds the project,
installs dependencies, and can run the tests and linter in a clean environment.
It cannot control Roblox: sending key events needs a real desktop session and,
on Windows, `pydirectinput`, neither of which is available inside a Linux
container. Webcam passthrough into Docker is also platform-specific and not set
up here.

```bash
docker compose run --rm tests
docker compose run --rm lint
```

Run the actual game controller natively on Windows.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the gesture rules, gesture classification order, YAML config
loading and error handling, and the key-state transitions (using a fake input
backend). They do not touch the webcam or MediaPipe, so they run anywhere.

Lint and type-check:

```bash
ruff check src tests scripts
mypy
```

## Troubleshooting

**Camera won't open / wrong camera.** Try a different `--camera-index`. Make
sure no other app is using the webcam.

**Model download fails.** Check your connection, or download the model manually
from the URL printed in the error and place it at `models/hand_landmarker.task`
(or pass `--model`).

**Gestures are twitchy or misread.** Use even, front-on lighting and hold your
hand upright, palm toward the camera. Raise the detection confidence in
`config.py` / via `RGC_DETECTION_CONFIDENCE`, or tune `thumb_extension` in the
gesture YAML.

**A key seems stuck.** It shouldn't happen — keys are released when a gesture
ends and on exit — but if the app is killed abruptly, tap the key manually. Test
with `--dry-run` outside the game first.

## Limitations

- Recognition is rule-based and assumes a roughly upright, palm-facing hand. It
  is sensitive to camera angle, rotation and lighting, and is not a trained
  classifier.
- One hand is tracked at a time.
- Real key events only work on Windows via `pydirectinput`.
- MediaPipe hand tracking is CPU-friendly but not free; frame rate depends on
  your hardware.

## Future improvements

- A short calibration step to adapt thresholds to the user's hand.
- Optional gesture smoothing over several frames to reduce flicker.
- A small trained classifier as an alternative to the geometric rules.
- Support for combined key presses (for example, forward + jump).

## License

MIT — see [LICENSE](LICENSE).
