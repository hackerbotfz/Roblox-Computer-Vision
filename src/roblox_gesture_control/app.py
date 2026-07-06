"""Application loop and command-line entry point."""

from __future__ import annotations

import argparse
import logging
import time

import cv2

from . import __version__
from .camera import Camera, CameraError
from .config import AppConfig, apply_env
from .gestures import GestureConfigError, load_classifier
from .input_controller import InputController, build_backend
from .logging_config import configure_logging
from .mediapipe_detector import HandDetector, extract_landmarks
from .model_manager import ModelDownloadError, ensure_model
from .overlay import render

log = logging.getLogger(__name__)

_FPS_WINDOW = 30
_MAX_READ_FAILURES = 10


def build_config(args: argparse.Namespace) -> AppConfig:
    config = apply_env(AppConfig())
    if args.camera_index is not None:
        config.camera_index = args.camera_index
    if args.config is not None:
        config.gestures_path = args.config
    if args.model is not None:
        config.model_path = args.model
    if args.dry_run:
        config.dry_run = True
    if args.no_overlay:
        config.overlay_enabled = False
    if args.debug:
        config.debug = True
    return config


def run(config: AppConfig) -> int:
    classifier = load_classifier(config.gestures_path)
    controlled = classifier.controlled_keys
    log.info("Loaded %d gesture bindings; controlling keys: %s",
             len(classifier.bindings), ", ".join(sorted(controlled)) or "(none)")

    model_path = ensure_model(config.model_path, config.model_url)
    controller = InputController(controlled, build_backend(config.dry_run))

    if config.dry_run:
        log.info("Dry-run mode: gestures are detected but no keys are sent.")

    frame_times: list[float] = []
    fps = 0.0
    last_timestamp_ms = -1
    read_failures = 0

    log.info("Starting. Show your hand to the webcam; press Q in the window to quit.")

    try:
        with Camera(
            config.camera_index, config.capture_width, config.capture_height, config.target_fps
        ) as camera, HandDetector(
            model_path,
            config.detection_confidence,
            config.presence_confidence,
            config.tracking_confidence,
        ) as detector:
            while True:
                frame = camera.read()
                if frame is None:
                    read_failures += 1
                    log.warning("Frame read failed (%d/%d).", read_failures, _MAX_READ_FAILURES)
                    controller.release_all()
                    if read_failures >= _MAX_READ_FAILURES:
                        log.error("Camera stopped responding. Exiting.")
                        return 1
                    time.sleep(config.no_hand_timeout)
                    continue
                read_failures = 0
                rgb, bgr = frame

                # VIDEO mode needs strictly increasing timestamps; clamp so two
                # frames within the same millisecond still advance the clock.
                timestamp_ms = max(last_timestamp_ms + 1, int(time.perf_counter() * 1000))
                last_timestamp_ms = timestamp_ms

                result = detector.detect(rgb, timestamp_ms)
                landmarks = extract_landmarks(result)

                if landmarks is None:
                    controller.release_all()
                    binding = None
                else:
                    binding = classifier.classify(landmarks)
                    controller.set_active(binding.keys if binding else ())

                fps = _update_fps(frame_times)

                if config.overlay_enabled:
                    render(bgr, result, binding, controller.held, fps)
                    cv2.imshow("Roblox Gesture Control", bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        log.info("Q pressed. Exiting.")
                        break
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        controller.release_all()
        cv2.destroyAllWindows()
        log.info("All keys released. Done.")

    return 0


def _update_fps(frame_times: list[float]) -> float:
    frame_times.append(time.perf_counter())
    if len(frame_times) > _FPS_WINDOW:
        frame_times.pop(0)
    if len(frame_times) < 2:
        return 0.0
    return (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="roblox-gesture-control",
        description="Control Roblox movement with webcam hand gestures.",
    )
    parser.add_argument("--camera-index", type=int, help="Webcam index (default 0).")
    parser.add_argument("--config", type=_path, help="Path to the gesture YAML file.")
    parser.add_argument("--model", type=_path, help="Path to the hand_landmarker.task model.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Detect gestures without sending key events."
    )
    parser.add_argument("--no-overlay", action="store_true", help="Disable the preview window.")
    parser.add_argument("--debug", action="store_true", help="Verbose logging.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


def _path(value: str):
    from pathlib import Path

    return Path(value)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config(args)
    configure_logging(config.debug)

    if not config.overlay_enabled and not config.dry_run:
        log.warning("Overlay disabled: quit with Ctrl+C (there is no window to press Q in).")

    try:
        return run(config)
    except (CameraError, GestureConfigError, ModelDownloadError) as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
