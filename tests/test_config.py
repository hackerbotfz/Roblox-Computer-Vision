from __future__ import annotations

from pathlib import Path

import pytest

from roblox_gesture_control.config import DEFAULT_GESTURES_PATH, AppConfig, apply_env
from roblox_gesture_control.gestures import GestureConfigError, load_classifier

VALID_YAML = """
thresholds:
  thumb_extension: 0.1
bindings:
  - rule: open_palm
    keys: [w]
    label: "FORWARD"
    color: [0, 200, 0]
  - rule: fist
    keys: s
"""


def test_load_shipped_config():
    classifier = load_classifier(DEFAULT_GESTURES_PATH)
    assert classifier.bindings
    assert "w" in classifier.controlled_keys


def test_load_classifier_parses_fields(tmp_path: Path):
    path = tmp_path / "gestures.yaml"
    path.write_text(VALID_YAML)
    classifier = load_classifier(path)

    assert classifier.thresholds.thumb_extension == 0.1
    first = classifier.bindings[0]
    assert first.keys == ("w",)
    assert first.label == "FORWARD"
    # A bare string key is normalised to a one-tuple.
    assert classifier.bindings[1].keys == ("s",)


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(GestureConfigError):
        load_classifier(tmp_path / "nope.yaml")


def test_unknown_rule_raises(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("bindings:\n  - rule: flying_v\n    keys: [w]\n")
    with pytest.raises(GestureConfigError):
        load_classifier(path)


def test_binding_without_keys_raises(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("bindings:\n  - rule: fist\n    keys: []\n")
    with pytest.raises(GestureConfigError):
        load_classifier(path)


def test_env_overrides_defaults():
    config = apply_env(
        AppConfig(),
        {"RGC_CAMERA_INDEX": "2", "RGC_DRY_RUN": "true", "RGC_DETECTION_CONFIDENCE": "0.9"},
    )
    assert config.camera_index == 2
    assert config.dry_run is True
    assert config.detection_confidence == 0.9


def test_env_ignores_unrelated_vars():
    config = apply_env(AppConfig(), {"PATH": "/usr/bin"})
    assert config.camera_index == AppConfig().camera_index
