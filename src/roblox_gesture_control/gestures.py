"""Gesture rules and the mapping from gestures to key bindings.

Gesture rules are small predicates registered by name. A YAML file (see
config/gestures.yaml) references those names and attaches keys, an overlay
label, and a colour. This keeps recognition logic in Python where it can be
tested, while letting users rebind gestures without touching the code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import landmarks as lm


@dataclass(frozen=True)
class Thresholds:
    """Tunable numbers used by the gesture rules."""

    thumb_extension: float = 0.08


Predicate = Callable[[lm.HandLandmarks, Thresholds], bool]

_RULES: dict[str, Predicate] = {}


def rule(name: str) -> Callable[[Predicate], Predicate]:
    """Register a gesture predicate under a name usable from YAML."""

    def register(func: Predicate) -> Predicate:
        if name in _RULES:
            raise ValueError(f"Gesture rule '{name}' is already registered.")
        _RULES[name] = func
        return func

    return register


def get_rule(name: str) -> Predicate:
    try:
        return _RULES[name]
    except KeyError:
        known = ", ".join(sorted(_RULES)) or "(none)"
        raise KeyError(f"Unknown gesture rule '{name}'. Registered rules: {known}") from None


# --- Built-in gesture rules -------------------------------------------------
# Add a new rule by writing a predicate here and decorating it with @rule(...).


@rule("open_palm")
def open_palm(landmarks: lm.HandLandmarks, thresholds: Thresholds) -> bool:
    return lm.count_extended_fingers(landmarks) == 4 and not lm.thumb_extended(
        landmarks, thresholds.thumb_extension
    )


@rule("thumb_only")
def thumb_only(landmarks: lm.HandLandmarks, thresholds: Thresholds) -> bool:
    return lm.count_extended_fingers(landmarks) == 0 and lm.thumb_extended(
        landmarks, thresholds.thumb_extension
    )


@rule("fist")
def fist(landmarks: lm.HandLandmarks, thresholds: Thresholds) -> bool:
    return lm.count_extended_fingers(landmarks) == 0


@rule("index_only")
def index_only(landmarks: lm.HandLandmarks, thresholds: Thresholds) -> bool:
    return lm.extended_fingers(landmarks) == {"index"}


@rule("index_and_middle")
def index_and_middle(landmarks: lm.HandLandmarks, thresholds: Thresholds) -> bool:
    return lm.extended_fingers(landmarks) == {"index", "middle"}


# --- Bindings ---------------------------------------------------------------


@dataclass(frozen=True)
class GestureBinding:
    rule: str
    keys: tuple[str, ...]
    label: str
    color: tuple[int, int, int]
    predicate: Predicate


class GestureConfigError(ValueError):
    """Raised when the gesture YAML is missing fields or references bad rules."""


class GestureClassifier:
    """Returns the first binding whose rule matches the current landmarks."""

    def __init__(self, bindings: list[GestureBinding], thresholds: Thresholds) -> None:
        self.bindings = bindings
        self.thresholds = thresholds

    def classify(self, landmarks: lm.HandLandmarks) -> GestureBinding | None:
        for binding in self.bindings:
            if binding.predicate(landmarks, self.thresholds):
                return binding
        return None

    @property
    def controlled_keys(self) -> frozenset[str]:
        """Every key the loaded bindings can press, and nothing else."""
        return frozenset(key for binding in self.bindings for key in binding.keys)


def _binding_from_dict(entry: dict[str, Any]) -> GestureBinding:
    try:
        rule_name = entry["rule"]
        keys = entry["keys"]
    except (KeyError, TypeError) as exc:
        raise GestureConfigError(f"Binding is missing required fields: {entry!r}") from exc

    if isinstance(keys, str):
        keys = [keys]
    if not keys:
        raise GestureConfigError(f"Binding '{rule_name}' has no keys.")

    color = tuple(entry.get("color", (180, 180, 180)))
    if len(color) != 3:
        raise GestureConfigError(f"Binding '{rule_name}' colour must be [B, G, R].")

    return GestureBinding(
        rule=rule_name,
        keys=tuple(keys),
        label=entry.get("label", rule_name),
        color=color,  # type: ignore[arg-type]
        predicate=get_rule(rule_name),
    )


def load_classifier(path: Path) -> GestureClassifier:
    """Load thresholds and bindings from a YAML file."""
    if not path.exists():
        raise GestureConfigError(f"Gesture config not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    threshold_data = data.get("thresholds", {})
    thresholds = Thresholds(
        thumb_extension=float(threshold_data.get("thumb_extension", Thresholds.thumb_extension))
    )

    raw_bindings = data.get("bindings")
    if not raw_bindings:
        raise GestureConfigError(f"No bindings defined in {path}")

    try:
        bindings = [_binding_from_dict(entry) for entry in raw_bindings]
    except KeyError as exc:  # unknown rule name
        raise GestureConfigError(str(exc)) from exc

    return GestureClassifier(bindings, thresholds)
