from __future__ import annotations

import pytest

from roblox_gesture_control import gestures
from roblox_gesture_control import landmarks as lm
from roblox_gesture_control.gestures import GestureBinding, GestureClassifier, Thresholds, get_rule

from .conftest import make_hand

T = Thresholds()


def test_finger_extended_uses_vertical_position():
    hand = make_hand(extended={"index"})
    assert lm.finger_extended(hand, lm.INDEX_TIP, lm.INDEX_PIP)
    assert not lm.finger_extended(hand, lm.MIDDLE_TIP, lm.MIDDLE_PIP)


def test_extended_fingers_reports_names():
    hand = make_hand(extended={"index", "middle"})
    assert lm.extended_fingers(hand) == {"index", "middle"}


@pytest.mark.parametrize(
    "rule_name, hand, expected",
    [
        ("open_palm", make_hand({"index", "middle", "ring", "pinky"}, thumb_out=False), True),
        ("open_palm", make_hand({"index", "middle", "ring", "pinky"}, thumb_out=True), False),
        ("thumb_only", make_hand(set(), thumb_out=True), True),
        ("thumb_only", make_hand({"index"}, thumb_out=True), False),
        ("fist", make_hand(set(), thumb_out=False), True),
        ("index_only", make_hand({"index"}), True),
        ("index_only", make_hand({"index", "middle"}), False),
        ("index_and_middle", make_hand({"index", "middle"}), True),
    ],
)
def test_rules(rule_name, hand, expected):
    assert get_rule(rule_name)(hand, T) is expected


def test_get_rule_unknown_raises():
    with pytest.raises(KeyError):
        get_rule("does_not_exist")


def _binding(rule_name: str, keys: tuple[str, ...]) -> GestureBinding:
    return GestureBinding(
        rule=rule_name, keys=keys, label=rule_name, color=(0, 0, 0), predicate=get_rule(rule_name)
    )


def test_classifier_returns_first_match_in_order():
    # fist and thumb_only both need zero extended fingers; order must decide.
    classifier = GestureClassifier(
        [_binding("thumb_only", ("space",)), _binding("fist", ("s",))], T
    )
    assert classifier.classify(make_hand(set(), thumb_out=True)).keys == ("space",)
    assert classifier.classify(make_hand(set(), thumb_out=False)).keys == ("s",)


def test_classifier_returns_none_when_nothing_matches():
    classifier = GestureClassifier([_binding("index_only", ("a",))], T)
    assert classifier.classify(make_hand({"index", "middle"})) is None


def test_controlled_keys_is_union_of_bindings():
    classifier = GestureClassifier(
        [_binding("open_palm", ("w",)), _binding("fist", ("s",))], T
    )
    assert classifier.controlled_keys == frozenset({"w", "s"})


def test_rule_names_are_unique():
    # Re-registering an existing name should fail loudly.
    with pytest.raises(ValueError):
        gestures.rule("fist")(lambda landmarks, thresholds: True)
