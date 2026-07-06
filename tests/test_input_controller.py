from __future__ import annotations

from roblox_gesture_control.input_controller import DryRunBackend, InputController


class RecordingBackend:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def key_down(self, key: str) -> None:
        self.events.append(("down", key))

    def key_up(self, key: str) -> None:
        self.events.append(("up", key))


def make_controller(keys=("w", "a", "s", "d", "space")):
    backend = RecordingBackend()
    return InputController(keys, backend), backend


def test_press_only_on_change():
    controller, backend = make_controller()
    controller.set_active(["w"])
    controller.set_active(["w"])  # same gesture held: no new events
    assert backend.events == [("down", "w")]
    assert controller.held == frozenset({"w"})


def test_transition_releases_old_and_presses_new():
    controller, backend = make_controller()
    controller.set_active(["w"])
    controller.set_active(["s"])
    assert ("up", "w") in backend.events
    assert ("down", "s") in backend.events
    assert controller.held == frozenset({"s"})


def test_release_all_clears_held_keys():
    controller, backend = make_controller()
    controller.set_active(["w"])
    controller.release_all()
    assert controller.held == frozenset()
    assert backend.events[-1] == ("up", "w")


def test_uncontrolled_keys_are_ignored():
    controller, backend = make_controller(keys=("w",))
    controller.set_active(["w", "q", "esc"])
    assert controller.held == frozenset({"w"})
    assert backend.events == [("down", "w")]


def test_backend_error_does_not_leave_key_marked_held():
    class FailingBackend:
        def key_down(self, key: str) -> None:
            raise RuntimeError("no input device")

        def key_up(self, key: str) -> None:
            pass

    controller = InputController(("w",), FailingBackend())
    controller.set_active(["w"])
    assert controller.held == frozenset()  # press failed, so not tracked as held


def test_dry_run_backend_sends_nothing_real(caplog):
    controller = InputController(("w",), DryRunBackend())
    with caplog.at_level("INFO"):
        controller.set_active(["w"])
    assert controller.held == frozenset({"w"})
    assert any("dry-run" in r.message for r in caplog.records)
