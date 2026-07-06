"""Key press/release management.

The controller tracks which keys are currently held and only sends events on
change, so a gesture held for many frames results in a single key-down. It also
guarantees every controlled key is released on shutdown to avoid stuck movement
in the game.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Protocol

log = logging.getLogger(__name__)


class KeyBackend(Protocol):
    def key_down(self, key: str) -> None: ...
    def key_up(self, key: str) -> None: ...


class PyDirectInputBackend:
    """Sends real key events via pydirectinput (Windows / DirectX games)."""

    def __init__(self) -> None:
        # Imported lazily so the package still imports on Linux/macOS, where
        # pydirectinput is unavailable and only used for dry-run or tests.
        import pydirectinput

        pydirectinput.PAUSE = 0.0
        self._pdi = pydirectinput

    def key_down(self, key: str) -> None:
        self._pdi.keyDown(key)

    def key_up(self, key: str) -> None:
        self._pdi.keyUp(key)


class DryRunBackend:
    """Logs intended key events without sending them. Safe for testing."""

    def key_down(self, key: str) -> None:
        log.info("[dry-run] key down: %s", key)

    def key_up(self, key: str) -> None:
        log.info("[dry-run] key up: %s", key)


class InputController:
    def __init__(self, controlled_keys: Iterable[str], backend: KeyBackend) -> None:
        self._controlled = frozenset(controlled_keys)
        self._backend = backend
        self._held: set[str] = set()

    def set_active(self, keys: Iterable[str]) -> None:
        """Make exactly `keys` held, pressing and releasing only what changed."""
        desired = set(keys) & self._controlled
        # Snapshot the diffs before mutating; _press/_release update self._held
        # themselves so failed presses never get tracked as held.
        for key in self._held - desired:
            self._release(key)
        for key in desired - self._held:
            self._press(key)

    def release_all(self) -> None:
        for key in list(self._held):
            self._release(key)
        self._held.clear()

    @property
    def held(self) -> frozenset[str]:
        return frozenset(self._held)

    def _press(self, key: str) -> None:
        try:
            self._backend.key_down(key)
            self._held.add(key)
        except Exception:
            log.exception("Failed to press key '%s'", key)

    def _release(self, key: str) -> None:
        try:
            self._backend.key_up(key)
        except Exception:
            log.exception("Failed to release key '%s'", key)
        finally:
            self._held.discard(key)


def build_backend(dry_run: bool) -> KeyBackend:
    if dry_run:
        return DryRunBackend()
    return PyDirectInputBackend()
