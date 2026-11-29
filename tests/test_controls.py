"""Hotkey switching installs the mouse hook only when a mouse button is chosen."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.controls import Controls, ControlsDeps

from app import controls as controls_module


class _FakeHook:
    def __init__(self) -> None:
        self.vk: int | None = None

    def retarget(self, vk: int) -> None:
        self.vk = vk


class _FakeIndicator:
    def __init__(self) -> None:
        self.flashes: list[str] = []

    def flash(self, text: str, _ms: int = 0) -> None:
        self.flashes.append(text)


class _FakeTray:
    def __init__(self) -> None:
        self.refreshed = 0

    def refresh_menu(self) -> None:
        self.refreshed += 1


@dataclass
class _Config:
    hotkey: str | int = "caps_lock"


def _deps(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ensure_result: bool = True,
) -> tuple[ControlsDeps, SimpleNamespace]:
    """Build deps around one keyboard hook and an optional lazy mouse hook."""
    monkeypatch.setattr(controls_module, "MOUSE_VKS", frozenset({5, 6}))
    monkeypatch.setattr(
        controls_module,
        "hotkey_vk",
        lambda key: key if isinstance(key, int) else {"f2": 0x71}.get(key, 0),
    )
    monkeypatch.setattr(
        controls_module,
        "native",
        SimpleNamespace(io=SimpleNamespace(key_name=lambda _vk: "Mouse X1")),
    )
    kb = _FakeHook()
    mouse: _FakeHook | None = None
    ensured: list[int] = []
    config = _Config()

    def ensure(vk: int) -> bool:
        nonlocal mouse
        ensured.append(vk)
        if not ensure_result:
            return False
        if mouse is None:
            mouse = _FakeHook()
        return True

    state = SimpleNamespace(
        kb=kb,
        mouse=lambda: mouse,
        ensured=ensured,
        set_config=[],
        indicator=_FakeIndicator(),
        tray=_FakeTray(),
    )

    deps = ControlsDeps(
        indicator=state.indicator,
        tray=state.tray,
        get_config=lambda: config,
        set_config=state.set_config.append,
        get_hooks=lambda: (kb, mouse),
        ensure_mouse_hook=ensure,
        get_recorder=lambda: None,
        rebuild_recorder=lambda _name: None,
        release_recognizer=lambda: None,
        models_root=Path(),
        num_threads=lambda: 4,
        language=lambda: "zh",
    )
    return deps, state


def test_switch_to_mouse_installs_and_retargets_the_mouse_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deps, state = _deps(monkeypatch)
    Controls(deps).swap_hotkey(5)

    assert state.ensured == [5]
    assert state.kb.vk == 0  # keyboard hook stops intercepting
    mouse = state.mouse()
    assert mouse is not None
    assert mouse.vk == 5
    assert state.set_config[-1].hotkey == 5
    assert state.tray.refreshed == 1


def test_switch_to_keyboard_never_installs_the_mouse_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deps, state = _deps(monkeypatch)
    Controls(deps).swap_hotkey("f2")

    assert state.ensured == []
    assert state.mouse() is None
    assert state.kb.vk == 0x71
    assert state.set_config[-1].hotkey == "f2"


def test_failed_mouse_hook_keeps_the_current_hotkey(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deps, state = _deps(monkeypatch, ensure_result=False)
    Controls(deps).swap_hotkey(5)

    assert state.ensured == [5]
    assert state.set_config == []
    assert state.kb.vk is None
    assert state.mouse() is None
    assert state.tray.refreshed == 0
    assert "鼠标热键不可用" in state.indicator.flashes[-1]
