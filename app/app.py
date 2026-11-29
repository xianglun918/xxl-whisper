"""Orchestrator: hotkey → recorder → recognizer → paste, driven by the tray.

Thread map: main thread runs the tray loop; the hook threads (keyboard and
mouse) pump Win32 messages; PortAudio runs its own callback thread; the ASR
worker owns the detector + recorder state machine so no locks are needed
around them. Tray-driven control actions live in app.controls.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, assert_never

import numpy as np

from app import __version__, logsafe, native
from app.asr import Recognizer
from app.config import (
    MOUSE_VKS,
    Config,
    config_path,
    hotkey_vk,
    models_root,
    parse_translate_route,
    route_of,
    save_config,
    segmenter_limits,
    take_pending_migration,
    with_overlay_mode,
)
from app.continuous import ContinuousSession, SessionLimits, SessionPorts
from app.controls import Controls, ControlsDeps
from app.delivery import LISTEN_TEXT, DeliveryPorts, UtteranceDelivery
from app.downloader import (
    DownloadError,
    ensure_model,
    ensure_vad_model,
    manual_download_guide,
)
from app.file_output import append_text
from app.file_source import FileTranscribeError, ffmpeg_available, transcribe_file
from app.hotkey_logic import (
    Action,
    Click,
    EndHold,
    HoldClickDetector,
    Press,
    Release,
    StartHold,
    loading_hint_visible,
    push_to_talk_active,
)
from app.menu_spec import TrayCallbacks, TrayState
from app.partial import SubtitleGate
from app.recorder import Recorder
from app.translator import (
    TranslationError,
    Translator,
    has_translatable_text,
    route_text,
)
from app.tray import Tray
from app.update_flow import UpdateFlow, UpdateFlowDeps

log = logging.getLogger(__name__)

_VK_DISABLED: int = 0

#: Usage guide (the landing page doubles as the README).
_HELP_URL: str = "https://xianglun918.github.io/xxl-whisper/"

@dataclass(frozen=True, slots=True)
class KeyTransition:
    pressed: bool
    ts_ms: int


@dataclass(frozen=True, slots=True)
class SetPaused:
    paused: bool


@dataclass(frozen=True, slots=True)
class SetMic:
    name: str


@dataclass(frozen=True, slots=True)
class SetHotkey:
    key: str | int


@dataclass(frozen=True, slots=True)
class CaptureHotkey:
    pass


@dataclass(frozen=True, slots=True)
class SetModel:
    kind: str


@dataclass(frozen=True, slots=True)
class SetDisfluency:
    kind: str


@dataclass(frozen=True, slots=True)
class SetContinuous:
    pass


@dataclass(frozen=True, slots=True)
class SetTranslate:
    pass


@dataclass(frozen=True, slots=True)
class SetTranslateRoute:
    route: str


@dataclass(frozen=True, slots=True)
class SetSystemAudio:
    device_id: str


@dataclass(frozen=True, slots=True)
class SetOverlayOutput:
    mode: str


@dataclass(frozen=True, slots=True)
class SetOutputFile:
    path: str  # "" clears the file output


@dataclass(frozen=True, slots=True)
class InitModel:
    pass


@dataclass(frozen=True, slots=True)
class ModelLoaded:
    """Posted by a background loader once the recognizer is built (or failed).

    ``recognizer`` is None when the download or load failed; ``generation``
    lets the worker discard a stale result after a newer load was requested.
    """

    recognizer: Recognizer | None
    generation: int


type WorkerMsg = (
    KeyTransition
    | SetPaused
    | SetMic
    | SetHotkey
    | CaptureHotkey
    | SetModel
    | SetDisfluency
    | SetContinuous
    | SetTranslate
    | SetTranslateRoute
    | SetSystemAudio
    | SetOverlayOutput
    | SetOutputFile
    | InitModel
    | ModelLoaded
)


class DictationApp:
    """Owns every component; ``run()`` blocks until the user exits the tray."""

    @property
    def _continuous(self) -> bool:
        """True while a live transcript session owns the microphone.

        The session is the single source of truth: there is no second boolean to
        fall out of sync with the threads it describes.
        """
        session = self._session
        return session is not None and session.running

    def __init__(self, config: Config) -> None:
        self._config = config
        self._queue: queue.Queue[WorkerMsg] = queue.Queue()
        self._detector = HoldClickDetector(config.hold_threshold_ms)
        self._indicator = native.indicator.Indicator()
        #: Created lazily: a user who never turns the subtitles on never pays for
        #: a second Tk interpreter.
        self._overlay: Any | None = None
        self._subtitle_gate = SubtitleGate(
            min_interval_s=config.partial_subtitle_ms / 1000
        )
        self._recognizer: Recognizer | None = None
        self._translator: Translator | None = None
        self._recorder: Recorder | None = None
        self._hook: Any | None = None
        self._mouse_hook: Any | None = None
        self._mouse_hook_lock = threading.Lock()
        self._paused = False
        self._ready = False
        self._skip_hold = False
        self._holding = False
        self._hold_confirm_timer: threading.Timer | None = None
        self._model_downloaded = False
        self._model_ready = False
        #: Monotonic generation for recognizer loads; a stale background result
        #: (an older load finishing after a newer one was requested) is ignored.
        self._model_generation = 0
        #: When the current recognizer load started, for the "model ready" log.
        self._model_load_started_at = 0.0
        #: Why the in-flight load was started: "init" / "swap" / "disfluency".
        self._model_load_purpose = ""

        #: One sentence, one delivery: translate once, then subtitle and/or type.
        #: Owns the ASR→translation queue, the emitter thread and the typing
        #: batcher, so "where does this sentence go" has exactly one
        #: implementation instead of one per entry path.
        self._delivery = UtteranceDelivery(
            ports=DeliveryPorts(
                config=lambda: self._config,
                subtitles=self._subtitles,
                overlay_only=self._overlay_only,
                present=self._present,
                translate=self._translate,
                on_no_translator=self._note_missing_translator,
                indicator=self._indicator,
            )
        )
        self._worker_thread: threading.Thread | None = None
        self._started_at: float = time.monotonic()
        #: The live transcript, when 持续听写 is on. Threads, queues and their
        #: join order live inside it; the app only ever sees start/stop/running.
        self._session: ContinuousSession | None = None
        self._stop_event = threading.Event()
        self._tray = Tray(
            callbacks=TrayCallbacks(
                on_exit=self._request_exit,
                on_toggle_pause=lambda: self._tray_click(
                    "pause", lambda: self._queue.put(SetPaused(not self._paused))
                ),
                on_select_mic=lambda name: self._queue.put(SetMic(name=name)),
                on_toggle_autostart=self._on_toggle_autostart,
                on_check_update=lambda: threading.Thread(
                    target=self._updates.manual_check, daemon=True
                ).start(),
                on_select_hotkey=lambda key: self._queue.put(SetHotkey(key=key)),
                on_capture_hotkey=lambda: self._queue.put(CaptureHotkey()),
                on_select_model=lambda kind: self._queue.put(SetModel(kind=kind)),
                on_show_diagnostics=self._show_diagnostics_deferred,
                on_select_disfluency=lambda kind: self._tray_click(
                    f"disfluency:{kind}", lambda: self._queue.put(SetDisfluency(kind=kind))
                ),
                on_toggle_continuous=lambda: self._tray_click(
                    "continuous", lambda: self._queue.put(SetContinuous())
                ),
                on_toggle_translate=lambda: self._tray_click(
                    "translate", lambda: self._queue.put(SetTranslate())
                ),
                on_select_translate_route=self._on_tray_route,
                on_select_overlay_output=lambda mode: self._tray_click(
                    f"overlay-output:{mode}", lambda: self._queue.put(SetOverlayOutput(mode=mode))
                ),
                on_show_help=self._show_help,
                on_select_output_file=self._on_select_output_file,
                on_clear_output_file=self._on_clear_output_file,
                on_transcribe_file=self._on_transcribe_file,
                on_select_system_audio=lambda device_id: self._queue.put(
                    SetSystemAudio(device_id=device_id)
                ),
            ),
            state_provider=self._tray_state,
        )
        self._updates = UpdateFlow(
            UpdateFlowDeps(
                tray=self._tray,
                indicator=self._indicator,
                current_version=__version__,
                on_quit=self._request_exit,
                get_proxy=lambda: self._config.proxy,
            )
        )
        self._controls = Controls(
            ControlsDeps(
                indicator=self._indicator,
                tray=self._tray,
                get_config=lambda: self._config,
                set_config=self._set_config,
                get_hooks=lambda: (self._hook, self._mouse_hook),
                ensure_mouse_hook=self._ensure_mouse_hook,
                get_recorder=lambda: self._recorder,
                rebuild_recorder=self._rebuild_recorder,
                release_recognizer=self._release_recognizer,
                models_root=models_root(),
                num_threads=lambda: self._config.num_threads,
                language=lambda: self._config.language,
            )
        )

    def run(self) -> None:
        self._recorder = Recorder(
            device_name=self._config.mic,
            on_stream_error=lambda msg: log.warning("%s", msg),
            source=self._config.audio_source,
        )
        vk = hotkey_vk(self._config.hotkey)
        self._hook = native.hotkey.HotkeyHook(
            vk=_VK_DISABLED if vk in MOUSE_VKS else vk,
            on_transition=self._on_transition,
            disarmed_prompt=self._show_loading_prompt,
        )
        self._hook.start_and_wait()
        if vk in MOUSE_VKS:
            self._mouse_hook = self._new_mouse_hook(vk)
            self._mouse_hook.start_and_wait()
        self._worker_thread = threading.Thread(
            target=self._worker, daemon=True, name="asr-worker"
        )
        self._worker_thread.start()
        self._delivery.start(self._stop_event)
        # Model download + load run on the worker so the tray is responsive
        # immediately and Exit can abort an in-flight download.
        self._queue.put(InitModel())
        if self._config.overlay_enabled:
            self._ensure_overlay()  # honour the switch persisted from last run
        self._ready = True
        self._updates.start_watcher(self._config.check_updates)
        log.info(
            "ready: hotkey=%s mic=%r model=%s (loading)",
            self._config.hotkey,
            self._config.mic,
            self._config.model,
        )
        threading.Thread(
            target=native.util.prompt_permissions, daemon=True, name="permissions-prompt"
        ).start()
        try:
            self._tray.run()
        finally:
            self._teardown()

    # -- wiring callbacks (foreign threads) ---------------------------------

    def _on_transition(self, pressed: bool) -> None:
        """Prewarm the capture on the hook thread, then let the worker decide.

        The worker may still be decoding the previous sentence (that decode used
        to run 0.2-3.5 s on the same thread), and every millisecond spent
        queueing here is speech that never reaches the model — the classic
        "第二句开头被吞掉". Only the stream start moves off the worker: the
        press/click/hold decision stays serialised on the worker.
        """
        self._prewarm_capture(pressed)
        self._queue.put(
            KeyTransition(pressed=pressed, ts_ms=time.perf_counter_ns() // 1_000_000)
        )

    def _prewarm_capture(self, pressed: bool) -> None:
        """Start recording the instant the hotkey goes down (hook thread)."""
        if not pressed or self._paused or self._continuous:
            return
        if self._recorder is None or not self._model_ready:
            return
        try:
            self._recorder.start()
        except Exception:
            log.exception("press: capture prewarm failed")

    def _on_model_progress(self, filename: str, downloaded: int, total: int) -> None:
        self._model_downloaded = True
        pct = downloaded / total if total else 0.0
        self._indicator.progress(pct, f"下载模型 {filename}")

    def _on_vad_progress(self, filename: str, downloaded: int, total: int) -> None:
        pct = downloaded / total if total else 0.0
        self._indicator.progress(pct, f"下载 VAD {filename}")

    def _on_toggle_autostart(self) -> None:
        native.util.set_autostart(not native.util.autostart_enabled())
        self._tray.refresh_menu()

    def _request_exit(self) -> None:
        """Stop the tray loop immediately; run() then tears the process down.

        Runs on the tray menu thread. Stops the icon directly (rather than
        routing through the worker, which may be blocked downloading) so Exit
        always interrupts whatever the app is doing.
        """
        self._stop_event.set()
        self._tray.stop()

    def _tray_state(self) -> TrayState:
        # The config goes in whole: the menu reads what it needs from it, so a new
        # setting cannot be forgotten here (the old flat state copied nine values
        # and quietly disagreed when one was missed).
        return TrayState(
            config=self._config,
            ready=self._ready,
            paused=self._paused,
            continuous=self._continuous,
            autostart=native.util.autostart_enabled(),
            translator_ready=self._translator is not None,
        )

    def _set_config(self, config: Config) -> None:
        self._config = config
        save_config(config_path(), config)

    def _rebuild_recorder(self, name: str) -> Recorder:
        if self._recorder is not None:
            self._recorder.close()
        self._recorder = Recorder(
            device_name=name,
            on_stream_error=lambda msg: log.warning("%s", msg),
            source=self._config.audio_source,
        )
        session = self._session
        if session is not None:
            session.reconnect()  # keep the live transcript on the new device
        return self._recorder

    def _show_diagnostics(self) -> None:
        self._controls.show_diagnostics()

    def _show_help(self) -> None:
        """Open the usage guide in the default browser; fall back to a dialog."""
        try:
            webbrowser.open(_HELP_URL)
        except Exception:
            log.exception("help: opening the guide failed")
            native.util.show_info(f"使用说明请访问：\n{_HELP_URL}")

    def _show_diagnostics_deferred(self) -> None:
        """Show diagnostics after the tray menu closes.

        A modal MessageBox shown inline from the menu handler races the menu's
        own popup loop (a Windows reentrancy), leaving the dialog unresponsive
        to clicks. A short delay on a worker thread sidesteps it.
        """
        threading.Thread(target=self._delayed_diagnostics, daemon=True).start()

    def _delayed_diagnostics(self) -> None:
        time.sleep(0.2)
        self._controls.show_diagnostics()

    # -- worker thread -------------------------------------------------------

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            message = self._queue.get()
            try:
                self._dispatch(message)
            except Exception:
                log.exception("worker failed on %r", message)
                self._indicator.update("出错了，详见日志")
                self._tray.notify("语音处理出错，详见日志")

    def _on_key_transition(self, pressed: bool, ts_ms: int) -> None:
        if not push_to_talk_active(continuous=self._continuous):
            # Continuous dictation owns the mic: the key is swallowed so it cannot
            # toggle CapsLock, but it must not start a recording either.
            return
        event = Press(timestamp_ms=ts_ms) if pressed else Release(timestamp_ms=ts_ms)
        action = self._detector.feed(event)
        if action is not None:
            self._handle(action)

    def _dispatch(self, message: WorkerMsg) -> None:  # noqa: C901, PLR0912 - flat message table
        if not isinstance(message, KeyTransition):
            log.info("worker: %s", type(message).__name__)
        match message:
            case KeyTransition(pressed=pressed, ts_ms=ts):
                self._on_key_transition(pressed=pressed, ts_ms=ts)
            case SetPaused(paused=paused):
                self._set_paused(paused)
            case SetMic(name=name):
                self._controls.swap_mic(name)
            case SetHotkey(key=key):
                self._controls.swap_hotkey(key)
                self._skip_hold = False
            case CaptureHotkey():
                self._controls.start_key_capture(self._on_captured_vk)
            case SetModel(kind=kind):
                self._swap_model(kind)
            case SetDisfluency(kind=kind):
                self._set_disfluency(kind)
            case SetContinuous():
                self._toggle_continuous()
            case SetTranslate():
                self._toggle_translate()
            case SetTranslateRoute(route=route):
                self._set_translate_route(route)
            case SetSystemAudio(device_id=device_id):
                self._controls.swap_system_audio(device_id)
            case SetOverlayOutput(mode=mode):
                self._set_overlay_output(mode)
            case SetOutputFile(path=path):
                self._set_output_file(path)
            case InitModel():
                self._init_model()
            case ModelLoaded(recognizer=recognizer, generation=generation):
                self._on_model_loaded(recognizer, generation)
            case unreachable:
                assert_never(unreachable)

    def _set_paused(self, paused: bool) -> None:
        """Toggle pause; in continuous mode the live pill follows it."""
        if paused:
            self._flush_typing()  # don't strand a half-typed sentence while paused
        self._paused = paused
        self._tray.refresh_menu()  # pystray caches the menu; re-render the check
        if self._continuous:
            if paused:
                self._indicator.hide()
            else:
                self._indicator.listen(LISTEN_TEXT)
        log.info("paused=%s", paused)

    def _handle(self, action: Action) -> None:
        match action:
            case StartHold():
                if self._paused or self._recorder is None or not self._model_ready:
                    self._skip_hold = True
                    # The hook thread prewarmed the capture on key-down; nobody
                    # else will stop it, and the buffer would keep growing (and
                    # the next hold would ship stale audio to the model).
                    if self._recorder is not None:
                        self._recorder.stop()
                    return
                self._skip_hold = False
                self._holding = True
                self._recorder.start()  # capture from the first instant
                self._arm_hold_confirm()  # only a hold past the threshold confirms
                log.info("press: buffering; hold not yet confirmed")
            case Click():
                self._cancel_hold_confirm()
                was_holding = self._holding
                self._holding = False
                if was_holding and self._recorder is not None:
                    self._recorder.stop()  # discard the click's buffer
                self._indicator.hide()
                self._skip_hold = False
                log.info("click: discarded buffer, passing the tap through")
                vk = hotkey_vk(self._config.hotkey)
                if vk in MOUSE_VKS:
                    native.io.tap_mouse_x(vk)
                else:
                    native.io.tap_key(vk)
            case EndHold(duration_ms=duration):
                self._cancel_hold_confirm()
                self._holding = False
                log.info("hold: ended after %d ms", duration)
                self._finish_hold()
            case unreachable:
                assert_never(unreachable)

    def _arm_hold_confirm(self) -> None:
        """Show the recording bar only once the press survives the threshold."""
        self._hold_confirm_timer = threading.Timer(
            self._config.hold_threshold_ms / 1000, self._on_hold_confirmed
        )
        self._hold_confirm_timer.daemon = True
        self._hold_confirm_timer.start()

    def _cancel_hold_confirm(self) -> None:
        if self._hold_confirm_timer is not None:
            self._hold_confirm_timer.cancel()
            self._hold_confirm_timer = None

    def _on_hold_confirmed(self) -> None:
        """Timer thread: a press held past the threshold is a real hold."""
        if self._holding and not self._subtitles():
            self._indicator.show("● 正在听…")

    def _finish_hold(self) -> None:
        if self._skip_hold:
            self._skip_hold = False
            return
        recognizer, recorder = self._recognizer, self._recorder
        if recognizer is None or recorder is None:
            return
        audio = recorder.stop()
        if audio is None:
            log.info("hold: capture missing or under 300 ms — nothing to decode")
            self._indicator.hide()
            return
        log.info(
            "hold: captured %d samples (%.1f s), rms=%.4f",
            audio.shape[0],
            audio.shape[0] / 16_000,
            float(np.sqrt(np.mean(audio**2))),
        )
        if not self._subtitles():
            self._indicator.update("识别中…")
        text = recognizer.transcribe(audio)
        log.info("asr: %s", logsafe.describe_text(text))
        if text:
            self._delivery.deliver_now(text)
        else:
            self._indicator.hide()

    def _release_recognizer(self) -> None:
        """Drop the recognizer so a new model never overlaps it in memory.

        Called by :class:`~app.controls.Controls` immediately before it builds
        the replacement, so the swap's peak is one model instead of two
        (~1.25 GB -> one). The continuous decode threads re-read
        ``self._recognizer`` per decode and skip while it is ``None``, so they
        simply idle across the short rebuild window; a decode already holding
        the old reference finishes on it and lets it go.
        """
        self._recognizer = None

    def _swap_model(self, kind: str) -> None:
        """Commit the choice, then download + build the new model off the worker.

        The hooks are disarmed and the old recognizer is dropped up front (so the
        peak stays one model); push-to-talk shows the loading prompt until the
        loader finishes and ``_on_model_loaded`` re-arms.
        """
        if not self._controls.commit_model(kind):
            return  # no-op, or unknown kind
        if self._hook is not None:
            self._hook.set_armed(False)
        if self._mouse_hook is not None:
            self._mouse_hook.set_armed(False)
        self._indicator.show("切换模型中…")
        self._start_recognizer_load(kind, purpose="swap")

    def _set_disfluency(self, kind: str) -> None:
        """Commit the disfluency choice; rebuild off-worker only when it matters.

        Only Fun-ASR-Nano honours the smoothing prompt, so SenseVoice/Whisper
        switches are a config-only no-op; the rebuild runs on a loader thread
        so the worker keeps serving hotkey / continuous-dictation messages.
        """
        if not self._controls.commit_disfluency(kind):
            return
        if self._hook is not None:
            self._hook.set_armed(False)
        if self._mouse_hook is not None:
            self._mouse_hook.set_armed(False)
        self._indicator.show("切换语义顺滑…")
        self._start_recognizer_load(self._config.model, purpose="disfluency")

    def _init_model(self) -> None:
        """Kick off the recognizer download + load on a background thread.

        The worker must stay responsive: downloading + loading a 1 GB model
        takes seconds, and doing it inline here used to stall every other
        message (持续听写 / 翻译 / 暂停…) behind it. The loader posts a
        ``ModelLoaded`` event back to the queue when it finishes.
        """
        if not self._model_downloaded:
            self._indicator.show("正在加载识别模型…（首次约 3–10 秒）")
        self._start_recognizer_load(self._config.model, purpose="init")

    def _start_recognizer_load(self, kind: str, *, purpose: str) -> None:
        """Download + build the recognizer off the worker; return immediately.

        Config-dependent inputs are snapshotted here (on the worker) so the
        loader thread never reads a config that the worker is mutating.
        """
        generation = self._model_generation + 1
        self._model_generation = generation
        self._model_load_purpose = purpose
        self._model_load_started_at = time.monotonic()
        num_threads = self._config.num_threads
        language = self._config.language
        disfluency = self._config.disfluency
        proxy = self._config.proxy

        def load() -> None:
            recognizer: Recognizer | None = None
            try:
                files = ensure_model(
                    kind, models_root(), self._on_model_progress, proxy=proxy
                )
                recognizer = Recognizer(
                    files=files,
                    num_threads=num_threads,
                    language=language,
                    disfluency=disfluency,
                )
            except DownloadError as exc:
                log.warning("model download failed: %s", exc)
                guide = manual_download_guide(kind, models_root())
                native.util.show_info(f"模型自动下载失败：{exc.reason}\n\n{guide}")
            except Exception:
                log.exception("recognizer load failed for %s", kind)
            self._queue.put(ModelLoaded(recognizer=recognizer, generation=generation))

        threading.Thread(target=load, daemon=True, name="recognizer-load").start()

    def _on_model_loaded(self, recognizer: Recognizer | None, generation: int) -> None:
        """Finish a recognizer load: commit it, re-arm, and run the right tail."""
        if generation != self._model_generation:
            log.info(
                "model load: discarding stale result (generation %d, current %d)",
                generation,
                self._model_generation,
            )
            return
        purpose = self._model_load_purpose
        self._recognizer = recognizer
        if recognizer is None:
            # A failed load must leave the app disarmed (the hotkey stays
            # native) so a retry can succeed; re-arming now would swallow the
            # hotkey while dictation has no model to run.
            log.warning("model load failed (purpose=%s)", purpose)
            self._indicator.flash("模型加载失败，请切换其他模型", 4000)
            return
        self._model_ready = True
        self._set_hooks_armed()
        if purpose == "init":
            self._finish_initial_load()
        elif purpose == "swap":
            self._indicator.flash("模型已切换", 1200)
        else:  # disfluency
            self._indicator.flash("语义顺滑已切换", 1200)

    def _finish_initial_load(self) -> None:
        """Startup-only tail, run on the worker once the first model is ready."""
        elapsed = time.monotonic() - self._model_load_started_at
        log.info(
            "model ready: %s (%.1f s, startup total %.1f s)",
            self._config.model,
            elapsed,
            time.monotonic() - self._started_at,
        )
        if self._config.translate:
            # Lazy: the NMT model is only fetched/loaded when the user has
            # translation on; load it off the worker so it never blocks dictation.
            self._start_translator_load()
        if self._model_downloaded:
            self._indicator.flash("模型下载完成，可以开始使用了", 4000)
            self._tray.notify("模型下载完成，可以开始使用了", title="xxl-whisper")
        elif self._subtitles():
            self._indicator.hide()  # the subtitle bar owns the screen from here
        else:
            self._indicator.flash("就绪：可以开始说话了", 2000)
        # An upgraded config file is news the user needs once: which version it
        # came from, which keys were renamed, and where the old copy lives.
        migration = take_pending_migration()
        if migration is not None:
            self._indicator.flash(migration.describe(), 6000)
            self._tray.notify(migration.describe(), title="配置已升级")
        if self._config.continuous:  # honour the persisted mode from last run
            # Deferred: launching while Windows is still bringing up the audio
            # endpoint made the stream fail to open, leaving the mode "on" but
            # deaf until the user toggled it off and on again.
            threading.Timer(1.0, self._resume_continuous).start()

    def _start_translator_load(self, route: str | None = None) -> None:
        """Load/download the translator on a background thread (non-blocking)."""
        threading.Thread(
            target=self._load_translator_worker,
            args=(route,),
            daemon=True,
            name="translator-load",
        ).start()

    def _load_translator_worker(self, route: str | None) -> None:
        """Background: build the translator; publish it only on success."""
        try:
            translator = self._controls.build_translator(
                route=route, disable_on_failure=False
            )
        except Exception:
            log.exception("translator load failed (route=%s)", route)
            translator = None
        if translator is None:
            return
        self._translator = translator
        self._tray.refresh_menu()
        log.info("translator ready (route=%s)", route_of(self._config))

    # -- translation ------------------------------------------------------------

    def _toggle_translate(self) -> None:
        """Tray switch for local NMT: load on enable (off-worker), drop on disable."""
        enabled = self._controls.toggle_translate()
        if enabled:
            self._translator = None  # no stale direction may translate meanwhile
            self._indicator.show("正在加载翻译模型…")
            self._start_translator_load()
        else:
            self._translator = None
        self._tray.refresh_menu()
        self._indicator.flash(
            "离线翻译：已开启" if enabled else "离线翻译：已关闭", 2000
        )
        log.info("translate enabled=%s", enabled)

    def _tray_click(self, name: str, action: Callable[[], None]) -> None:
        """Log a tray click before dispatching it.

        Named ``_tray_click`` and not ``_tray``: ``self._tray`` holds the Tray
        instance, and an instance attribute shadows a method of the same name —
        calling it then fails with "'Tray' object is not callable".

        The log is the only way to tell "the click never reached the app" (menu
        wiring) from "the click was applied but had no visible effect" (state).
        """
        log.info("tray: %s", name)
        self._ensure_worker_alive()
        action()

    def _ensure_worker_alive(self) -> None:
        """Restart the worker thread if it died.

        Every menu switch is dispatched through the worker queue, so a dead
        worker makes the whole menu look broken: clicks are accepted, logged,
        and never acted on. The loop catches per-message exceptions, but a failure
        at start-up (model init, native call) can still take the thread down.
        """
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            return
        log.error("worker thread is not running; restarting it")
        self._worker_thread = threading.Thread(
            target=self._worker, daemon=True, name="asr-worker"
        )
        self._worker_thread.start()
        self._indicator.flash("后台线程已重启（上次异常退出，详见日志）", 4000)

    def _on_tray_route(self, route: str) -> None:
        """Tray thread: log the click, then hand it to the worker."""
        log.info("tray: route action fired %r", route)
        self._queue.put(SetTranslateRoute(route=route))

    def _set_translate_route(self, route: str) -> None:
        """Switch 中→英 / 英→中 / 日→中.

        Two-phase on purpose, because each direction is a different ~245 MB
        model:

        1. commit the choice and refresh the menu **immediately** — the tick mark
           must move on click, not minutes later when a download finishes;
        2. load/download the model on a background thread. Subtitle output keeps
           working meanwhile (untranslated), and if the model cannot be fetched
           the route is rolled back with a notification instead of silently
           disabling translation.
        """
        log.info("tray: translate route clicked %r (current=%s)", route, route_of(self._config))
        wanted = parse_translate_route(route)
        if wanted is None:
            self._indicator.flash(f"未知的翻译方向：{route}", 2500)
            log.warning("tray: unknown route %r", route)
            return
        previous = route_of(self._config)
        if wanted == previous:
            self._indicator.flash(f"翻译方向已是 {route_text(wanted)}", 1800)
            return
        self._flush_typing()  # let the in-flight sentence use the old translator
        previous_language = self._config.language
        if not self._controls.set_translate_route(wanted):
            return
        # A 日→… route pins the recogniser language. The *running* recognizer
        # keeps its old language until it is rebuilt, and SenseVoice decoding
        # Japanese as Chinese produces gibberish that the translator then
        # faithfully translates ("translation is completely wrong").
        if self._config.language != previous_language:
            rebuilt = self._controls.rebuild_recognizer()
            if rebuilt is not None:
                self._recognizer = rebuilt
                log.info(
                    "recognizer rebuilt for language=%s (route %s)",
                    self._config.language,
                    wanted,
                )
            else:
                log.warning("recognizer rebuild failed; language stays %s", previous_language)
        self._tray.refresh_menu()  # tick moves now, not after the download
        if not self._config.translate:
            self._indicator.flash(
                f"翻译方向记为 {route_text(wanted)}（翻译未开，开启后生效）", 3000
            )
            return
        self._translator = None  # no stale direction may translate meanwhile
        self._indicator.flash(f"正在加载 {route_text(wanted)} 模型…", 3000)
        threading.Thread(
            target=self._load_route_model,
            args=(wanted, previous),
            daemon=True,
            name="route-load",
        ).start()

    def _load_route_model(self, wanted: str, previous: str | None) -> None:
        """Background: fetch/load the new direction; roll back when it fails."""
        log.info("route-load: loading %s", wanted)
        translator: Translator | None = None
        try:
            translator = self._controls.build_translator(
                route=wanted, disable_on_failure=False
            )
        except Exception:
            log.exception("route-load: failed for %s", wanted)
        if translator is not None:
            self._translator = translator
            self._indicator.flash(f"翻译方向：{route_text(wanted)}", 2000)
            log.info("route-load: %s ready", wanted)
            return
        # Roll back so the tray never shows a direction the app cannot run.
        reason = f"{route_text(wanted)} 模型不可用，已回退"
        log.warning("route-load: %s unavailable; rolling back to %s", wanted, previous)
        if previous is not None:
            self._controls.set_translate_route(previous)
        self._tray.refresh_menu()
        self._tray.notify(f"{route_text(wanted)} 模型下载/加载失败，翻译方向已回退")
        self._indicator.flash(reason, 4000)

    # -- subtitle overlay ------------------------------------------------------

    def _overlay_style(self) -> Any:  # noqa: ANN401 - platform overlay style is dynamic
        """Map the flat config onto the overlay's window style."""
        return native.overlay.build_style(self._config)

    def _ensure_overlay(self) -> Any | None:  # noqa: ANN401 - see above
        """Start the subtitle window on first use; None when it cannot exist.

        A headless/no-Tk environment must not break dictation: the switch is
        turned back off in the config so the tray and the next start agree.
        """
        if not self._config.overlay_enabled:
            return None
        if self._overlay is None:
            overlay = native.overlay.Overlay(
                self._overlay_style(),
                work_area=native.io.active_monitor_work_area,
                fullscreen_owner=native.io.exclusive_fullscreen_owner_active,
            )
            if not overlay.available:
                self._config = replace(self._config, overlay_enabled=False)
                self._set_config(self._config)  # one writer, one write
                self._tray.notify("上屏字幕不可用（缺少图形环境），已关闭")
                self._tray.refresh_menu()
                return None
            self._overlay = overlay
        return self._overlay

    def _set_overlay_output(self, mode: str) -> None:
        """Choose where text goes: 只上屏 / 上屏+打字 / 只打字.

        This single choice also decides whether the bar exists: "只打字" means no
        subtitle window. An earlier design had a separate "开启上屏字幕" switch
        next to these three, which let the menu contradict itself — you could be
        "上屏开启" and still pick "只打字（无字幕）".
        """
        if mode not in ("type", "screen", "both") or mode == self._config.overlay_output:
            return
        self._flush_typing()  # the sentence in flight belongs to the old mode
        wants_bar = mode != "type"
        self._config = with_overlay_mode(self._config, mode)
        self._set_config(self._config)  # one writer, one write
        if wants_bar:
            self._ensure_overlay()
            if not self._config.translate:
                # Subtitles without translation are legitimate (pure dictation),
                # but a user switching to subtitles for a foreign film expects
                # translated lines — say it out loud instead of showing source.
                self._indicator.flash("已开字幕，但离线翻译未开启：目前显示原文", 4000)
                self._tray.notify("字幕已开，但离线翻译未开启，将显示原文", title="xxl-whisper")
            elif self._translator is None:
                self._translator = self._controls.build_translator()
        elif self._overlay is not None:
            self._overlay.clear()
        self._tray.refresh_menu()
        log.info(
            "overlay mode=%s bar=%s translate=%s translator=%s route=%s",
            mode,
            wants_bar,
            self._config.translate,
            type(self._translator).__name__ if self._translator is not None else "none",
            route_of(self._config),
        )

    def _set_output_file(self, path: str) -> None:
        """Set or clear the parallel file output for transcribed text."""
        if path == self._config.output_file:
            return
        self._set_config(replace(self._config, output_file=path))
        self._tray.refresh_menu()
        self._indicator.flash(
            "输出到文件：已开启" if path else "输出到文件：已关闭", 2000
        )
        log.info("output file=%s", path or "(off)")

    def _on_select_output_file(self) -> None:
        """Ask for a file, then hand the path to the worker to persist."""
        path = native.util.save_file_dialog()
        if path:
            self._queue.put(SetOutputFile(path=path))

    def _on_clear_output_file(self) -> None:
        """Turn off the file output."""
        self._queue.put(SetOutputFile(path=""))
    def _on_transcribe_file(self) -> None:
        """Pick a file and transcribe it off the worker thread.

        The decode + ASR run on a dedicated thread: a long recording must never
        stall the worker that the hotkey and continuous dictation depend on.
        ffmpeg is only asked for here, right before the feature is used.
        """
        if not ffmpeg_available():
            lines = (
                "文件转写需要 ffmpeg（用于音频/视频解码）。",
                "",
                "请先安装 ffmpeg：",
                "• macOS：终端执行 brew install ffmpeg",
                "• Windows：https://ffmpeg.org/download.html",
                "",
                "装好后重新点击「转写文件…」即可。",
            )
            native.util.show_info("\n".join(lines))
            return
        path = native.util.open_file_dialog()
        if not path:
            return
        recognizer = self._recognizer
        if recognizer is None:
            self._indicator.flash("识别模型未就绪，请稍后再试", 3000)
            return
        self._indicator.show("转写中…")
        threading.Thread(
            target=self._transcribe_file_worker, args=(path, recognizer), daemon=True
        ).start()

    def _transcribe_file_worker(self, path: str, recognizer: Recognizer) -> None:
        """Decode and transcribe one file, then put the text on the clipboard."""
        try:
            text = transcribe_file(path, recognizer)
        except FileTranscribeError as exc:
            self._indicator.hide()
            log.warning("file transcription failed: %s", exc)
            native.util.show_info(f"转写失败：{exc}")
            return
        except Exception:
            self._indicator.hide()
            log.exception("file transcription failed: %s", path)
            native.util.show_info("转写失败（详见日志）")
            return
        self._indicator.hide()
        if not text:
            self._indicator.flash("未识别到语音内容", 3000)
            return
        native.io.set_clipboard_text(text)
        notice = f"转写完成（{len(text)} 字），已复制到剪贴板"
        output_file = self._config.output_file
        if output_file:
            if self._append_transcript_to_output(output_file, text):
                notice = f"{notice}，并写入 {Path(output_file).name}"
            else:
                notice = f"{notice}；写入文件失败"
        self._tray.notify(notice)
        self._indicator.flash("转写完成", 2000)

    def _append_transcript_to_output(self, path: str, text: str) -> bool:
        """Append one finished file transcript to the output file.

        Mirrors the dictation path: file output is best effort, so a failed
        write is logged and reported in the tray notice instead of raising.
        """
        try:
            append_text(path, text)
        except OSError:
            log.warning("file transcription output failed: %s", path)
            return False
        return True

    def _present(self, text: str, translated: str) -> None:
        """Push one finished utterance to the subtitle bar (no-op when off)."""
        overlay = self._overlay
        if overlay is None or not self._config.overlay_enabled:
            return
        self._subtitle_gate.reset()  # the finished sentence replaces the preview
        overlay.push(text, translated)

    def _overlay_only(self) -> bool:
        """Return True when the user wants the subtitles instead of typing."""
        return self._config.overlay_enabled and self._config.overlay_output == "screen"

    def _subtitles(self) -> bool:
        """Return True when the subtitle bar is one of the outputs."""
        return self._config.overlay_enabled and self._config.overlay_output != "type"

    def _translate(self, text: str) -> tuple[str, bool]:
        """Run local MT once per utterance.

        Returns ``(translation, attempted)``: ``attempted`` is False when there
        was nothing to do (MT off, no model loaded, nothing translatable), which
        is what separates "silently skipped" from "tried and failed" for the
        caller's diagnostic flash.
        """
        translator = self._translator
        if translator is None or not self._config.translate or not has_translatable_text(text):
            return "", False
        if not self._subtitles():
            # The bar already shows the in-progress line; a sticky "翻译中…" pill
            # on top of it is just noise, and it never clears on its own.
            self._indicator.update("翻译中…")
        started = time.monotonic()
        try:
            translated = translator.translate(text)
        except TranslationError as exc:
            log.warning("translate failed: %s", exc.reason)
            translated = ""
        except Exception:
            log.exception("translate failed unexpectedly")
            translated = ""
        elapsed = time.monotonic() - started
        log.info(
            "translate: %.3f s (%s)",
            elapsed,
            logsafe.describe_pair(text, translated),
        )
        return translated, True

    # -- continuous dictation -------------------------------------------------

    def _toggle_continuous(self) -> None:
        """Tray switch for always-on VAD-gated dictation (持续听写)."""
        if self._continuous:
            self._stop_continuous()
        else:
            self._start_continuous()
            # The session owns its own audio watchdog: it reports "confirmed" or
            # "never started" through the ports, so nothing is left to verify here.
        self._tray.refresh_menu()  # pystray caches the menu; re-render the check

    def _start_continuous(self) -> None:
        """Fetch the VAD model, then hand the session its limits and ports.

        Runs on the worker thread. A download failure is reported like a model
        download (manual guide) and re-raised so the worker's generic handler
        surfaces the "出错了" indicator.
        """
        # One cadence for every continuous session: short segments are fine
        # because typing re-joins them (app.type_batcher) while subtitles want
        # them short. Push-to-talk never reaches this code.
        # Subtitle mode force-cuts every few seconds; typing-only keeps long,
        # complete utterances (a cut mid-word corrupts the typed sentence).
        min_silence_ms, max_speech_ms = segmenter_limits(self._config)
        limits = SessionLimits(
            min_silence_ms=min_silence_ms,
            max_speech_ms=max_speech_ms,
            threshold=self._config.vad_threshold,
            min_speech_ms=self._config.vad_min_speech_ms,
            num_threads=self._config.num_threads,
        )
        self._delivery.reconfigure(
            window_s=self._config.typing_merge_ms / 1000,
            max_chars=self._config.typing_merge_chars,
        )
        log.info(
            "continuous: mode=%s min_silence=%dms max_speech=%dms typing_merge=%dms/%dchars",
            "subtitles" if self._subtitles() else "typing",
            min_silence_ms,
            max_speech_ms,
            self._config.typing_merge_ms,
            self._config.typing_merge_chars,
        )
        self._cancel_hold_confirm()
        if self._holding and self._recorder is not None:
            self._recorder.stop()  # discard a hold that was in progress
            self._holding = False
        try:
            vad_path = ensure_vad_model(
                models_root(), self._on_vad_progress, proxy=self._config.proxy
            )
        except DownloadError as exc:
            log.warning("VAD download failed: %s", exc)
            guide = manual_download_guide("vad", models_root())
            native.util.show_info(f"VAD 模型自动下载失败：{exc.reason}\n\n{guide}")
            raise
        session = ContinuousSession(
            vad_path=vad_path, limits=limits, ports=self._session_ports()
        )
        # Publish the session *before* its threads exist: ``_continuous`` is
        # derived from it, and the audio watchdog (started inside ``start()``)
        # may give up and call back into ``_stop_continuous``. Assigning after
        # ``start()`` would leave a window where the workers run while the app
        # still reports "off" and owns no session to stop.
        self._session = session
        try:
            session.start()
        except Exception:
            self._session = None
            raise
        self._persist_continuous(enabled=True)
        self._set_hooks_armed()  # disarmed: the key stays native, presses ignored
        if self._subtitles():
            self._indicator.hide()  # the subtitle bar carries the state instead
        else:
            self._indicator.flash_listen("持续听写已开启", LISTEN_TEXT, 1500)
        log.info("continuous: on")

    def _stop_continuous(self) -> None:
        """Stop the session, then hand the microphone back to push-to-talk."""
        self._flush_typing()
        session = self._session
        self._session = None
        if session is not None:
            session.stop()
        self._persist_continuous(enabled=False)
        self._set_hooks_armed()
        self._indicator.hide()  # leave live mode; the pulse loop is cancelled
        log.info("continuous: off")

    def _resume_continuous(self) -> None:
        """Auto-start continuous dictation from the persisted mode."""
        if self._continuous or self._stop_event.is_set():
            return
        log.info("startup: resuming continuous dictation")
        try:
            self._start_continuous()
        except Exception:
            log.exception("startup: could not resume continuous dictation")
            self._persist_continuous(enabled=False)
            self._tray.refresh_menu()
            self._indicator.flash("持续听写启动失败（详见日志）", 4000)

    def _session_ports(self) -> SessionPorts:
        """Wire the session to the app without handing it the app itself."""
        return SessionPorts(
            stop_event=self._stop_event,
            recognizer=lambda: self._recognizer,
            indicator=self._indicator,
            emit_queue=self._delivery,
            subtitles=self._subtitles,
            paused=lambda: self._paused,
            on_partial_text=self._offer_partial_subtitle,
            on_utterance_delivered=self._delivery.announce_delivered,
            on_audio_confirmed=self._tray.refresh_menu,
            on_audio_never_started=self._on_audio_never_started,
            start_sink=self._start_capture_sink,
            stop_sink=self._stop_capture_sink,
            blocks_delivered=self._blocks_delivered,
        )

    def _start_capture_sink(self, blocks: queue.Queue[np.ndarray]) -> None:
        if self._recorder is not None:
            self._recorder.start_sink(blocks)

    def _stop_capture_sink(self) -> None:
        if self._recorder is not None:
            self._recorder.stop_sink()

    def _blocks_delivered(self) -> int:
        recorder = self._recorder
        return 0 if recorder is None else recorder.blocks_delivered

    def _on_audio_never_started(self) -> None:
        """Close the switch so it never lies about working."""
        self._stop_continuous()
        self._tray.refresh_menu()
        self._tray.notify("持续听写没能启动（麦克风/系统声音未就绪），已自动关闭")
        self._indicator.flash("音频没起来，已关闭持续听写；可再点一次开启", 5000)

    def _persist_continuous(self, *, enabled: bool) -> None:
        """Remember the mode so a restart resumes it (mirrors 语义顺滑)."""
        if self._config.continuous != enabled:
            self._set_config(replace(self._config, continuous=enabled))

    def _offer_partial_subtitle(self, text: str) -> None:
        """Translate the still-being-spoken sentence and show it as a preview.

        Throttled by :class:`~app.partial.SubtitleGate` (change + growth + one
        refresh per interval): a partial decode arrives several times a second
        and each translation competes with the recogniser for the same CPU.
        """
        if not self._config.partial_subtitle:
            return
        overlay = self._overlay
        if overlay is None or not self._subtitles():
            return
        offered = self._subtitle_gate.offer(text, time.monotonic())
        if offered is None:
            return
        translated = ""
        if self._config.translate:
            translated, _attempted = self._translate(offered)
        overlay.push_provisional(offered, translated)
        log.info(
            "partial subtitle: %d chars translated=%s", len(offered), bool(translated)
        )

    def _note_missing_translator(self) -> None:
        """Say why a subtitle line is the source text, once per sentence.

        Delivery asks this before every translation. A healthy setup says
        nothing; a missing model says so here, which is the third place the
        degraded path shows up (tray status line, one-off notice, this log line).
        """
        if self._translator is not None:
            return
        log.info(
            "subtitles: no translator (translate=%s route=%s) -> source only",
            self._config.translate,
            route_of(self._config),
        )

    def _flush_typing(self) -> None:
        """Ask the emitter to type anything it is holding (safe from any thread)."""
        self._delivery.submit_flush()

    def _set_hooks_armed(self) -> None:
        """Arm the hooks once the model is ready so dictation can suppress keys.

        While the model loads the hooks stay disarmed (CapsLock is native) so a
        click toggles caps even though the worker is busy decoding.

        Continuous dictation stays *disarmed*: the key then behaves natively, so
        CapsLock still toggles caps while a live transcript is running. What must
        not happen is "hold to talk", and that is dropped a layer above in
        ``_on_key_transition``; the misleading "model loading" pill is silenced
        in ``_show_loading_prompt``.
        """
        armed = self._model_ready and not self._continuous
        if self._hook is not None:
            self._hook.set_armed(armed)
        if self._mouse_hook is not None:
            self._mouse_hook.set_armed(armed)

    def _new_mouse_hook(self, vk: int) -> Any:  # noqa: ANN401 - platform backend
        return native.mousehook.MouseHook(
            vk=vk,
            on_transition=self._on_transition,
            disarmed_prompt=self._show_loading_prompt,
        )

    def _ensure_mouse_hook(self, vk: int) -> bool:
        """Install the mouse hook the first time a mouse button is chosen.

        The low-level hook sees every mouse event, so installing it while the
        hotkey is a keyboard key would tax every cursor movement. Returns False
        when Windows refuses the hook; the caller then keeps the old hotkey.
        """
        with self._mouse_hook_lock:
            if self._mouse_hook is not None:
                self._mouse_hook.retarget(vk)
                return True
            hook = self._new_mouse_hook(vk)
            try:
                hook.start_and_wait()
            except native.mousehook.MouseHookError as exc:
                log.warning("mouse hook install failed: %s", exc)
                return False
            hook.set_armed(self._model_ready and not self._continuous)
            self._mouse_hook = hook
            return True

    def _show_loading_prompt(self, show: bool) -> None:
        """Hook-thread callback: hint that dictation is not ready yet.

        Runs while the hooks are disarmed (model loading / switching) so a
        hold does not feel like a dead key. During continuous dictation nothing
        is loading — the key is simply native — so the pill must stay quiet.
        The indicator facade is thread-safe.
        """
        if not loading_hint_visible(continuous=self._continuous):
            return  # continuous: the key is simply native, leave the pill alone
        if show:
            self._indicator.show("模型加载中…请稍候")
        else:
            self._indicator.hide()

    def _on_captured_vk(self, vk: int) -> None:
        """Hook-thread callback: route the captured key through the worker."""
        if vk == native.ESCAPE_VK:
            self._indicator.hide()
            return
        self._queue.put(SetHotkey(key=vk))

    def _teardown(self) -> None:
        log.info("shutting down")
        self._flush_typing()
        self._stop_event.set()
        self._cancel_hold_confirm()
        self._updates.stop()
        session = self._session
        self._session = None
        if session is not None:
            session.stop()  # detaches the sink and joins the workers, in order
        self._delivery.stop()  # types the last half-sentence before the pill dies
        if self._delivery.pending:
            log.info(
                "shutdown: %d finished sentence(s) still queued, %d dropped in total",
                self._delivery.pending,
                self._delivery.dropped,
            )
        if self._hook is not None:
            self._hook.set_armed(False)
            self._hook.stop()
        if self._mouse_hook is not None:
            self._mouse_hook.set_armed(False)
            self._mouse_hook.stop()
        if self._recorder is not None:
            self._recorder.close()
        if self._overlay is not None:
            self._overlay.quit()
        self._indicator.quit()
