import queue
import sys
import time
from pathlib import Path
from typing import Final

import pytest

from t2s.engines import make_engine
from t2s.errors import PlayerExitError
from t2s.monads import io_run, read_reference
from t2s.mpv import (
    MpvEngine,
    make_mpv_engine,
    mpv_engine_close,
    mpv_engine_play,
    mpv_engine_prime,
    mpv_engine_stop_stream,
    mpv_player_arguments,
)
from t2s.pure import StreamCrashed, StreamFinished

FAKE_MPV: Final = Path(__file__).resolve().parent / "fake_mpv.py"


def make_fake_engine() -> MpvEngine:
    return io_run(make_mpv_engine((sys.executable, str(FAKE_MPV))))


def test_mpv_player_arguments_pin_core_audio_on_macos() -> None:
    assert mpv_player_arguments(1.0, darwin=True) == (
        "--idle=yes",
        "--no-terminal",
        "--no-video",
        "--audio-channels=stereo",
        "--audio-format=float",
    )


def test_mpv_player_arguments_omit_core_audio_elsewhere() -> None:
    assert mpv_player_arguments(1.0, darwin=False) == (
        "--idle=yes",
        "--no-terminal",
        "--no-video",
    )


def test_mpv_player_arguments_scale_speed() -> None:
    assert mpv_player_arguments(1.5, darwin=False) == (
        "--idle=yes",
        "--no-terminal",
        "--no-video",
        "--speed=1.5",
    )


def test_mpv_engine_command_uses_player_arguments() -> None:
    engine = io_run(make_engine("mpv", ("/opt/mpv",), speed=1.5))
    assert isinstance(engine, MpvEngine)
    assert engine.command == (
        "/opt/mpv",
        *mpv_player_arguments(1.5, sys.platform == "darwin"),
    )


def test_play_appends_to_running_process_and_reports_finish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "mpv.log"
    monkeypatch.setenv("FAKE_MPV_DELAY", "0.05")
    monkeypatch.setenv("FAKE_MPV_LOG", str(log))
    engine = make_fake_engine()
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    assert engine.events.get(timeout=10) == StreamFinished(0, False)
    assert log.read_text().splitlines() == [str(tmp_path / "a.wav")]
    io_run(mpv_engine_close(engine))


def test_prime_queues_into_running_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "mpv.log"
    monkeypatch.setenv("FAKE_MPV_DELAY", "0.05")
    monkeypatch.setenv("FAKE_MPV_LOG", str(log))
    engine = make_fake_engine()
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    io_run(mpv_engine_prime(engine, 1, tmp_path / "b.wav"))
    assert engine.events.get(timeout=10) == StreamFinished(0, False)
    io_run(mpv_engine_play(engine, 1, tmp_path / "b.wav"))
    assert engine.events.get(timeout=10) == StreamFinished(1, False)
    assert log.read_text().splitlines() == [
        str(tmp_path / "a.wav"),
        str(tmp_path / "b.wav"),
    ]
    io_run(mpv_engine_close(engine))


def test_stop_stream_discards_pending_queue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_MPV_DELAY", "0.2")
    engine = make_fake_engine()
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    io_run(mpv_engine_prime(engine, 1, tmp_path / "b.wav"))
    io_run(mpv_engine_stop_stream(engine))
    with pytest.raises(queue.Empty):
        engine.events.get(timeout=0.5)
    io_run(mpv_engine_close(engine))


def test_process_death_reports_crash_and_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_MPV_DELAY", "5")
    engine = make_fake_engine()
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    state = io_run(read_reference(engine.state))
    session = state.session
    assert session is not None
    session.process.kill()
    event = engine.events.get(timeout=10)
    assert event == StreamCrashed(
        0, PlayerExitError(exit_code=-9, standard_error="mpv exited unexpectedly")
    )
    io_run(mpv_engine_play(engine, 1, tmp_path / "b.wav"))
    assert engine.events.get(timeout=10) == StreamFinished(1, False)
    io_run(mpv_engine_close(engine))


def test_close_quits_the_player_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_MPV_DELAY", "5")
    engine = make_fake_engine()
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    state = io_run(read_reference(engine.state))
    session = state.session
    assert session is not None
    io_run(mpv_engine_close(engine))
    assert session.process.wait(timeout=5) == 0


def test_missing_player_binary_reports_crash(tmp_path: Path) -> None:
    engine = io_run(make_mpv_engine(("/nonexistent/mpv",)))
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    assert engine.events.get(timeout=10) == StreamCrashed(
        0,
        PlayerExitError(
            exit_code=127,
            standard_error="mpv did not start or refused the IPC connection",
        ),
    )
    io_run(mpv_engine_close(engine))


def test_enqueue_after_close_is_silent(tmp_path: Path) -> None:
    engine = io_run(make_mpv_engine((sys.executable, str(FAKE_MPV))))
    io_run(mpv_engine_close(engine))
    io_run(mpv_engine_play(engine, 0, tmp_path / "a.wav"))
    time.sleep(0.1)
    assert engine.events.empty()
