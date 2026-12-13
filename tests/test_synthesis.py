import os
import sys
import time
import wave
from pathlib import Path
from typing import Final

import pytest
from conftest import wait_until

import t2s.synthesis as synthesis
from t2s.errors import GapSilenceError, SaySynthesisError
from t2s.monads import io_run
from t2s.pure import cache_key, prefetch_window
from t2s.synthesis import (
    SayPlan,
    SynthesisFailed,
    SynthesisWorker,
    clear_failure,
    ensure,
    make_worker,
    path_for,
    prune_cache,
    run_say,
    set_cursor,
    start_worker,
    stop_worker,
)

FAKE_SAY: Final = Path(__file__).resolve().parent / "fake_say.py"


def spawn_worker(
    tmp_path: Path,
    paragraphs: list[str],
    ahead: int = 3,
    gap_milliseconds: int = 0,
    cache_name: str = "cache",
) -> tuple[SynthesisWorker, Path]:
    cache_keys = [cache_key(("LEI16@22050",), paragraph) for paragraph in paragraphs]
    cache = tmp_path / cache_name
    cache.mkdir(parents=True, exist_ok=True)
    worker = io_run(
        make_worker(
            paragraphs,
            cache_keys,
            cache,
            SayPlan(command=(sys.executable, str(FAKE_SAY))),
            ahead=ahead,
            gap_milliseconds=gap_milliseconds,
        )
    )
    io_run(start_worker(worker))
    return worker, cache


def rendered_path(worker: SynthesisWorker, index: int) -> Path:
    rendered = io_run(ensure(worker, index))
    assert isinstance(rendered, Path)
    return rendered


def wav_frames(path: Path) -> int:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes()


def test_append_gap_silence_extends_the_audio(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x01\x02" * 800)
    assert io_run(synthesis.append_gap_silence(path, 300)) is None
    with wave.open(str(path), "rb") as wav:
        assert wav.getnframes() == 800 + 2400
        assert wav.readframes(800) == b"\x01\x02" * 800
        assert wav.readframes(2400) == b"\x00\x00" * 2400


def test_append_gap_silence_reports_unreadable_audio(tmp_path: Path) -> None:
    error = io_run(synthesis.append_gap_silence(tmp_path / "missing.wav", 300))
    assert isinstance(error, GapSilenceError)


def test_worker_bakes_gap_silence_into_rendered_audio(tmp_path: Path) -> None:
    paragraphs = ["only paragraph"]
    plain_worker, _ = spawn_worker(tmp_path, paragraphs, cache_name="plain")
    gapped_worker, _ = spawn_worker(
        tmp_path, paragraphs, gap_milliseconds=300, cache_name="gapped"
    )
    try:
        io_run(set_cursor(plain_worker, 0))
        io_run(set_cursor(gapped_worker, 0))
        plain_frames = wav_frames(rendered_path(plain_worker, 0))
        gapped_frames = wav_frames(rendered_path(gapped_worker, 0))
        assert gapped_frames == plain_frames + 2400
    finally:
        io_run(stop_worker(plain_worker))
        io_run(stop_worker(gapped_worker))


def test_prefetch_window_spans_cursor_through_cursor_plus_ahead() -> None:
    assert prefetch_window(0, 2, 8) == (0, 1, 2)
    assert prefetch_window(5, 2, 8) == (5, 6, 7)
    assert prefetch_window(7, 2, 8) == (7,)
    assert prefetch_window(6, 2, 8) == (6, 7)
    assert prefetch_window(0, 0, 3) == (0,)
    assert prefetch_window(0, 3, 0) == ()
    assert prefetch_window(0, -1, 3) == ()


def test_worker_prefetches_only_the_window(tmp_path: Path) -> None:
    paragraphs = [f"paragraph number {index}" for index in range(8)]
    worker, _ = spawn_worker(tmp_path, paragraphs, ahead=2)
    try:
        io_run(set_cursor(worker, 0))
        assert rendered_path(worker, 0).exists()
        assert wait_until(
            lambda: all(path_for(worker, index).exists() for index in (1, 2))
        )
        assert not path_for(worker, 3).exists()
        io_run(set_cursor(worker, 5))
        assert wait_until(
            lambda: all(path_for(worker, index).exists() for index in (5, 6, 7))
        )
        assert not path_for(worker, 4).exists()
    finally:
        io_run(stop_worker(worker))


def test_failure_then_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_SAY_FAIL_TEXT", "jinx")
    paragraphs = ["fine one", "jinxed paragraph", "fine two"]
    worker, _ = spawn_worker(tmp_path, paragraphs, ahead=3)
    try:
        io_run(set_cursor(worker, 0))
        assert rendered_path(worker, 0).exists()
        failed = io_run(ensure(worker, 1))
        assert isinstance(failed, SynthesisFailed)
        io_run(clear_failure(worker, 1))
        monkeypatch.delenv("FAKE_SAY_FAIL_TEXT")
        assert rendered_path(worker, 1).exists()
    finally:
        io_run(stop_worker(worker))


def test_one_shot_signal_crash_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SAY_CRASH_ONCE_TEXT", "jinx")
    monkeypatch.setenv("FAKE_SAY_ATTEMPT_MARKER", str(tmp_path / "attempt"))
    paragraphs = ["fine one", "jinxed paragraph", "fine two"]
    worker, _ = spawn_worker(tmp_path, paragraphs, ahead=3)
    try:
        io_run(set_cursor(worker, 0))
        assert rendered_path(worker, 0).exists()
        assert rendered_path(worker, 1).exists()
        assert rendered_path(worker, 2).exists()
    finally:
        io_run(stop_worker(worker))


def test_persistent_signal_crash_fails_the_paragraph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SAY_CRASH_TEXT", "jinx")
    paragraphs = ["fine one", "jinxed paragraph", "fine two"]
    worker, _ = spawn_worker(tmp_path, paragraphs, ahead=3)
    try:
        io_run(set_cursor(worker, 0))
        assert rendered_path(worker, 0).exists()
        failed = io_run(ensure(worker, 1))
        assert isinstance(failed, SynthesisFailed)
        assert isinstance(failed.error, SaySynthesisError)
        assert failed.error.exit_code < 0
    finally:
        io_run(stop_worker(worker))


def test_hung_say_is_killed_and_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SAY_STALL_TEXT", "jinx")
    monkeypatch.setenv("FAKE_SAY_ATTEMPT_MARKER", str(tmp_path / "attempt"))
    monkeypatch.setattr(synthesis, "say_timeout_seconds", lambda paragraph: 0.3)
    paragraphs = ["fine one", "jinxed paragraph", "fine two"]
    worker, _ = spawn_worker(tmp_path, paragraphs, ahead=3)
    try:
        io_run(set_cursor(worker, 0))
        assert rendered_path(worker, 0).exists()
        assert rendered_path(worker, 1).exists()
        assert rendered_path(worker, 2).exists()
    finally:
        io_run(stop_worker(worker))


def test_prune_evicts_oldest_and_removes_parts(tmp_path: Path) -> None:
    cache = tmp_path / "c"
    cache.mkdir()
    old = cache / "a.wav"
    new = cache / "b.wav"
    part = cache / "c.wav.part"
    old.write_bytes(b"x" * 300)
    new.write_bytes(b"y" * 100)
    part.write_bytes(b"z")
    past = time.time() - 10_000
    os.utime(old, (past, past))

    io_run(prune_cache(cache, limit_megabytes=200 / 1024 / 1024))

    assert not old.exists()
    assert new.exists()
    assert not part.exists()


def test_prune_zero_limit_keeps_everything(tmp_path: Path) -> None:
    cache = tmp_path / "c"
    cache.mkdir()
    (cache / "a.wav").write_bytes(b"x" * 5000)
    io_run(prune_cache(cache, limit_megabytes=0))
    assert (cache / "a.wav").exists()


def test_missing_backend_binary_becomes_a_synthesis_error(tmp_path: Path) -> None:
    error = io_run(run_say(("/nonexistent/say",), "hello", tmp_path / "hello.part"))
    assert isinstance(error, SaySynthesisError)
    assert error.exit_code == 127
    assert "No such file or directory" in error.standard_error
