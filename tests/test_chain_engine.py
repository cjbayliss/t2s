import queue
import time
from dataclasses import replace
from pathlib import Path

from t2s.app import App, restart_if_stalled
from t2s.engines import (
    StreamEngine,
    default_data_format,
    detect_output_rate,
    engine_current_index,
    engine_play,
    engine_prime,
    engine_stop_stream,
    make_engine,
    make_stream_engine,
    pull,
    stream_stalled,
)
from t2s.errors import AudioLoadError, SimulatedDeviceError
from t2s.monads import IO, io, io_run, modify_reference
from t2s.mpv import MpvEngine
from t2s.pure import (
    AppState,
    EngineEvent,
    StreamChained,
    StreamCrashed,
    StreamFinished,
    StreamState,
    cache_key,
    frames_to_bytes,
    gap_bytes,
    stream_play,
)
from t2s.synthesis import SayPlan, make_worker, path_for


def read_raw(engine: StreamEngine, path: Path) -> IO[bytes]:
    return io(path.read_bytes)


def make_raw_engine(
    chunk_bytes: int = 1102, gap_milliseconds: int = 0, fail_at: int = 0
) -> StreamEngine:
    return io_run(
        make_stream_engine(
            load=read_raw,
            chunk_bytes=chunk_bytes,
            gap_milliseconds=gap_milliseconds,
            fail_at=fail_at,
        )
    )


def test_stream_transitions_are_pure() -> None:
    initial = StreamState()
    played = stream_play(initial, 0, Path("a.raw"), b"\x01\x02")
    assert initial == StreamState()
    assert played.current_index == 0
    assert played.data == b"\x01\x02" and played.data_position == 0


def make_wav(tmp_path: Path, name: str, payload: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(payload)
    return path


def drain(engine: StreamEngine, count: int) -> list[bytes]:
    chunks = pull(engine)
    return [io_run(next(chunks)) for _ in range(count)]


def pop_event(engine: StreamEngine) -> EngineEvent | None:
    try:
        return engine.events.get_nowait()
    except queue.Empty:
        return None


def events(engine: StreamEngine) -> list[EngineEvent]:
    collected: list[EngineEvent] = []
    while (event := pop_event(engine)) is not None:
        collected.append(event)
    return collected


def test_zero_gap_chain(tmp_path: Path) -> None:
    first = make_wav(tmp_path, "a.raw", b"\x01\x02" * 3)
    second = make_wav(tmp_path, "b.raw", b"\x03\x04" * 2)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, first))
    io_run(engine_prime(engine, 1, second))

    chunks = drain(engine, 5)

    assert b"".join(chunks) == (b"\x01\x02" * 3) + b"\x03\x04" * 2
    assert events(engine) == [StreamFinished(0, True), StreamChained(1)]
    assert io_run(engine_current_index(engine)) == 1


def test_unchained_end_goes_silent(tmp_path: Path) -> None:
    only = make_wav(tmp_path, "a.raw", b"\x01\x02" * 2)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, only))

    chunks = drain(engine, 4)

    assert chunks[:2] == [b"\x01\x02", b"\x01\x02"]
    assert chunks[2:] == [b"\x00\x00", b"\x00\x00"]
    assert events(engine) == [StreamFinished(0, False)]
    assert io_run(engine_current_index(engine)) is None


def test_stop_stream_and_replay(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 4)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, data))

    first = drain(engine, 1)
    io_run(engine_stop_stream(engine))
    assert io_run(engine_current_index(engine)) is None

    io_run(engine_play(engine, 0, data))
    again = drain(engine, 4)
    assert b"".join(again) == b"\x01\x02" * 4
    assert first == [b"\x01\x02"]


def test_fresh_play_is_not_stalled(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 4)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, data))

    assert not io_run(stream_stalled(engine, 0.05))
    drain(engine, 1)
    assert not io_run(stream_stalled(engine, 0.05))


def test_frozen_progress_is_stalled(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 4)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, data))

    io_run(
        modify_reference(
            engine.cell,
            lambda cell: replace(cell, progress_at=time.monotonic() - 1.0),
        )
    )
    assert io_run(stream_stalled(engine, 0.05))
    drain(engine, 1)
    assert not io_run(stream_stalled(engine, 0.05))


def test_idle_stream_is_never_stalled(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 2)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, data))
    io_run(engine_stop_stream(engine))

    io_run(
        modify_reference(
            engine.cell,
            lambda cell: replace(cell, progress_at=time.monotonic() - 1.0),
        )
    )
    assert io_run(engine_current_index(engine)) is None
    assert not io_run(stream_stalled(engine, 0.05))


def make_watchdog_app(engine: StreamEngine, tmp_path: Path) -> App:
    paragraphs = ("paragraph one",)
    keys = (cache_key(("LEI16@22050",), paragraphs[0]),)
    worker = io_run(
        make_worker(paragraphs, keys, tmp_path / "cache", SayPlan(command=("true",)))
    )
    (tmp_path / "cache").mkdir()
    return App(
        paragraphs=paragraphs,
        start_index=0,
        width=72,
        use_ansi=False,
        key_source=None,
        synthesis_worker=worker,
        engine=engine,
        stall_timeout_seconds=0.05,
    )


def test_stall_watchdog_replays_current_paragraph(tmp_path: Path) -> None:
    engine = make_raw_engine(chunk_bytes=2)
    app = make_watchdog_app(engine, tmp_path)
    data = tmp_path / "a.raw"
    data.write_bytes(b"\x01\x02" * 4)
    rendered = path_for(app.synthesis_worker, 0)
    data.replace(rendered)
    io_run(engine_play(engine, 0, rendered))
    state = AppState(index=0, paragraph_count=1, mode="playing")

    io_run(
        modify_reference(
            engine.cell,
            lambda cell: replace(cell, progress_at=time.monotonic() - 1.0),
        )
    )
    restarted = io_run(restart_if_stalled(app, state))

    assert restarted.had_errors
    assert restarted.mode == "playing"
    assert io_run(engine_current_index(app.engine)) == 0


def test_live_playback_is_left_alone(tmp_path: Path) -> None:
    app = make_watchdog_app(make_raw_engine(chunk_bytes=2), tmp_path)
    data = tmp_path / "a.raw"
    data.write_bytes(b"\x01\x02" * 4)
    rendered = path_for(app.synthesis_worker, 0)
    data.replace(rendered)
    io_run(engine_play(app.engine, 0, rendered))
    state = AppState(index=0, paragraph_count=1, mode="playing")

    untouched = io_run(restart_if_stalled(app, state))

    assert untouched is state


def test_fail_start_simulates_device_error(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 2)
    engine = make_raw_engine(chunk_bytes=2, fail_at=1)
    io_run(engine_play(engine, 0, data))
    chunks = drain(engine, 2)
    assert chunks == [b"\x00\x00", b"\x00\x00"]
    assert engine.events.get_nowait() == StreamCrashed(0, SimulatedDeviceError())
    assert io_run(engine_current_index(engine)) is None


def test_fail_at_counts_starts_not_paragraphs(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 2)
    engine = make_raw_engine(chunk_bytes=2, fail_at=1)
    io_run(engine_play(engine, 0, data))
    drain(engine, 1)
    engine.events.get_nowait()

    io_run(engine_play(engine, 0, data))
    chunks = drain(engine, 2)
    assert b"".join(chunks) == b"\x01\x02" * 2
    assert events(engine) == []


def test_prime_without_chain_is_ignored(tmp_path: Path) -> None:
    first_wav = make_wav(tmp_path, "a.raw", b"\x01\x02")
    third_wav = make_wav(tmp_path, "c.raw", b"\x05\x06")
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, first_wav))
    io_run(engine_prime(engine, 2, third_wav))
    drain(engine, 3)
    engine_events = events(engine)
    assert not any(isinstance(event, StreamChained) for event in engine_events)
    assert any(isinstance(event, StreamFinished) for event in engine_events)


def test_frames_to_bytes_and_gap_bytes() -> None:
    assert frames_to_bytes(10, 1) == 20
    assert frames_to_bytes(10, 2) == 40
    assert gap_bytes(0, 22050, 1) == 0
    assert gap_bytes(2, 22050, 1) == 88
    assert gap_bytes(2, 48000, 1) == 192
    assert gap_bytes(1, 44100, 2) == 176


def test_gap_bytes_matches_engine_math() -> None:
    assert gap_bytes(2, 22050, 1) == round(2 * 22050 / 1000) * 2


def test_detect_output_rate() -> None:
    rate = io_run(detect_output_rate())
    assert isinstance(rate, int) and 8000 <= rate <= 384000
    assert io_run(detect_output_rate()) == rate


def test_default_data_format_matches_device() -> None:
    rate = io_run(detect_output_rate())
    assert io_run(default_data_format()) == f"LEI16@{rate}"


def test_prime_missing_file_is_best_effort(tmp_path: Path) -> None:
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_prime(engine, 0, tmp_path / "does-not-exist.raw"))
    assert io_run(engine_current_index(engine)) is None


def failing_load(engine: StreamEngine, path: Path) -> IO[bytes]:
    def failed() -> bytes:
        raise RuntimeError("decode exploded")

    return io(failed)


def test_play_load_failure_becomes_crash_event(tmp_path: Path) -> None:
    engine = io_run(make_stream_engine(load=failing_load, chunk_bytes=2))
    io_run(engine_play(engine, 3, tmp_path / "x.raw"))
    assert io_run(engine_current_index(engine)) is None
    assert events(engine) == [
        StreamCrashed(
            3,
            AudioLoadError(
                file_name="x.raw",
                exception_type="RuntimeError",
                detail="decode exploded",
            ),
        )
    ]


def test_prime_load_failure_is_silent(tmp_path: Path) -> None:
    engine = io_run(make_stream_engine(load=failing_load, chunk_bytes=2))
    io_run(engine_prime(engine, 0, tmp_path / "x.raw"))
    assert io_run(engine_current_index(engine)) is None
    assert events(engine) == []


def missing_file_error(name: str, path: Path) -> AudioLoadError:
    return AudioLoadError(
        file_name=name,
        exception_type="FileNotFoundError",
        detail=f"[Errno 2] No such file or directory: '{path}'",
    )


def test_play_missing_file_reports_crash(tmp_path: Path) -> None:
    engine = make_raw_engine(chunk_bytes=2)
    missing = tmp_path / "missing.raw"
    io_run(engine_play(engine, 1, missing))
    expected_error = missing_file_error("missing.raw", missing)
    assert io_run(engine_current_index(engine)) is None
    assert events(engine) == [StreamCrashed(1, expected_error)]


def test_failed_play_leaves_current_stream_alone(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 2)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, data))
    drain(engine, 1)
    missing = tmp_path / "missing.raw"
    io_run(engine_play(engine, 1, missing))
    expected_error = missing_file_error("missing.raw", missing)
    chunks = drain(engine, 2)
    assert chunks == [b"\x01\x02", b"\x00\x00"]
    assert events(engine) == [
        StreamCrashed(1, expected_error),
        StreamFinished(0, False),
    ]


def test_gap_inserts_silence_between_paragraphs(tmp_path: Path) -> None:
    first = make_wav(tmp_path, "a.raw", b"\x01\x02" * 3)
    second = make_wav(tmp_path, "b.raw", b"\x03\x04" * 2)
    engine = make_raw_engine(chunk_bytes=2, gap_milliseconds=2)
    expected_gap = round(2 * 22050 / 1000) * 2
    assert expected_gap == 88
    io_run(engine_play(engine, 0, first))
    io_run(engine_prime(engine, 1, second))

    chunks = pull(engine)
    joined = b"".join(io_run(next(chunks)) for _ in range(60))

    body = (b"\x01\x02" * 3) + bytes(expected_gap) + (b"\x03\x04" * 2)
    assert joined.startswith(body)
    assert joined[len(body) :].strip(b"\x00") == b""
    assert events(engine) == [
        StreamFinished(0, True),
        StreamChained(1),
        StreamFinished(1, False),
    ]


def test_zero_gap_is_the_default(tmp_path: Path) -> None:
    first = make_wav(tmp_path, "a.raw", b"\x01\x02" * 3)
    second = make_wav(tmp_path, "b.raw", b"\x03\x04" * 2)
    engine = make_raw_engine(chunk_bytes=2)
    io_run(engine_play(engine, 0, first))
    io_run(engine_prime(engine, 1, second))

    chunks = drain(engine, 5)
    assert b"".join(chunks) == (b"\x01\x02" * 3) + (b"\x03\x04" * 2)


def test_explicit_play_has_no_leading_gap(tmp_path: Path) -> None:
    data = make_wav(tmp_path, "a.raw", b"\x01\x02" * 4)
    engine = make_raw_engine(chunk_bytes=2, gap_milliseconds=500)
    io_run(engine_play(engine, 0, data))
    chunks = drain(engine, 2)
    assert chunks == [b"\x01\x02", b"\x01\x02"]


def test_make_engine_dispatches_to_mpv_with_speed() -> None:
    engine = io_run(make_engine("mpv", ("/opt/mpv",), speed=1.5))
    assert isinstance(engine, MpvEngine)
