import ctypes
import queue
import threading
import time
import wave
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path
from typing import final

from t2s.effects import publish_event, sleep
from t2s.errors import AudioDecodeError, AudioLoadError
from t2s.monads import (
    IO,
    Reference,
    io,
    io_bind,
    io_map,
    io_pure,
    io_rescue,
    io_run,
    make_reference,
    modify_reference,
    read_reference,
    update_reference,
)
from t2s.mpv import (
    MpvEngine,
    make_mpv_engine,
    mpv_engine_close,
    mpv_engine_current_index,
    mpv_engine_play,
    mpv_engine_prime,
    mpv_engine_restart,
    mpv_engine_stop_stream,
)
from t2s.pure import (
    EngineEvent,
    StreamCrashed,
    StreamStarted,
    StreamState,
    default_output_rate,
    engine_choice,
    gap_bytes,
    nominal_output_rate,
    stream_next_chunk,
    stream_play,
    stream_prime,
    stream_stop,
)


@final
class _PropertyAddress(ctypes.Structure):
    _fields_ = [
        ("selector", ctypes.c_uint32),
        ("scope", ctypes.c_uint32),
        ("element", ctypes.c_uint32),
    ]


def probe_output_rate() -> IO[int | None]:
    def probed() -> int | None:
        property_default_output_device = 0x644F7574
        property_nominal_sample_rate = 0x6E737274
        scope_output = 0x6F7574
        try:
            core_audio = ctypes.CDLL(
                "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
            )
            core_audio.AudioObjectGetPropertyData.restype = ctypes.c_int32
            core_audio.AudioObjectGetPropertyData.argtypes = [
                ctypes.c_uint32,
                ctypes.POINTER(_PropertyAddress),
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]

            def _get_property(
                object_id: int,
                selector: int,
                size: int,
                value_type: type[ctypes.c_uint32] | type[ctypes.c_double],
            ) -> int | None:
                address = _PropertyAddress(selector, scope_output, 0)
                data_size = ctypes.c_uint32(size)
                value = value_type()
                status = core_audio.AudioObjectGetPropertyData(
                    object_id,
                    ctypes.byref(address),
                    0,
                    None,
                    ctypes.byref(data_size),
                    ctypes.byref(value),
                )
                return int(value.value) if status == 0 else None

            device_id = _get_property(
                1, property_default_output_device, 4, ctypes.c_uint32
            )
            if device_id:
                return _get_property(
                    device_id, property_nominal_sample_rate, 8, ctypes.c_double
                )
            return None
        except OSError, AttributeError:
            return None

    return io(probed)


def detect_output_rate() -> IO[int]:
    return io_map(probe_output_rate(), reported_output_rate)


def reported_output_rate(reported_rate: int | None) -> int:
    return (
        nominal_output_rate(reported_rate)
        if reported_rate is not None
        else default_output_rate
    )


def default_data_format() -> IO[str]:
    return io_map(detect_output_rate(), lambda rate: f"LEI16@{rate}")


def read_wave(path: Path) -> IO[bytes]:
    def read() -> bytes:
        with wave.open(str(path), "rb") as wav:
            return wav.readframes(wav.getnframes())

    return io(read)


def load_failures() -> tuple[type[BaseException], ...]:
    return (OSError, EOFError, wave.Error, RuntimeError, AudioDecodeError)


def audio_load_error(path: Path, exception: BaseException) -> AudioLoadError:
    return AudioLoadError(
        file_name=path.name,
        exception_type=type(exception).__name__,
        detail=str(exception),
    )


def load_wav(engine: StreamEngine, path: Path) -> IO[bytes]:
    return read_wave(path)


@final
@dataclass(frozen=True, slots=True)
class StreamCellState:
    stream: StreamState
    closed: bool
    channels: int
    gap_size_bytes: int
    drain_thread: threading.Thread | None
    progress_at: float = 0.0


@final
@dataclass(frozen=True, slots=True)
class StreamEngine:
    events: queue.SimpleQueue[EngineEvent]
    chunk_bytes: int
    gap_milliseconds: int
    fail_at: int
    delay: float
    log_path: str | None
    drain: bool
    cell: Reference[StreamCellState]
    load: Callable[[StreamEngine, Path], IO[bytes]] = load_wav


def make_stream_engine(
    *,
    load: Callable[[StreamEngine, Path], IO[bytes]] = load_wav,
    chunk_bytes: int = 1102,
    gap_milliseconds: int = 0,
    fail_at: int = 0,
    rate: int = 22050,
    channels: int = 1,
    delay: float = 0.0,
    log_path: str | None = None,
    drain: bool = False,
) -> IO[StreamEngine]:
    initial_cell = StreamCellState(
        stream=StreamState(),
        closed=False,
        channels=channels,
        gap_size_bytes=gap_bytes(gap_milliseconds, rate, channels),
        drain_thread=None,
    )
    return io_bind(
        make_reference(initial_cell),
        lambda cell: io_pure(
            StreamEngine(
                events=queue.SimpleQueue(),
                chunk_bytes=chunk_bytes,
                gap_milliseconds=gap_milliseconds,
                fail_at=fail_at,
                delay=delay,
                log_path=log_path,
                drain=drain,
                cell=cell,
                load=load,
            )
        ),
    )


def cell_closed(engine: StreamEngine) -> IO[bool]:
    return io_map(read_reference(engine.cell), lambda cell: cell.closed)


def log_stream_started(engine: StreamEngine, index: int) -> IO[None]:
    def logged(cell: StreamCellState) -> IO[None]:
        match engine.log_path:
            case None:
                return io_pure(None)
            case str() as log_path:

                def appended() -> None:
                    with open(log_path, "a", encoding="utf-8") as log_file:
                        log_file.write(f"{cell.stream.paths[index]}\n")

                return io(appended)

    return io_bind(read_reference(engine.cell), logged)


def step_stream(
    engine: StreamEngine, cell: StreamCellState, want_bytes: int
) -> tuple[tuple[bytes | None, tuple[EngineEvent, ...]], StreamCellState]:
    chunk, stream, events = stream_next_chunk(
        cell.stream, want_bytes, cell.gap_size_bytes, engine.fail_at
    )
    return (chunk, events), replace(cell, stream=stream)


def report_events(engine: StreamEngine, events: tuple[EngineEvent, ...]) -> IO[None]:
    return reduce(
        lambda reported, event: io_bind(
            reported, lambda _: report_event(engine, event)
        ),
        events,
        io_pure(None),
    )


def report_event(engine: StreamEngine, event: EngineEvent) -> IO[None]:
    match event:
        case StreamStarted(index):
            return log_stream_started(engine, index)
        case _:
            return publish_event(engine.events, event)


def next_chunk(engine: StreamEngine, want_bytes: int) -> IO[bytes | None]:
    stepped = update_reference(
        engine.cell, lambda cell: step_stream(engine, cell, want_bytes)
    )
    return io_bind(stepped, publish_stepped(engine))


def publish_stepped(
    engine: StreamEngine,
) -> Callable[[tuple[bytes | None, tuple[EngineEvent, ...]]], IO[bytes | None]]:
    def continue_with(
        stepped: tuple[bytes | None, tuple[EngineEvent, ...]],
    ) -> IO[bytes | None]:
        chunk, events = stepped
        progressed = (
            modify_reference(
                engine.cell,
                lambda cell: replace(cell, progress_at=time.monotonic()),
            )
            if chunk is not None
            else io_pure(None)
        )
        return io_bind(
            progressed, lambda _: io_map(report_events(engine, events), lambda _: chunk)
        )

    return continue_with


def pull(engine: StreamEngine) -> Iterator[IO[bytes]]:
    while not io_run(cell_closed(engine)):
        yield io_map(
            next_chunk(engine, engine.chunk_bytes),
            lambda chunk: chunk if chunk is not None else b"\x00" * engine.chunk_bytes,
        )


def drain_loop(engine: StreamEngine) -> None:
    for effect in pull(engine):
        io_run(effect)
        if engine.delay:
            io_run(sleep(engine.delay))


def start_drain(engine: StreamEngine) -> IO[None]:
    def started(cell: StreamCellState) -> IO[None]:
        thread = cell.drain_thread
        if thread is not None and thread.is_alive():
            return io_pure(None)
        spawned = threading.Thread(target=drain_loop, args=(engine,), daemon=True)
        return io_bind(
            modify_reference(
                engine.cell, lambda state: replace(state, drain_thread=spawned)
            ),
            lambda _: io(spawned.start),
        )

    return io_bind(read_reference(engine.cell), started)


def loaded_audio(engine: StreamEngine, path: Path) -> IO[bytes | AudioLoadError]:
    def loaded(outcome: bytes | BaseException) -> bytes | AudioLoadError:
        match outcome:
            case BaseException() as exception:
                return audio_load_error(path, exception)
            case bytes() as data:
                return data

    return io_map(io_rescue(engine.load(engine, path), load_failures()), loaded)


def stream_engine_play(engine: StreamEngine, index: int, path: Path) -> IO[None]:
    def played(outcome: bytes | AudioLoadError) -> IO[None]:
        match outcome:
            case AudioLoadError() as error:
                return publish_event(engine.events, StreamCrashed(index, error))
            case bytes() as data:
                drained = start_drain(engine) if engine.drain else io_pure(None)
                return io_bind(
                    started_stream(engine, index, path, data), lambda _: drained
                )

    return io_bind(loaded_audio(engine, path), played)


def started_stream(
    engine: StreamEngine, index: int, path: Path, data: bytes
) -> IO[None]:
    return modify_reference(
        engine.cell,
        lambda cell: replace(
            cell,
            stream=stream_play(cell.stream, index, path, data),
            progress_at=time.monotonic(),
        ),
    )


def stream_engine_prime(engine: StreamEngine, index: int, path: Path) -> IO[None]:
    def primed(outcome: bytes | AudioLoadError) -> IO[None]:
        match outcome:
            case AudioLoadError():
                return io_pure(None)
            case bytes() as data:
                return modify_reference(
                    engine.cell,
                    lambda cell: replace(
                        cell, stream=stream_prime(cell.stream, index, path, data)
                    ),
                )

    return io_bind(loaded_audio(engine, path), primed)


def stream_engine_stop_stream(engine: StreamEngine) -> IO[None]:
    return modify_reference(
        engine.cell, lambda cell: replace(cell, stream=stream_stop(cell.stream))
    )


def stream_engine_current_index(engine: StreamEngine) -> IO[int | None]:
    return io_map(read_reference(engine.cell), lambda cell: cell.stream.current_index)


def stream_engine_close(engine: StreamEngine) -> IO[None]:
    return modify_reference(
        engine.cell,
        lambda cell: replace(cell, closed=True, stream=stream_stop(cell.stream)),
    )


def stream_stalled(engine: StreamEngine, timeout_seconds: float) -> IO[bool]:
    def queried(cell: StreamCellState) -> bool:
        match cell.stream.current_index:
            case None:
                return False
            case int():
                return time.monotonic() - cell.progress_at > timeout_seconds

    return io_map(read_reference(engine.cell), queried)


def make_test_engine(
    gap_milliseconds: int = 0, environment: Mapping[str, str] | None = None
) -> IO[StreamEngine]:
    environment_variables = environment if environment is not None else {}
    return make_stream_engine(
        gap_milliseconds=gap_milliseconds,
        fail_at=int(environment_variables.get("T2S_TEST_PLAY_FAIL_AT", "0")),
        delay=float(environment_variables.get("T2S_TEST_PLAY_DELAY", "0.05")),
        log_path=environment_variables.get("T2S_TEST_PLAY_LOG"),
        drain=True,
    )


type Engine = StreamEngine | MpvEngine


def engine_play(engine: Engine, index: int, path: Path) -> IO[None]:
    match engine:
        case StreamEngine():
            return stream_engine_play(engine, index, path)
        case MpvEngine():
            return mpv_engine_play(engine, index, path)


def engine_prime(engine: Engine, index: int, path: Path) -> IO[None]:
    match engine:
        case StreamEngine():
            return stream_engine_prime(engine, index, path)
        case MpvEngine():
            return mpv_engine_prime(engine, index, path)


def engine_stop_stream(engine: Engine) -> IO[None]:
    match engine:
        case StreamEngine():
            return stream_engine_stop_stream(engine)
        case MpvEngine():
            return mpv_engine_stop_stream(engine)


def engine_current_index(engine: Engine) -> IO[int | None]:
    match engine:
        case StreamEngine():
            return stream_engine_current_index(engine)
        case MpvEngine():
            return mpv_engine_current_index(engine)


def engine_stalled(engine: Engine, timeout_seconds: float) -> IO[bool]:
    match engine:
        case StreamEngine():
            return stream_stalled(engine, timeout_seconds)
        case MpvEngine():
            return io_pure(False)


def engine_reset(engine: Engine) -> IO[None]:
    match engine:
        case StreamEngine():
            return io_pure(None)
        case MpvEngine():
            return mpv_engine_stop_stream(engine)


def engine_restart(engine: Engine) -> IO[None]:
    match engine:
        case StreamEngine():
            return stream_engine_stop_stream(engine)
        case MpvEngine():
            return mpv_engine_restart(engine)


def engine_close(engine: Engine) -> IO[None]:
    match engine:
        case StreamEngine():
            return stream_engine_close(engine)
        case MpvEngine():
            return mpv_engine_close(engine)


def make_engine(
    player: str,
    play_command: Sequence[str],
    gap_milliseconds: int = 0,
    environment: Mapping[str, str] | None = None,
    speed: float = 1.0,
) -> IO[Engine]:
    match engine_choice(player):
        case "mpv":
            return io_map(make_mpv_engine(play_command, speed=speed), as_engine)
        case "test":
            return io_map(make_test_engine(gap_milliseconds, environment), as_engine)


def as_engine(engine: Engine) -> Engine:
    return engine
