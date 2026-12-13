import contextlib
import json
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, TextIO, final

from t2s.effects import path_exists, sleep
from t2s.errors import PlayerExitError
from t2s.monads import (
    IO,
    Reference,
    io,
    io_bind,
    io_map,
    io_pure,
    io_run,
    make_reference,
    modify_reference,
    read_reference,
    update_reference,
)
from t2s.pure import EngineEvent, StreamCrashed, StreamFinished

type IpcMessage = dict[str, object]

ipc_command_timeout_seconds: Final = 5.0
ipc_startup_timeout_seconds: Final = 10.0
ipc_poll_seconds: Final = 0.005


@final
@dataclass(frozen=True, slots=True)
class IpcConnection:
    socket_object: socket.socket
    reader: TextIO
    writer: TextIO


@final
@dataclass(frozen=True, slots=True)
class MpvEntry:
    entry_id: int
    index: int
    requested: bool


@final
@dataclass(frozen=True, slots=True)
class MpvState:
    process: subprocess.Popen[bytes] | None = None
    socket_directory: Path | None = None
    socket_path: Path | None = None
    command_connection: IpcConnection | None = None
    event_connection: IpcConnection | None = None
    pending: tuple[MpvEntry, ...] = ()
    suppressed: frozenset[int] = frozenset()
    primed_played: tuple[int, ...] = ()
    current_entry_id: int | None = None
    current_index: int | None = None
    closed: bool = False


@final
@dataclass(frozen=True, slots=True)
class MpvEngine:
    events: queue.SimpleQueue[EngineEvent]
    command: tuple[str, ...]
    state: Reference[MpvState]


@final
@dataclass(frozen=True, slots=True)
class MpvStartup:
    process: subprocess.Popen[bytes] | None
    exit_code: int


@final
@dataclass(frozen=True, slots=True)
class AppendedEntry:
    entry_id: int
    requested: bool


@final
@dataclass(frozen=True, slots=True)
class AppendFailed:
    detail: str


type AppendOutcome = AppendedEntry | AppendFailed


def mpv_player_arguments(speed: float, darwin: bool) -> tuple[str, ...]:
    core_audio_arguments = (
        ("--audio-channels=stereo", "--audio-format=float") if darwin else ()
    )
    speed_arguments = (f"--speed={speed:g}",) if speed != 1.0 else ()
    return (
        "--idle=yes",
        "--no-terminal",
        "--no-video",
        *core_audio_arguments,
        *speed_arguments,
    )


def make_mpv_engine(play_command: Sequence[str], speed: float = 1.0) -> IO[MpvEngine]:
    command = (*play_command, *mpv_player_arguments(speed, sys.platform == "darwin"))
    return io_bind(
        make_reference(MpvState()),
        lambda state: io_pure(
            MpvEngine(events=queue.SimpleQueue(), command=command, state=state)
        ),
    )


def connect_ipc(
    socket_path: Path, timeout_seconds: float | None
) -> IO[IpcConnection | None]:
    def connected() -> IpcConnection | None:
        try:
            socket_object = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            socket_object.settimeout(timeout_seconds)
            socket_object.connect(str(socket_path))
        except OSError:
            return None
        reader = socket_object.makefile("r", encoding="utf-8", newline="\n")
        writer = socket_object.makefile("w", encoding="utf-8", newline="\n")
        return IpcConnection(socket_object=socket_object, reader=reader, writer=writer)

    return io(connected)


def close_ipc_connection(connection: IpcConnection | None) -> IO[None]:
    def closed() -> None:
        if connection is None:
            return
        for closable in (connection.reader, connection.writer):
            with contextlib.suppress(OSError, ValueError):
                closable.close()
        with contextlib.suppress(OSError):
            connection.socket_object.close()

    return io(closed)


def parse_ipc_message(line: str) -> IpcMessage | None:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def send_ipc_command(
    connection: IpcConnection, command: Sequence[str]
) -> IO[IpcMessage | None]:
    def sent() -> IpcMessage | None:
        try:
            connection.writer.write(json.dumps({"command": list(command)}) + "\n")
            connection.writer.flush()
            while True:
                line = connection.reader.readline()
                if not line:
                    return None
                message = parse_ipc_message(line)
                if message is not None and "request_id" in message:
                    return message
        except OSError, ValueError:
            return None

    return io(sent)


def ipc_int_field(message: IpcMessage, key: str) -> int | None:
    value = message.get(key)
    return value if isinstance(value, int) else None


def ipc_str_field(message: IpcMessage, key: str) -> str | None:
    value = message.get(key)
    return value if isinstance(value, str) else None


def ipc_error(reply: IpcMessage | None) -> str | None:
    if reply is None:
        return "no reply from mpv"
    error = ipc_str_field(reply, "error")
    if error is None:
        return "malformed reply from mpv"
    return None if error == "success" else error


def reply_entry_id(reply: IpcMessage) -> int | None:
    data = reply.get("data")
    return ipc_int_field(data, "playlist_entry_id") if isinstance(data, dict) else None


def playlist_tail_entry_id(connection: IpcConnection) -> IO[int | None]:
    def tail_entry_id(reply: IpcMessage | None) -> int | None:
        error = ipc_error(reply)
        if error is not None or reply is None:
            return None
        playlist = reply.get("data")
        if not isinstance(playlist, list) or not playlist:
            return None
        tail = playlist[-1]
        return ipc_int_field(tail, "id") if isinstance(tail, dict) else None

    return io_map(
        send_ipc_command(connection, ("get_property", "playlist")), tail_entry_id
    )


def append_mpv_file(
    connection: IpcConnection, path: Path, requested: bool
) -> IO[AppendOutcome]:
    def appended(reply: IpcMessage | None) -> IO[AppendOutcome]:
        error = ipc_error(reply)
        if error is not None or reply is None:
            return io_pure(AppendFailed(f"mpv rejected loadfile: {error}"))
        entry_id = reply_entry_id(reply)
        if entry_id is not None:
            return io_pure(AppendedEntry(entry_id=entry_id, requested=requested))
        return io_map(
            playlist_tail_entry_id(connection),
            lambda tail: (
                AppendedEntry(entry_id=tail, requested=requested)
                if tail is not None
                else AppendFailed("mpv did not report a playlist entry id")
            ),
        )

    return io_bind(
        send_ipc_command(connection, ("loadfile", str(path), "append-play")), appended
    )


def reset_mpv_state(state: MpvState) -> MpvState:
    return replace(
        state,
        process=None,
        socket_directory=None,
        socket_path=None,
        command_connection=None,
        event_connection=None,
        pending=(),
        suppressed=frozenset(),
        primed_played=(),
        current_index=None,
    )


def discard_mpv_process(
    engine: MpvEngine, guard: IpcConnection | None = None
) -> IO[None]:
    def discarded() -> None:
        state = io_run(read_reference(engine.state))

        def reset_if_owned(current: MpvState) -> tuple[bool, MpvState]:
            owned = guard is None or current.event_connection is guard
            return owned, reset_mpv_state(current) if owned else current

        owned = io_run(update_reference(engine.state, reset_if_owned))
        if owned:
            io_run(close_ipc_connection(state.command_connection))
            io_run(close_ipc_connection(state.event_connection))
            if state.socket_directory is not None:
                shutil.rmtree(state.socket_directory, ignore_errors=True)

    return io(discarded)


def wait_for_ipc_connections(
    process: subprocess.Popen[bytes], socket_path: Path
) -> IO[tuple[IpcConnection | None, IpcConnection | None]]:
    def waited() -> tuple[IpcConnection | None, IpcConnection | None]:
        deadline = time.monotonic() + ipc_startup_timeout_seconds
        while time.monotonic() < deadline and process.poll() is None:
            if io_run(path_exists(socket_path)):
                command_connection = io_run(
                    connect_ipc(socket_path, ipc_command_timeout_seconds)
                )
                if command_connection is not None:
                    event_connection = io_run(connect_ipc(socket_path, None))
                    if event_connection is not None:
                        return command_connection, event_connection
                    io_run(close_ipc_connection(command_connection))
            io_run(sleep(ipc_poll_seconds))
        return None, None

    return io(waited)


def start_mpv_process(engine: MpvEngine) -> IO[MpvStartup]:
    def started() -> MpvStartup:
        io_run(discard_mpv_process(engine))
        socket_directory = Path(tempfile.mkdtemp(prefix="t2s-mpv-"))
        socket_path = socket_directory / "ipc.sock"
        try:
            process = subprocess.Popen(
                (*engine.command, f"--input-ipc-server={socket_path}"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            shutil.rmtree(socket_directory, ignore_errors=True)
            return MpvStartup(process=None, exit_code=127)
        command_connection, event_connection = io_run(
            wait_for_ipc_connections(process, socket_path)
        )
        if command_connection is None or event_connection is None:
            exit_code = process.poll()
            if exit_code is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                exit_code = process.wait()
            io_run(discard_mpv_process(engine))
            shutil.rmtree(socket_directory, ignore_errors=True)
            return MpvStartup(process=None, exit_code=exit_code)
        io_run(
            modify_reference(
                engine.state,
                lambda current: replace(
                    current,
                    process=process,
                    socket_directory=socket_directory,
                    socket_path=socket_path,
                    command_connection=command_connection,
                    event_connection=event_connection,
                    pending=(),
                    suppressed=frozenset(),
                    primed_played=(),
                    current_index=None,
                ),
            )
        )
        threading.Thread(
            target=watch_mpv_events, args=(engine, event_connection), daemon=True
        ).start()
        return MpvStartup(process=process, exit_code=0)

    return io(started)


def mpv_process_healthy(state: MpvState) -> IO[bool]:
    def healthy() -> bool:
        return (
            state.process is not None
            and state.command_connection is not None
            and state.process.poll() is None
        )

    return io(healthy)


def mpv_startup_error(startup: MpvStartup) -> PlayerExitError:
    return PlayerExitError(
        exit_code=startup.exit_code,
        standard_error="mpv did not start or refused the IPC connection",
    )


def mpv_load_error(detail: str) -> PlayerExitError:
    return PlayerExitError(exit_code=1, standard_error=detail)


def mpv_engine_enqueue(
    engine: MpvEngine, index: int, path: Path, requested: bool, report_failure: bool
) -> IO[None]:
    def enqueued() -> None:
        state = io_run(read_reference(engine.state))
        if state.closed:
            return
        if not io_run(mpv_process_healthy(state)):
            startup = io_run(start_mpv_process(engine))
            if startup.process is None:
                if report_failure:
                    engine.events.put(StreamCrashed(index, mpv_startup_error(startup)))
                return
            state = io_run(read_reference(engine.state))
        connection = state.command_connection
        if connection is None:
            return
        match io_run(append_mpv_file(connection, path, requested)):
            case AppendedEntry(entry_id=entry_id):
                io_run(
                    modify_reference(
                        engine.state,
                        lambda current: replace(
                            current,
                            pending=(
                                *current.pending,
                                MpvEntry(
                                    entry_id=entry_id, index=index, requested=requested
                                ),
                            ),
                        ),
                    )
                )
            case AppendFailed(detail=detail):
                if report_failure:
                    engine.events.put(StreamCrashed(index, mpv_load_error(detail)))

    return io(enqueued)


def mpv_engine_play(engine: MpvEngine, index: int, path: Path) -> IO[None]:
    def played() -> None:
        state = io_run(read_reference(engine.state))
        if state.closed:
            return
        if index in state.primed_played:
            io_run(
                modify_reference(
                    engine.state,
                    lambda current: replace(
                        current,
                        primed_played=tuple(
                            i for i in current.primed_played if i != index
                        ),
                    ),
                )
            )
            engine.events.put(StreamFinished(index, False))
            return
        if any(entry.index == index for entry in state.pending):

            def adopted(current: MpvState) -> MpvState:
                pending = tuple(
                    replace(entry, requested=True) if entry.index == index else entry
                    for entry in current.pending
                )
                return replace(current, pending=pending)

            io_run(modify_reference(engine.state, adopted))
            return
        io_run(
            mpv_engine_enqueue(engine, index, path, requested=True, report_failure=True)
        )

    return io(played)


def mpv_engine_prime(engine: MpvEngine, index: int, path: Path) -> IO[None]:
    def primed() -> None:
        state = io_run(read_reference(engine.state))
        if state.closed:
            return
        if index in state.primed_played or any(
            entry.index == index for entry in state.pending
        ):
            return
        io_run(
            mpv_engine_enqueue(
                engine, index, path, requested=False, report_failure=False
            )
        )

    return io(primed)


def playing_entry_id(reply: IpcMessage | None) -> int | None:
    if reply is None:
        return None
    playlist = reply.get("data")
    if not isinstance(playlist, list):
        return None
    for entry in playlist:
        if isinstance(entry, dict) and entry.get("playing") is True:
            return ipc_int_field(entry, "id")
    return None


def mpv_engine_stop_stream(engine: MpvEngine) -> IO[None]:
    def stopped() -> None:
        state = io_run(read_reference(engine.state))
        if (
            state.command_connection is None
            or state.process is None
            or state.process.poll() is not None
        ):
            io_run(
                modify_reference(
                    engine.state,
                    lambda current: replace(current, pending=(), current_index=None),
                )
            )
            return
        reply = io_run(
            send_ipc_command(state.command_connection, ("get_property", "playlist"))
        )
        playing_id = playing_entry_id(reply)
        target = (
            next(
                (entry for entry in state.pending if entry.entry_id == playing_id),
                None,
            )
            if playing_id is not None
            else None
        )
        if playing_id is not None and target is not None and not target.requested:
            return
        io_run(send_ipc_command(state.command_connection, ("stop",)))
        io_run(
            modify_reference(
                engine.state,
                lambda current: replace(
                    current,
                    pending=(),
                    suppressed=current.suppressed
                    | frozenset(entry.entry_id for entry in current.pending),
                    current_index=None,
                ),
            )
        )

    return io(stopped)


def mpv_engine_restart(engine: MpvEngine) -> IO[None]:
    def restarted() -> None:
        state = io_run(read_reference(engine.state))
        process = state.process
        if process is not None and process.poll() is None:
            io_run(
                modify_reference(
                    engine.state, lambda current: replace(current, pending=())
                )
            )
            if state.command_connection is not None:
                io_run(send_ipc_command(state.command_connection, ("quit",)))
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        io_run(discard_mpv_process(engine))

    return io(restarted)


def mpv_engine_current_index(engine: MpvEngine) -> IO[int | None]:
    def queried() -> int | None:
        state = io_run(read_reference(engine.state))
        process = state.process
        if process is None or state.current_index is None:
            return None
        return state.current_index if process.poll() is None else None

    return io(queried)


def remove_mpv_entry(engine: MpvEngine, entry_id: int) -> IO[tuple[int, bool] | None]:
    def removed(state: MpvState) -> tuple[tuple[int, bool] | None, MpvState]:
        entry = next(
            (entry for entry in state.pending if entry.entry_id == entry_id), None
        )
        if entry is None:
            return None, state
        pending = tuple(entry for entry in state.pending if entry.entry_id != entry_id)
        current_entry_id = (
            None if state.current_entry_id == entry_id else state.current_entry_id
        )
        new_state = replace(state, pending=pending, current_entry_id=current_entry_id)
        return (entry.index, entry.requested), new_state

    return update_reference(engine.state, removed)


def mark_primed_played(engine: MpvEngine, index: int) -> IO[None]:
    return modify_reference(
        engine.state,
        lambda current: replace(
            current,
            primed_played=(
                current.primed_played
                if index in current.primed_played
                else (*current.primed_played, index)
            ),
        ),
    )


def handle_mpv_end_file(engine: MpvEngine, message: IpcMessage) -> IO[None]:
    def ended() -> None:
        entry_id = ipc_int_field(message, "playlist_entry_id")
        if entry_id is None:
            return
        dropped = io_run(
            update_reference(
                engine.state,
                lambda current: (
                    entry_id in current.suppressed,
                    replace(current, suppressed=current.suppressed - {entry_id}),
                ),
            )
        )
        if dropped:
            return
        removed = io_run(remove_mpv_entry(engine, entry_id))
        if removed is None:
            return
        index, requested = removed
        match ipc_str_field(message, "reason"):
            case "eof":
                if requested:
                    engine.events.put(StreamFinished(index, False))
                    return
                io_run(mark_primed_played(engine, index))
            case "error":
                engine.events.put(
                    StreamCrashed(
                        index,
                        mpv_load_error(
                            ipc_str_field(message, "file_error") or "mpv playback error"
                        ),
                    )
                )
            case _:
                return

    return io(ended)


def handle_mpv_start_file(engine: MpvEngine, message: IpcMessage) -> IO[None]:
    entry_id = ipc_int_field(message, "playlist_entry_id")
    if entry_id is None:
        return io_pure(None)

    def started(state: MpvState) -> MpvState:
        index = next(
            (entry.index for entry in state.pending if entry.entry_id == entry_id),
            None,
        )
        if index is None:
            return state
        return replace(state, current_entry_id=entry_id, current_index=index)

    return modify_reference(engine.state, started)


def handle_mpv_message(engine: MpvEngine, message: IpcMessage) -> IO[None]:
    match message.get("event"):
        case "start-file":
            return handle_mpv_start_file(engine, message)
        case "end-file":
            return handle_mpv_end_file(engine, message)
        case _:
            return io_pure(None)


def watch_mpv_events(engine: MpvEngine, connection: IpcConnection) -> None:
    while True:
        try:
            line = connection.reader.readline()
        except OSError, ValueError:
            line = ""
        if not line:
            io_run(report_mpv_connection_lost(engine, connection))
            return
        message = parse_ipc_message(line)
        if message is not None:
            io_run(handle_mpv_message(engine, message))


def report_mpv_connection_lost(
    engine: MpvEngine, connection: IpcConnection
) -> IO[None]:
    def reported() -> None:
        state = io_run(read_reference(engine.state))
        if state.closed or state.event_connection is not connection:
            return
        process = state.process
        exit_code: int | None = None
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                exit_code = process.wait(timeout=0.5)
        crashed_index = state.pending[0].index if state.pending else None
        if crashed_index is not None:
            engine.events.put(
                StreamCrashed(
                    crashed_index,
                    PlayerExitError(
                        exit_code=exit_code, standard_error="mpv exited unexpectedly"
                    ),
                )
            )

    return io(reported)


def mpv_engine_close(engine: MpvEngine) -> IO[None]:
    def closed() -> None:
        state = io_run(read_reference(engine.state))
        io_run(
            modify_reference(
                engine.state, lambda current: replace(current, closed=True)
            )
        )
        process = state.process
        if (
            state.command_connection is not None
            and process is not None
            and process.poll() is None
        ):
            io_run(send_ipc_command(state.command_connection, ("quit",)))
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        io_run(close_ipc_connection(state.command_connection))
        io_run(close_ipc_connection(state.event_connection))
        if state.socket_directory is not None:
            shutil.rmtree(state.socket_directory, ignore_errors=True)

    return io(closed)
