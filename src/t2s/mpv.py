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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, TextIO, final

from t2s.effects import path_exists, publish_event, sleep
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
missing_player_exit_code: Final = 127


@final
@dataclass(frozen=True, slots=True)
class IpcConnection:
    socket_object: socket.socket
    reader: TextIO
    writer: TextIO


@final
@dataclass(frozen=True, slots=True)
class IpcConnections:
    command_connection: IpcConnection
    event_connection: IpcConnection


@final
@dataclass(frozen=True, slots=True)
class MpvEntry:
    entry_id: int
    index: int
    requested: bool


@final
@dataclass(frozen=True, slots=True)
class MpvSession:
    process: subprocess.Popen[bytes]
    socket_directory: Path
    socket_path: Path
    command_connection: IpcConnection
    event_connection: IpcConnection


@final
@dataclass(frozen=True, slots=True)
class MpvState:
    session: MpvSession | None = None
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
class MpvSpawn:
    process: subprocess.Popen[bytes]
    socket_directory: Path
    socket_path: Path


@final
@dataclass(frozen=True, slots=True)
class MpvStarted:
    session: MpvSession


@final
@dataclass(frozen=True, slots=True)
class MpvNotStarted:
    exit_code: int


type MpvStartup = MpvStarted | MpvNotStarted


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


@final
@dataclass(frozen=True, slots=True)
class CommandRejected:
    detail: str


@final
@dataclass(frozen=True, slots=True)
class PlaylistEntry:
    entry_id: int
    playing: bool


type Playlist = tuple[PlaylistEntry, ...]
type CommandReply[Value] = CommandRejected | Value


@final
@dataclass(frozen=True, slots=True)
class MpvEntryStarted:
    entry_id: int


@final
@dataclass(frozen=True, slots=True)
class MpvEntryEnded:
    entry_id: int


@final
@dataclass(frozen=True, slots=True)
class MpvEntryFailed:
    entry_id: int
    detail: str


@final
@dataclass(frozen=True, slots=True)
class MpvEntryStopped:
    entry_id: int


type MpvEnd = MpvEntryEnded | MpvEntryFailed | MpvEntryStopped
type MpvEvent = MpvEntryStarted | MpvEnd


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


def close_ipc_connection(connection: IpcConnection) -> IO[None]:
    def closed() -> None:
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


def ipc_int_field(message: IpcMessage, key: str) -> int | None:
    value = message.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def ipc_str_field(message: IpcMessage, key: str) -> str | None:
    value = message.get(key)
    return value if isinstance(value, str) else None


def loaded_entry_id(data: object) -> int | None:
    match data:
        case {"playlist_entry_id": int() as entry_id} if not isinstance(entry_id, bool):
            return entry_id
        case _:
            return None


def ignored_payload(data: object) -> None:
    return None


def parsed_playlist(data: object) -> Playlist | None:
    match data:
        case list() as entries:
            return strict_playlist(
                tuple(parsed_playlist_entry(entry) for entry in entries)
            )
        case _:
            return None


def parsed_playlist_entry(entry: object) -> PlaylistEntry | None:
    match entry:
        case dict() as fields:
            entry_id = ipc_int_field(fields, "id")
            return (
                PlaylistEntry(entry_id=entry_id, playing=fields.get("playing") is True)
                if entry_id is not None
                else None
            )
        case _:
            return None


def strict_playlist(entries: Sequence[PlaylistEntry | None]) -> Playlist | None:
    if None in entries:
        return None
    return tuple(entry for entry in entries if entry is not None)


def send_ipc_command[Value](
    connection: IpcConnection,
    command: Sequence[str],
    parse_data: Callable[[object], Value],
) -> IO[CommandReply[Value]]:
    def sent() -> CommandReply[Value]:
        try:
            connection.writer.write(json.dumps({"command": list(command)}) + "\n")
            connection.writer.flush()
            while True:
                line = connection.reader.readline()
                if not line:
                    return CommandRejected("no reply from mpv")
                message = parse_ipc_message(line)
                if message is not None and "request_id" in message:
                    return parsed_reply(message, parse_data)
        except OSError, ValueError:
            return CommandRejected("no reply from mpv")

    return io(sent)


def parsed_reply[Value](
    message: IpcMessage, parse_data: Callable[[object], Value]
) -> CommandReply[Value]:
    match ipc_str_field(message, "error"):
        case None:
            return CommandRejected("malformed reply from mpv")
        case "success":
            return parse_data(message.get("data"))
        case error:
            return CommandRejected(error)


def parse_ipc_event(line: str) -> MpvEvent | None:
    message = parse_ipc_message(line)
    if message is None:
        return None
    match message.get("event"), ipc_int_field(message, "playlist_entry_id"):
        case "start-file", int() as entry_id:
            return MpvEntryStarted(entry_id)
        case "end-file", int() as entry_id:
            return ended_entry_event(entry_id, message)
        case _:
            return None


def ended_entry_event(entry_id: int, message: IpcMessage) -> MpvEvent:
    match ipc_str_field(message, "reason"):
        case "eof":
            return MpvEntryEnded(entry_id)
        case "error":
            return MpvEntryFailed(
                entry_id, ipc_str_field(message, "file_error") or "mpv playback error"
            )
        case _:
            return MpvEntryStopped(entry_id)


def append_mpv_file(
    connection: IpcConnection, path: Path, requested: bool
) -> IO[AppendOutcome]:
    def appended(reply: CommandReply[int | None]) -> IO[AppendOutcome]:
        match reply:
            case CommandRejected(detail):
                return io_pure(AppendFailed(f"mpv rejected loadfile: {detail}"))
            case int() as entry_id:
                return io_pure(AppendedEntry(entry_id=entry_id, requested=requested))
            case None:
                return io_map(
                    playlist_tail_entry_id(connection), appended_from_tail(requested)
                )

    return io_bind(
        send_ipc_command(
            connection, ("loadfile", str(path), "append-play"), loaded_entry_id
        ),
        appended,
    )


def appended_from_tail(requested: bool) -> Callable[[int | None], AppendOutcome]:
    def appended(tail_entry_id: int | None) -> AppendOutcome:
        match tail_entry_id:
            case int() as entry_id:
                return AppendedEntry(entry_id=entry_id, requested=requested)
            case None:
                return AppendFailed("mpv did not report a playlist entry id")

    return appended


def playlist_tail_entry_id(connection: IpcConnection) -> IO[int | None]:
    def tail_entry_id(reply: CommandReply[Playlist | None]) -> int | None:
        match reply:
            case CommandRejected() | None:
                return None
            case tuple() as playlist:
                return playlist[-1].entry_id if playlist else None

    return io_map(
        send_ipc_command(connection, ("get_property", "playlist"), parsed_playlist),
        tail_entry_id,
    )


def playing_entry_id(connection: IpcConnection) -> IO[int | None]:
    return io_map(
        send_ipc_command(connection, ("get_property", "playlist"), parsed_playlist),
        playing_entry_from_reply,
    )


def playing_entry_from_reply(reply: CommandReply[Playlist | None]) -> int | None:
    match reply:
        case CommandRejected() | None:
            return None
        case tuple() as playlist:
            return next((entry.entry_id for entry in playlist if entry.playing), None)


def reset_mpv_state(state: MpvState) -> MpvState:
    return replace(
        state,
        session=None,
        pending=(),
        suppressed=frozenset(),
        primed_played=(),
        current_entry_id=None,
        current_index=None,
    )


def discard_mpv_process(
    engine: MpvEngine, guard: IpcConnection | None = None
) -> IO[None]:
    def discarded(state: MpvState) -> IO[None]:
        def closed(owned: bool) -> IO[None]:
            return discard_session(state.session) if owned else io_pure(None)

        return io_bind(claimed_mpv_state(engine, guard), closed)

    return io_bind(read_reference(engine.state), discarded)


def claimed_mpv_state(engine: MpvEngine, guard: IpcConnection | None) -> IO[bool]:
    def claimed(current: MpvState) -> tuple[bool, MpvState]:
        owned = guard is None or event_connection(current) is guard
        return owned, reset_mpv_state(current) if owned else current

    return update_reference(engine.state, claimed)


def event_connection(state: MpvState) -> IpcConnection | None:
    match state.session:
        case MpvSession(event_connection=event_connection):
            return event_connection
        case None:
            return None


def discard_session(session: MpvSession | None) -> IO[None]:
    match session:
        case None:
            return io_pure(None)
        case MpvSession(
            command_connection=command_connection, event_connection=event_connection
        ):

            def removed() -> None:
                shutil.rmtree(session.socket_directory, ignore_errors=True)

            closed = io_bind(
                close_ipc_connection(command_connection),
                lambda _: close_ipc_connection(event_connection),
            )
            return io_bind(closed, lambda _: io(removed))


def wait_for_ipc_connections(
    process: subprocess.Popen[bytes], socket_path: Path
) -> IO[IpcConnections | None]:
    def waited() -> IpcConnections | None:
        deadline = time.monotonic() + ipc_startup_timeout_seconds
        while time.monotonic() < deadline and process.poll() is None:
            if io_run(path_exists(socket_path)):
                command_connection = io_run(
                    connect_ipc(socket_path, ipc_command_timeout_seconds)
                )
                if command_connection is not None:
                    event_connection = io_run(connect_ipc(socket_path, None))
                    if event_connection is not None:
                        return IpcConnections(
                            command_connection=command_connection,
                            event_connection=event_connection,
                        )
                    io_run(close_ipc_connection(command_connection))
            io_run(sleep(ipc_poll_seconds))
        return None

    return io(waited)


def start_mpv_process(engine: MpvEngine) -> IO[MpvStartup]:
    def started(_: None) -> IO[MpvStartup]:
        return io_bind(
            spawn_mpv(engine), lambda spawned: connected_mpv(engine, spawned)
        )

    return io_bind(discard_mpv_process(engine), started)


def spawn_mpv(engine: MpvEngine) -> IO[MpvSpawn | MpvNotStarted]:
    def spawned() -> MpvSpawn | MpvNotStarted:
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
            return MpvNotStarted(missing_player_exit_code)
        return MpvSpawn(
            process=process, socket_directory=socket_directory, socket_path=socket_path
        )

    return io(spawned)


def connected_mpv(
    engine: MpvEngine, spawned: MpvSpawn | MpvNotStarted
) -> IO[MpvStartup]:
    match spawned:
        case MpvNotStarted() as not_started:
            return io_pure(not_started)
        case MpvSpawn():
            return io_bind(
                wait_for_ipc_connections(spawned.process, spawned.socket_path),
                lambda connections: adopted_mpv(engine, spawned, connections),
            )


def adopted_mpv(
    engine: MpvEngine, spawned: MpvSpawn, connections: IpcConnections | None
) -> IO[MpvStartup]:
    match connections:
        case None:
            return io_map(abandon_mpv(engine, spawned), MpvNotStarted)
        case IpcConnections(
            command_connection=command_connection, event_connection=event_connection
        ):
            session = MpvSession(
                process=spawned.process,
                socket_directory=spawned.socket_directory,
                socket_path=spawned.socket_path,
                command_connection=command_connection,
                event_connection=event_connection,
            )

            def watched(_: None) -> IO[MpvStartup]:
                return io_map(
                    io(
                        lambda: threading.Thread(
                            target=watch_mpv_events,
                            args=(engine, event_connection),
                            daemon=True,
                        ).start()
                    ),
                    lambda _: MpvStarted(session),
                )

            return io_bind(installed_session(engine, session), watched)


def installed_session(engine: MpvEngine, session: MpvSession) -> IO[None]:
    return modify_reference(
        engine.state, lambda current: replace(reset_mpv_state(current), session=session)
    )


def abandon_mpv(engine: MpvEngine, spawned: MpvSpawn) -> IO[int]:
    def discarded(exit_code: int) -> IO[int]:
        def removed() -> None:
            shutil.rmtree(spawned.socket_directory, ignore_errors=True)

        discarded_process = io_bind(discard_mpv_process(engine), lambda _: io(removed))
        return io_map(discarded_process, lambda _: exit_code)

    return io_bind(io(lambda: terminated_exit_code(spawned.process)), discarded)


def terminated_exit_code(process: subprocess.Popen[bytes]) -> int:
    exit_code = process.poll()
    if exit_code is not None:
        return exit_code
    process.terminate()
    try:
        return process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def mpv_process_healthy(session: MpvSession | None) -> IO[bool]:
    def healthy() -> bool:
        match session:
            case MpvSession(process=process):
                return process.poll() is None
            case None:
                return False

    return io(healthy)


def mpv_startup_error(not_started: MpvNotStarted) -> PlayerExitError:
    return PlayerExitError(
        exit_code=not_started.exit_code,
        standard_error="mpv did not start or refused the IPC connection",
    )


def mpv_load_error(detail: str) -> PlayerExitError:
    return PlayerExitError(exit_code=1, standard_error=detail)


def mpv_engine_enqueue(
    engine: MpvEngine, index: int, path: Path, requested: bool, report_failure: bool
) -> IO[None]:
    def enqueued(state: MpvState) -> IO[None]:
        return io_bind(
            running_session(engine, state.session),
            lambda startup: appended_entry(
                engine, startup, index, path, requested, report_failure
            ),
        )

    return io_bind(read_reference(engine.state), enqueued)


def running_session(engine: MpvEngine, session: MpvSession | None) -> IO[MpvStartup]:
    def running(healthy: bool) -> IO[MpvStartup]:
        match session:
            case MpvSession() if healthy:
                return io_pure(MpvStarted(session))
            case _:
                return start_mpv_process(engine)

    return io_bind(mpv_process_healthy(session), running)


def appended_entry(
    engine: MpvEngine,
    startup: MpvStartup,
    index: int,
    path: Path,
    requested: bool,
    report_failure: bool,
) -> IO[None]:
    match startup:
        case MpvNotStarted() as not_started:
            return (
                publish_event(
                    engine.events,
                    StreamCrashed(index, mpv_startup_error(not_started)),
                )
                if report_failure
                else io_pure(None)
            )
        case MpvStarted(session=session):
            return appended_mpv_entry(
                engine,
                session.command_connection,
                index,
                path,
                requested,
                report_failure,
            )


def appended_mpv_entry(
    engine: MpvEngine,
    connection: IpcConnection,
    index: int,
    path: Path,
    requested: bool,
    report_failure: bool,
) -> IO[None]:
    def appended(outcome: AppendOutcome) -> IO[None]:
        match outcome:
            case AppendedEntry(entry_id=entry_id):
                return modify_reference(
                    engine.state, enqueued_entry(entry_id, index, requested)
                )
            case AppendFailed(detail):
                return (
                    publish_event(
                        engine.events, StreamCrashed(index, mpv_load_error(detail))
                    )
                    if report_failure
                    else io_pure(None)
                )

    return io_bind(append_mpv_file(connection, path, requested), appended)


def enqueued_entry(
    entry_id: int, index: int, requested: bool
) -> Callable[[MpvState], MpvState]:
    def enqueued(current: MpvState) -> MpvState:
        return replace(
            current,
            pending=(
                *current.pending,
                MpvEntry(entry_id=entry_id, index=index, requested=requested),
            ),
        )

    return enqueued


def mpv_engine_play(engine: MpvEngine, index: int, path: Path) -> IO[None]:
    def played(state: MpvState) -> IO[None]:
        match state:
            case MpvState(closed=True):
                return io_pure(None)
            case MpvState(primed_played=primed) if index in primed:
                return io_bind(
                    forget_primed_played(engine, index),
                    lambda _: publish_event(
                        engine.events, StreamFinished(index, False)
                    ),
                )
            case MpvState(pending=pending) if any(
                entry.index == index for entry in pending
            ):
                return modify_reference(engine.state, adopted(index))
            case _:
                return mpv_engine_enqueue(
                    engine, index, path, requested=True, report_failure=True
                )

    return io_bind(read_reference(engine.state), played)


def forget_primed_played(engine: MpvEngine, index: int) -> IO[None]:
    return modify_reference(
        engine.state,
        lambda current: replace(
            current,
            primed_played=tuple(
                primed_index
                for primed_index in current.primed_played
                if primed_index != index
            ),
        ),
    )


def adopted(index: int) -> Callable[[MpvState], MpvState]:
    def adopted_current(current: MpvState) -> MpvState:
        pending = tuple(
            replace(entry, requested=True) if entry.index == index else entry
            for entry in current.pending
        )
        return replace(current, pending=pending)

    return adopted_current


def mpv_engine_prime(engine: MpvEngine, index: int, path: Path) -> IO[None]:
    def primed(state: MpvState) -> IO[None]:
        already_queued = index in state.primed_played or any(
            entry.index == index for entry in state.pending
        )
        if state.closed or already_queued:
            return io_pure(None)
        return mpv_engine_enqueue(
            engine, index, path, requested=False, report_failure=False
        )

    return io_bind(read_reference(engine.state), primed)


def mpv_engine_stop_stream(engine: MpvEngine) -> IO[None]:
    def stopped(state: MpvState) -> IO[None]:
        match state.session:
            case MpvSession(process=process, command_connection=connection) if (
                process.poll() is None
            ):

                def decided(playing_entry: int | None) -> IO[None]:
                    match playing_entry:
                        case int() as entry_id if holds_primed_entry(
                            state.pending, entry_id
                        ):
                            return io_pure(None)
                        case _:
                            return stopped_playlist(engine, connection)

                return io_bind(playing_entry_id(connection), decided)
            case _:
                return forget_pending(engine)

    return io_bind(read_reference(engine.state), stopped)


def holds_primed_entry(pending: tuple[MpvEntry, ...], entry_id: int) -> bool:
    return any(entry.entry_id == entry_id and not entry.requested for entry in pending)


def stopped_playlist(engine: MpvEngine, connection: IpcConnection) -> IO[None]:
    return io_bind(
        send_ipc_command(connection, ("stop",), ignored_payload),
        lambda _: suppress_pending(engine),
    )


def forget_pending(engine: MpvEngine) -> IO[None]:
    return modify_reference(
        engine.state, lambda current: replace(current, pending=(), current_index=None)
    )


def suppress_pending(engine: MpvEngine) -> IO[None]:
    return modify_reference(
        engine.state,
        lambda current: replace(
            current,
            pending=(),
            suppressed=current.suppressed
            | frozenset(entry.entry_id for entry in current.pending),
            current_index=None,
        ),
    )


def mpv_engine_restart(engine: MpvEngine) -> IO[None]:
    def restarted(state: MpvState) -> IO[None]:
        match state.session:
            case MpvSession(process=process, command_connection=connection) if (
                process.poll() is None
            ):
                return io_bind(
                    quit_mpv(engine, process, connection),
                    lambda _: discard_mpv_process(engine),
                )
            case _:
                return discard_mpv_process(engine)

    return io_bind(read_reference(engine.state), restarted)


def quit_mpv(
    engine: MpvEngine, process: subprocess.Popen[bytes], connection: IpcConnection
) -> IO[None]:
    def quit(_: None) -> IO[None]:
        return io_bind(
            send_ipc_command(connection, ("quit",), ignored_payload),
            lambda _: io(lambda: exited_after_quit(process)),
        )

    return io_bind(
        modify_reference(engine.state, lambda current: replace(current, pending=())),
        quit,
    )


def exited_after_quit(process: subprocess.Popen[bytes]) -> None:
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def mpv_engine_current_index(engine: MpvEngine) -> IO[int | None]:
    def queried(state: MpvState) -> int | None:
        match state:
            case MpvState(
                session=MpvSession(process=process), current_index=int() as index
            ):
                return index if process.poll() is None else None
            case _:
                return None

    return io_map(read_reference(engine.state), queried)


def remove_mpv_entry(engine: MpvEngine, entry_id: int) -> IO[MpvEntry | None]:
    def removed(state: MpvState) -> tuple[MpvEntry | None, MpvState]:
        entry = next(
            (entry for entry in state.pending if entry.entry_id == entry_id), None
        )
        if entry is None:
            return None, state
        pending = tuple(
            remaining for remaining in state.pending if remaining.entry_id != entry_id
        )
        current_entry_id = (
            None if state.current_entry_id == entry_id else state.current_entry_id
        )
        return entry, replace(state, pending=pending, current_entry_id=current_entry_id)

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


def handle_mpv_event(engine: MpvEngine, event: MpvEvent) -> IO[None]:
    match event:
        case MpvEntryStarted(entry_id):
            return handle_mpv_start_file(engine, entry_id)
        case MpvEntryEnded() | MpvEntryFailed() | MpvEntryStopped() as ended:
            return handle_mpv_end_file(engine, ended)


def handle_mpv_start_file(engine: MpvEngine, entry_id: int) -> IO[None]:
    def started(state: MpvState) -> MpvState:
        index = next(
            (entry.index for entry in state.pending if entry.entry_id == entry_id),
            None,
        )
        if index is None:
            return state
        return replace(state, current_entry_id=entry_id, current_index=index)

    return modify_reference(engine.state, started)


def handle_mpv_end_file(engine: MpvEngine, event: MpvEnd) -> IO[None]:
    def ended(dropped: bool) -> IO[None]:
        return io_pure(None) if dropped else report_removed_entry(engine, event)

    return io_bind(consume_suppressed(engine, event.entry_id), ended)


def consume_suppressed(engine: MpvEngine, entry_id: int) -> IO[bool]:
    def consumed(state: MpvState) -> tuple[bool, MpvState]:
        return entry_id in state.suppressed, replace(
            state, suppressed=state.suppressed - {entry_id}
        )

    return update_reference(engine.state, consumed)


def report_removed_entry(engine: MpvEngine, event: MpvEnd) -> IO[None]:
    def reported(removed: MpvEntry | None) -> IO[None]:
        match removed, event:
            case MpvEntry(index=index, requested=True), MpvEntryEnded():
                return publish_event(engine.events, StreamFinished(index, False))
            case MpvEntry(index=index, requested=False), MpvEntryEnded():
                return mark_primed_played(engine, index)
            case MpvEntry(index=index), MpvEntryFailed(detail=detail):
                return publish_event(
                    engine.events, StreamCrashed(index, mpv_load_error(detail))
                )
            case _:
                return io_pure(None)

    return io_bind(remove_mpv_entry(engine, event.entry_id), reported)


def watch_mpv_events(engine: MpvEngine, connection: IpcConnection) -> None:
    while True:
        try:
            line = connection.reader.readline()
        except OSError, ValueError:
            line = ""
        if not line:
            io_run(report_mpv_connection_lost(engine, connection))
            return
        event = parse_ipc_event(line)
        if event is not None:
            io_run(handle_mpv_event(engine, event))


def report_mpv_connection_lost(
    engine: MpvEngine, connection: IpcConnection
) -> IO[None]:
    def reported(state: MpvState) -> IO[None]:
        match state:
            case MpvState(closed=True) | MpvState(session=None):
                return io_pure(None)
            case MpvState(session=MpvSession(event_connection=watched)) if (
                watched is not connection
            ):
                return io_pure(None)
            case MpvState(
                session=MpvSession(process=process),
                pending=(MpvEntry(index=crashed_index), *_),
            ):
                return io_bind(
                    waited_exit_code(process),
                    lambda exit_code: publish_event(
                        engine.events,
                        StreamCrashed(
                            crashed_index,
                            PlayerExitError(
                                exit_code=exit_code,
                                standard_error="mpv exited unexpectedly",
                            ),
                        ),
                    ),
                )
            case _:
                return io_pure(None)

    return io_bind(read_reference(engine.state), reported)


def waited_exit_code(process: subprocess.Popen[bytes]) -> IO[int | None]:
    def waited() -> int | None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            return process.wait(timeout=0.5)
        return None

    return io(waited)


def mpv_engine_close(engine: MpvEngine) -> IO[None]:
    def closed(state: MpvState) -> IO[None]:
        def discarded(_: None) -> IO[None]:
            return discard_session(state.session)

        return io_bind(quit_running_mpv(state.session), discarded)

    def marked_closed(state: MpvState) -> IO[None]:
        return io_bind(
            modify_reference(
                engine.state, lambda current: replace(current, closed=True)
            ),
            lambda _: closed(state),
        )

    return io_bind(read_reference(engine.state), marked_closed)


def quit_running_mpv(session: MpvSession | None) -> IO[None]:
    match session:
        case MpvSession(process=process, command_connection=connection) if (
            process.poll() is None
        ):
            return io_bind(
                send_ipc_command(connection, ("quit",), ignored_payload),
                lambda _: io(lambda: killed_after_quit(process)),
            )
        case _:
            return io_pure(None)


def killed_after_quit(process: subprocess.Popen[bytes]) -> None:
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
