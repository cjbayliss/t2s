import functools
import os
import queue
import socket
import stat
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

from t2s.errors import (
    DaemonAlreadyListening,
    DaemonFailure,
    DaemonListenFailed,
    DaemonPathNotASocket,
    DaemonRuntimeDirectoryInvalid,
    DaemonUnreachable,
)
from t2s.monads import (
    IO,
    Failure,
    Result,
    Success,
    io,
    io_bind,
    io_pure,
    io_result_bind,
)

maximum_socket_path_bytes: Final = 100


@final
@dataclass(frozen=True, slots=True)
class DaemonServer:
    socket_path: Path
    listener: socket.socket
    requests: queue.Queue[str]


@final
@dataclass(frozen=True, slots=True)
class SocketPathAbsent:
    pass


@final
@dataclass(frozen=True, slots=True)
class SocketPathStale:
    pass


@final
@dataclass(frozen=True, slots=True)
class SocketPathOccupied:
    pass


@final
@dataclass(frozen=True, slots=True)
class SocketPathForeign:
    pass


@final
@dataclass(frozen=True, slots=True)
class SocketProbeFailed:
    detail: str


type SocketProbe = (
    SocketPathAbsent
    | SocketPathStale
    | SocketPathOccupied
    | SocketPathForeign
    | SocketProbeFailed
)


def runtime_directory(
    environment: Mapping[str, str],
) -> Result[Path, DaemonRuntimeDirectoryInvalid]:
    match environment.get("XDG_RUNTIME_DIR"):
        case None:
            return Success(Path(tempfile.gettempdir()))
        case str() as value if value and Path(value).is_absolute():
            return Success(Path(value))
        case str() as value:
            return Failure(DaemonRuntimeDirectoryInvalid(value))


def socket_path(runtime_directory: Path, user_id: int) -> Path:
    candidate = runtime_directory / f"t2s-{user_id}.sock"
    return (
        candidate
        if len(os.fsencode(candidate)) < maximum_socket_path_bytes
        else Path(tempfile.gettempdir()) / f"t2s-{user_id}.sock"
    )


def start_server() -> IO[Result[DaemonServer, DaemonFailure]]:
    return io_result_bind(daemon_socket_path(), listen_on)


def send_request(text: str) -> IO[Result[None, DaemonFailure]]:
    return io_result_bind(
        daemon_socket_path(), lambda path: deliver_request(text, path)
    )


def daemon_socket_path() -> IO[Result[Path, DaemonFailure]]:
    def resolved() -> Result[Path, DaemonFailure]:
        match runtime_directory(os.environ):
            case Failure(error):
                return Failure(error)
            case Success(directory):
                return Success(socket_path(directory, os.getuid()))

    return io(resolved)


def listen_on(path: Path) -> IO[Result[DaemonServer, DaemonFailure]]:
    return io_result_bind(clear_socket_path(path), lambda _: open_listener(path))


def clear_socket_path(path: Path) -> IO[Result[None, DaemonFailure]]:
    def cleared(probe: SocketProbe) -> IO[Result[None, DaemonFailure]]:
        match probe:
            case SocketPathAbsent():
                return io_pure(Success(None))
            case SocketPathStale():
                return remove_stale_socket(path)
            case SocketPathOccupied():
                return io_pure(Failure(DaemonAlreadyListening(path)))
            case SocketPathForeign():
                return io_pure(Failure(DaemonPathNotASocket(path)))
            case SocketProbeFailed(detail):
                return io_pure(Failure(DaemonListenFailed(path, detail)))

    return io_bind(probe_socket_path(path), cleared)


def probe_socket_path(path: Path) -> IO[SocketProbe]:
    def probed(status: os.stat_result | None) -> IO[SocketProbe]:
        match status:
            case None:
                return io_pure(SocketPathAbsent())
            case _ if not stat.S_ISSOCK(status.st_mode):
                return io_pure(SocketPathForeign())
            case _:
                return connect_probe(path)

    return io_bind(socket_status(path), probed)


def socket_status(path: Path) -> IO[os.stat_result | None]:
    def probed() -> os.stat_result | None:
        try:
            return path.lstat()
        except FileNotFoundError:
            return None

    return io(probed)


def connect_probe(path: Path) -> IO[SocketProbe]:
    def probed() -> SocketProbe:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError, FileNotFoundError:
            return SocketPathStale()
        except OSError as exception:
            return SocketProbeFailed(str(exception))
        else:
            return SocketPathOccupied()
        finally:
            probe.close()

    return io(probed)


def remove_stale_socket(path: Path) -> IO[Result[None, DaemonFailure]]:
    def removed() -> Result[None, DaemonFailure]:
        try:
            path.unlink(missing_ok=True)
        except OSError as exception:
            return Failure(DaemonListenFailed(path, str(exception)))
        return Success(None)

    return io(removed)


def open_listener(path: Path) -> IO[Result[DaemonServer, DaemonFailure]]:
    def opened() -> Result[DaemonServer, DaemonFailure]:
        try:
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(path))
            path.chmod(0o600)
            listener.listen()
        except OSError as exception:
            return Failure(DaemonListenFailed(path, str(exception)))
        requests: queue.Queue[str] = queue.Queue()
        threading.Thread(
            target=receive_requests, args=(listener, requests), daemon=True
        ).start()
        return Success(DaemonServer(path, listener, requests))

    return io(opened)


def receive_requests(listener: socket.socket, requests: queue.Queue[str]) -> None:
    while True:
        try:
            connection, _ = listener.accept()
        except OSError:
            return
        with connection:
            chunks = tuple(iter(functools.partial(connection.recv, 65536), b""))
            request = decoded_request(chunks)
            if request is not None:
                requests.put(request)


def decoded_request(chunks: Sequence[bytes]) -> str | None:
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError:
        return None


def deliver_request(text: str, path: Path) -> IO[Result[None, DaemonFailure]]:
    def delivered() -> Result[None, DaemonFailure]:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.connect(str(path))
                connection.sendall(text.encode("utf-8"))
                connection.shutdown(socket.SHUT_WR)
        except OSError as exception:
            return Failure(DaemonUnreachable(path, str(exception)))
        return Success(None)

    return io(delivered)


def stop_server(server: DaemonServer) -> IO[None]:
    def stopped() -> None:
        server.listener.close()
        server.socket_path.unlink(missing_ok=True)

    return io(stopped)
