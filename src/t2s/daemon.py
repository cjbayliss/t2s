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
from t2s.monads import IO, Failure, Result, Success, io

maximum_socket_path_bytes: Final = 100


@final
@dataclass(frozen=True, slots=True)
class DaemonServer:
    socket_path: Path
    listener: socket.socket
    requests: queue.Queue[str]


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
    def started() -> Result[DaemonServer, DaemonFailure]:
        match runtime_directory(os.environ):
            case Failure(error):
                return Failure(error)
            case Success(directory):
                return bind_listening_server(socket_path(directory, os.getuid()))

    return io(started)


def bind_listening_server(path: Path) -> Result[DaemonServer, DaemonFailure]:
    match clear_socket_path(path):
        case Failure(error):
            return Failure(error)
        case Success(None):
            return open_listener(path)


def clear_socket_path(path: Path) -> Result[None, DaemonFailure]:
    try:
        path_status = path.lstat()
    except FileNotFoundError:
        return Success(None)
    if not stat.S_ISSOCK(path_status.st_mode):
        return Failure(DaemonPathNotASocket(path))
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(str(path))
    except ConnectionRefusedError, FileNotFoundError:
        return remove_stale_socket(path)
    except OSError as exception:
        return Failure(DaemonListenFailed(path, str(exception)))
    else:
        return Failure(DaemonAlreadyListening(path))
    finally:
        probe.close()


def remove_stale_socket(path: Path) -> Result[None, DaemonFailure]:
    try:
        path.unlink(missing_ok=True)
    except OSError as exception:
        return Failure(DaemonListenFailed(path, str(exception)))
    return Success(None)


def open_listener(path: Path) -> Result[DaemonServer, DaemonFailure]:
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


def receive_requests(listener: socket.socket, requests: queue.Queue[str]) -> None:
    while True:
        try:
            connection, _ = listener.accept()
        except OSError:
            return
        with connection:
            chunks: list[bytes] = []
            while chunk := connection.recv(65536):
                chunks.append(chunk)
            if (request := decoded_request(chunks)) is not None:
                requests.put(request)


def decoded_request(chunks: Sequence[bytes]) -> str | None:
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError:
        return None


def send_request(text: str) -> IO[Result[None, DaemonFailure]]:
    def sent() -> Result[None, DaemonFailure]:
        match runtime_directory(os.environ):
            case Failure(error):
                return Failure(error)
            case Success(directory):
                return deliver_request(text, socket_path(directory, os.getuid()))

    return io(sent)


def deliver_request(text: str, path: Path) -> Result[None, DaemonFailure]:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(str(path))
            connection.sendall(text.encode("utf-8"))
            connection.shutdown(socket.SHUT_WR)
    except OSError as exception:
        return Failure(DaemonUnreachable(path, str(exception)))
    return Success(None)


def stop_server(server: DaemonServer) -> IO[None]:
    def stopped() -> None:
        server.listener.close()
        server.socket_path.unlink(missing_ok=True)

    return io(stopped)
