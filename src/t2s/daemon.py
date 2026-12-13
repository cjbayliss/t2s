import os
import queue
import socket
import stat
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import final


@final
@dataclass(frozen=True, slots=True)
class DaemonServer:
    socket_path: Path
    listener: socket.socket
    requests: queue.Queue[str]


def socket_path(environment: Mapping[str, str], user_id: int) -> Path:
    runtime_directory = environment.get("XDG_RUNTIME_DIR", tempfile.gettempdir())
    candidate = Path(runtime_directory) / f"t2s-{user_id}.sock"
    return (
        candidate
        if len(os.fsencode(candidate)) < 100
        else Path(tempfile.gettempdir()) / f"t2s-{user_id}.sock"
    )


def start_server() -> DaemonServer:
    path = socket_path(os.environ, os.getuid())
    try:
        path_status = path.lstat()
    except FileNotFoundError:
        path_status = None
    if path_status is not None:
        if not stat.S_ISSOCK(path_status.st_mode):
            raise OSError(f"refusing to replace non-socket path {path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError, FileNotFoundError:
            path.unlink(missing_ok=True)
        else:
            raise OSError(f"a t2s daemon is already listening at {path}")
        finally:
            probe.close()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    path.chmod(0o600)
    listener.listen()
    requests: queue.Queue[str] = queue.Queue()
    threading.Thread(
        target=receive_requests, args=(listener, requests), daemon=True
    ).start()
    return DaemonServer(path, listener, requests)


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
            if chunks:
                requests.put(b"".join(chunks).decode("utf-8", "replace"))


def send_request(text: str) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(str(socket_path(os.environ, os.getuid())))
        connection.sendall(text.encode("utf-8"))
        connection.shutdown(socket.SHUT_WR)


def stop_server(server: DaemonServer) -> None:
    server.listener.close()
    server.socket_path.unlink(missing_ok=True)
