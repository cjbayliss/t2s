import os
import stat
import tempfile
from pathlib import Path

import pytest

from t2s import daemon
from t2s.errors import (
    DaemonPathNotASocket,
    DaemonRuntimeDirectoryInvalid,
    DaemonUnreachable,
)
from t2s.monads import Failure, Success, io_run


def test_daemon_socket_is_private(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        daemon,
        "socket_path",
        lambda runtime_directory, user_id: (
            Path("/tmp") / f"t2s-test-{os.getpid()}-{tmp_path.name}.sock"
        ),
    )
    match io_run(daemon.start_server()):
        case Success(server):
            try:
                assert stat.S_IMODE(server.socket_path.stat().st_mode) == 0o600
            finally:
                io_run(daemon.stop_server(server))
        case _:
            raise AssertionError("expected the daemon server to start")


def test_daemon_refuses_to_replace_non_socket_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "daemon.sock"
    monkeypatch.setattr(daemon, "socket_path", lambda runtime_directory, user_id: path)
    path.write_text("do not replace", encoding="utf-8")
    match io_run(daemon.start_server()):
        case Failure(DaemonPathNotASocket(failed_path)):
            assert failed_path == path
        case _:
            raise AssertionError("expected a non-socket path failure")
    assert path.read_text(encoding="utf-8") == "do not replace"


def test_daemon_receives_queued_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        daemon,
        "socket_path",
        lambda runtime_directory, user_id: (
            Path("/tmp") / f"t2s-test-{os.getpid()}-{tmp_path.name}.sock"
        ),
    )
    match io_run(daemon.start_server()):
        case Success(server):
            try:
                match io_run(daemon.send_request("queued document")):
                    case Success(None):
                        assert server.requests.get(timeout=2) == "queued document"
                    case _:
                        raise AssertionError("expected the request to be delivered")
            finally:
                io_run(daemon.stop_server(server))
        case _:
            raise AssertionError("expected the daemon server to start")


def test_runtime_directory_falls_back_to_tempdir_when_unset() -> None:
    match daemon.runtime_directory({}):
        case Success(directory):
            assert directory == Path(tempfile.gettempdir())
        case _:
            raise AssertionError("expected the tempdir fallback")


def test_runtime_directory_accepts_absolute_xdg_runtime_dir() -> None:
    match daemon.runtime_directory({"XDG_RUNTIME_DIR": "/run/user/9"}):
        case Success(directory):
            assert directory == Path("/run/user/9")
        case _:
            raise AssertionError("expected an absolute directory to be accepted")


@pytest.mark.parametrize("value", ["", "relative/dir"])
def test_runtime_directory_rejects_empty_and_relative_values(value: str) -> None:
    match daemon.runtime_directory({"XDG_RUNTIME_DIR": value}):
        case Failure(DaemonRuntimeDirectoryInvalid(invalid)):
            assert invalid == value
        case _:
            raise AssertionError("expected an invalid runtime directory failure")


def test_send_request_to_absent_daemon_reports_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/nonexistent-t2s-runtime-dir")
    match io_run(daemon.send_request("hello")):
        case Failure(DaemonUnreachable(path, _)):
            assert path == Path("/nonexistent-t2s-runtime-dir") / (
                f"t2s-{os.getuid()}.sock"
            )
        case _:
            raise AssertionError("expected an unreachable daemon failure")
