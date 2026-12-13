import os
import stat
from pathlib import Path

import pytest

from t2s import daemon


def test_daemon_socket_is_private(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        daemon,
        "socket_path",
        lambda environment, user_id: (
            Path("/tmp") / f"t2s-test-{os.getpid()}-{tmp_path.name}.sock"
        ),
    )
    server = daemon.start_server()
    try:
        assert stat.S_IMODE(server.socket_path.stat().st_mode) == 0o600
    finally:
        daemon.stop_server(server)


def test_daemon_refuses_to_replace_non_socket_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "daemon.sock"
    monkeypatch.setattr(daemon, "socket_path", lambda environment, user_id: path)
    path.write_text("do not replace", encoding="utf-8")
    with pytest.raises(OSError, match="refusing to replace non-socket path"):
        daemon.start_server()
    assert path.read_text(encoding="utf-8") == "do not replace"


def test_daemon_receives_queued_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        daemon,
        "socket_path",
        lambda environment, user_id: (
            Path("/tmp") / f"t2s-test-{os.getpid()}-{tmp_path.name}.sock"
        ),
    )
    server = daemon.start_server()
    try:
        daemon.send_request("queued document")
        assert server.requests.get(timeout=2) == "queued document"
    finally:
        daemon.stop_server(server)
