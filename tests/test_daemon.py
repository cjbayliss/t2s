from pathlib import Path

import pytest

from t2s.daemon import send_request, start_server, stop_server


def test_daemon_receives_queued_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = start_server()
    try:
        send_request("queued document")
        assert server.requests.get(timeout=2) == "queued document"
    finally:
        stop_server(server)
