import os
import pty
import subprocess
import sys
import threading
from pathlib import Path
from typing import Final

import pytest
from conftest import REPO, Fakes, texts_played, wait_until

pytestmark: Final = pytest.mark.skipif(
    not hasattr(pty, "openpty"), reason="requires pty support"
)


def spawn(
    fakes: Fakes,
    tmp_path: Path,
    doc: Path,
    environment_extra: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[bytes], int, int, Path]:
    master, slave = pty.openpty()
    output_read_file_descriptor, output_write_file_descriptor = os.pipe()
    error_log_path = tmp_path / "stderr.log"
    environment = os.environ.copy()
    fake_directory = Path(fakes.mpv_binary).parent
    environment["PATH"] = f"{fake_directory}{os.pathsep}{environment.get('PATH', '')}"
    environment.update(environment_extra or {})
    with open(error_log_path, "wb") as error_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "t2s",
                "-B",
                "say",
                "--backend-bin",
                fakes.say_binary,
                "--cache-dir",
                str(tmp_path / "cache"),
                str(doc),
            ],
            stdin=slave,
            stdout=output_write_file_descriptor,
            stderr=error_file,
            env=environment,
            close_fds=True,
            cwd=REPO,
        )
    os.close(slave)
    os.close(output_write_file_descriptor)
    return process, master, output_read_file_descriptor, error_log_path


def read_loop(file_descriptor: int, buffer: bytearray) -> None:
    while True:
        try:
            chunk = os.read(file_descriptor, 4096)
        except OSError:
            break
        if not chunk:
            break
        buffer.extend(chunk)


def cleanup(
    process: subprocess.Popen[bytes],
    master: int,
    output_read_file_descriptor: int,
    reader: threading.Thread,
) -> None:
    if process.poll() is None:
        process.kill()
        process.wait()
    os.close(master)
    os.close(output_read_file_descriptor)
    reader.join(timeout=2)


def quit_if_running(process: subprocess.Popen[bytes], master: int) -> int:
    if process.poll() is None:
        os.write(master, b"q")
    return process.wait(timeout=10)


def test_chained_advance_without_keys(fakes: Fakes, tmp_path: Path) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text("First paragraph words.\n\nSecond paragraph words.")

    process, master, output_read_file_descriptor, _ = spawn(fakes, tmp_path, doc)
    buffer = bytearray()
    reader = threading.Thread(
        target=read_loop, args=(output_read_file_descriptor, buffer), daemon=True
    )
    reader.start()

    try:
        assert wait_until(lambda: b"1/2" in buffer), bytes(buffer)
        assert wait_until(lambda: b"2/2" in bytes(buffer)), bytes(buffer)
        assert wait_until(
            lambda: (
                fakes.mpv_log.exists()
                and len(fakes.mpv_log.read_text().splitlines()) == 2
            )
        ), "both paragraphs played"
        exit_code = quit_if_running(process, master)
        assert exit_code == 0, exit_code
        assert texts_played(fakes.say_log, fakes.mpv_log) == [
            "First paragraph words.",
            "Second paragraph words.",
        ]
    finally:
        cleanup(process, master, output_read_file_descriptor, reader)


def test_playback_error_waits_for_space(fakes: Fakes, tmp_path: Path) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text("only paragraph")

    process, master, output_read_file_descriptor, error_log_path = spawn(
        fakes, tmp_path, doc, {"FAKE_MPV_FAIL_AT": "1"}
    )
    buffer = bytearray()
    reader = threading.Thread(
        target=read_loop, args=(output_read_file_descriptor, buffer), daemon=True
    )
    reader.start()

    try:
        assert wait_until(lambda: b"device error" in buffer), bytes(buffer)
        error_log_text = error_log_path.read_text()
        assert "playback failed" in error_log_text
        os.write(master, b" ")
        assert wait_until(
            lambda: (
                fakes.mpv_log.exists()
                and len(fakes.mpv_log.read_text().splitlines()) == 1
            )
        ), "replayed after error"
        assert quit_if_running(process, master) == 1
    finally:
        cleanup(process, master, output_read_file_descriptor, reader)


def test_corrupt_file_pauses_and_n_skips(fakes: Fakes, tmp_path: Path) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text("first paragraph with CRASHER inside.\n\nsecond paragraph is fine.")

    process, master, output_read_file_descriptor, error_log_path = spawn(
        fakes, tmp_path, doc, {"FAKE_SAY_CORRUPT_TEXT": "CRASHER"}
    )
    buffer = bytearray()
    reader = threading.Thread(
        target=read_loop, args=(output_read_file_descriptor, buffer), daemon=True
    )
    reader.start()

    try:
        assert wait_until(lambda: b"1/2" in buffer), bytes(buffer)
        assert wait_until(lambda: b"space: retry" in buffer), bytes(buffer)
        error_log_text = error_log_path.read_text()
        assert "could not render paragraph" in error_log_text
        assert "file does not start with RIFF id" in error_log_text
        played = texts_played(fakes.say_log, fakes.mpv_log)
        assert "first paragraph with CRASHER inside." not in played
        os.write(master, b"n")
        assert wait_until(lambda: b"2/2" in buffer), bytes(buffer)
        assert wait_until(lambda: b"done (with errors)" in buffer), bytes(buffer)
        assert process.wait(timeout=10) == 1
        assert "second paragraph is fine." in texts_played(fakes.say_log, fakes.mpv_log)
    finally:
        cleanup(process, master, output_read_file_descriptor, reader)
