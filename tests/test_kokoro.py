from pathlib import Path

import pytest

import t2s.kokoro
from t2s.kokoro import (
    KokoroFiles,
    KokoroSettings,
    download_kokoro_file,
    ensure_kokoro_files,
    kokoro_command,
    parse_kokoro_settings,
    resolve_kokoro_data_directory,
)
from t2s.monads import Failure, Success, io_run


def test_parse_kokoro_settings_defaults() -> None:
    assert parse_kokoro_settings(()) == Success(
        KokoroSettings(
            voice=None,
            lang="en-us",
            speed=1.0,
            model=None,
            voices=None,
        )
    )


def test_parse_kokoro_settings_overrides() -> None:
    assert parse_kokoro_settings(
        (
            "voice=bf_emma,af_sarah",
            "lang=en-gb",
            "speed=1.5",
        )
    ) == Success(
        KokoroSettings(
            voice="bf_emma,af_sarah",
            lang="en-gb",
            speed=1.5,
            model=None,
            voices=None,
        )
    )


def test_parse_kokoro_settings_rejects_unknown_option() -> None:
    match parse_kokoro_settings(("nonsense=1",)):
        case Failure(error):
            assert "unknown kokoro option 'nonsense'" in error.message
            assert "voice, lang, speed, model, voices" in error.message
        case _:
            pytest.fail("expected a failure")


def test_parse_kokoro_settings_rejects_missing_value() -> None:
    match parse_kokoro_settings(("speed",)):
        case Failure(error):
            assert "malformed kokoro option 'speed'" in error.message
        case _:
            pytest.fail("expected a failure")


def test_parse_kokoro_settings_rejects_bad_number() -> None:
    match parse_kokoro_settings(("speed=quick",)):
        case Failure(error):
            assert "kokoro option 'speed' expects a number, got 'quick'" in (
                error.message
            )
        case _:
            pytest.fail("expected a failure")


def test_resolve_kokoro_data_directory_uses_absolute_xdg_data_home() -> None:
    directory = resolve_kokoro_data_directory(
        {"XDG_DATA_HOME": "/tmp/data"}, Path("/home/user")
    )
    assert directory == Path("/tmp/data/t2s/kokoro")


def test_resolve_kokoro_data_directory_falls_back_to_home() -> None:
    home = Path("/home/user")
    relative = resolve_kokoro_data_directory({"XDG_DATA_HOME": "relative"}, home)
    empty = resolve_kokoro_data_directory({}, home)
    expected = home / ".local" / "share" / "t2s" / "kokoro"
    assert relative == expected
    assert empty == expected


def test_kokoro_command_without_voice() -> None:
    files = KokoroFiles(model=Path("/data/model.onnx"), voices=Path("/data/voices.bin"))
    command = kokoro_command("kokoro-tts", KokoroSettings(), files)
    assert command == (
        "kokoro-tts",
        "-",
        "--model",
        "/data/model.onnx",
        "--voices",
        "/data/voices.bin",
        "--lang",
        "en-us",
        "--speed",
        "1.0",
    )


def test_kokoro_command_with_voice() -> None:
    files = KokoroFiles(model=Path("/data/model.onnx"), voices=Path("/data/voices.bin"))
    command = kokoro_command("kokoro-tts", KokoroSettings(voice="af_sarah"), files)
    assert command[6:8] == ("--voice", "af_sarah")


def test_download_kokoro_file_copies_url_contents(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    source.write_bytes(b"model bytes")
    target = tmp_path / "nested" / "kokoro-v1.0.onnx"
    match io_run(download_kokoro_file(target, source.as_uri(), "model")):
        case Success(downloaded):
            assert downloaded == target
        case _:
            pytest.fail("expected success")
    assert target.read_bytes() == b"model bytes"
    assert not target.with_name(target.name + ".download").exists()


def test_download_kokoro_file_reports_missing_source(tmp_path: Path) -> None:
    target = tmp_path / "kokoro-v1.0.onnx"
    missing = tmp_path / "missing.onnx"
    match io_run(download_kokoro_file(target, missing.as_uri(), "model")):
        case Failure(error):
            assert "could not download the kokoro model" in error.message
        case _:
            pytest.fail("expected a failure")
    assert not target.exists()
    assert not target.with_name(target.name + ".download").exists()


def test_ensure_kokoro_files_downloads_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_source = tmp_path / "model-source.onnx"
    model_source.write_bytes(b"model bytes")
    voices_source = tmp_path / "voices-source.bin"
    voices_source.write_bytes(b"voices bytes")

    monkeypatch.setattr(t2s.kokoro, "model_url", model_source.as_uri())
    monkeypatch.setattr(t2s.kokoro, "voices_url", voices_source.as_uri())
    data_directory = tmp_path / "xdg" / "t2s" / "kokoro"
    match io_run(ensure_kokoro_files(KokoroSettings(), data_directory)):
        case Success(files):
            assert files.model == data_directory / "kokoro-v1.0.onnx"
            assert files.voices == data_directory / "voices-v1.0.bin"
            assert files.model.read_bytes() == b"model bytes"
            assert files.voices.read_bytes() == b"voices bytes"
        case _:
            pytest.fail("expected success")
    assert not list(tmp_path.rglob("*.download"))


def test_ensure_kokoro_files_keeps_existing_files(tmp_path: Path) -> None:
    data_directory = tmp_path / "t2s" / "kokoro"
    data_directory.mkdir(parents=True)
    model = data_directory / "kokoro-v1.0.onnx"
    model.write_bytes(b"model")
    voices = data_directory / "voices-v1.0.bin"
    voices.write_bytes(b"voices")
    match io_run(ensure_kokoro_files(KokoroSettings(), data_directory)):
        case Success(files):
            assert files == KokoroFiles(model=model, voices=voices)
        case _:
            pytest.fail("expected success")
    assert not list(tmp_path.rglob("*.download"))


def test_ensure_kokoro_files_honors_overrides(tmp_path: Path) -> None:
    model = tmp_path / "custom.onnx"
    model.write_bytes(b"model")
    voices = tmp_path / "custom.bin"
    voices.write_bytes(b"voices")
    settings = KokoroSettings(model=str(model), voices=str(voices))
    match io_run(ensure_kokoro_files(settings, tmp_path / "unused")):
        case Success(files):
            assert files == KokoroFiles(model=model, voices=voices)
        case _:
            pytest.fail("expected success")
    assert not (tmp_path / "unused").exists()
