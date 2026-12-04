from pathlib import Path

import pytest

from t2s.app import Arguments, arguments_from_namespace
from t2s.cli import build_parser, prepare_app
from t2s.monads import Failure, io_run
from t2s.pure import (
    baked_gap_milliseconds,
    engine_choice,
    resolve_backend_binary,
    resolve_cache_directory,
    resolve_play_binary,
    say_command,
)


def test_arguments_from_namespace_maps_defaults_and_overrides() -> None:
    defaults = arguments_from_namespace(build_parser().parse_args([]))
    assert defaults == Arguments(
        file="-",
        backend="say",
        backend_options=(),
        backend_binary=None,
        width=72,
        start=1,
        split_long=None,
        ahead=3,
        cache_directory=None,
        cache_limit_megabytes=256.0,
        play_binary=None,
        gap_milliseconds=0,
        player="auto",
        speed=1.0,
    )
    overrides = arguments_from_namespace(
        build_parser().parse_args(
            [
                "book.txt",
                "-O",
                "voice=Fred",
                "-O",
                "r=190",
                "--backend-bin",
                "/bin/say",
                "--width",
                "40",
                "--start",
                "7",
                "--split-long",
                "1200",
                "--ahead",
                "5",
                "--cache-dir",
                "/tmp/c",
                "--cache-limit-mb",
                "10.5",
                "--play-bin",
                "/bin/afplay",
                "--gap",
                "150",
                "--player",
                "afplay",
                "--speed",
                "1.75",
            ]
        )
    )
    assert overrides == Arguments(
        file="book.txt",
        backend="say",
        backend_options=("voice=Fred", "r=190"),
        backend_binary="/bin/say",
        width=40,
        start=7,
        split_long=1200,
        ahead=5,
        cache_directory="/tmp/c",
        cache_limit_megabytes=10.5,
        play_binary="/bin/afplay",
        gap_milliseconds=150,
        player="afplay",
        speed=1.75,
    )


def test_resolve_backend_binary_precedence() -> None:
    assert (
        resolve_backend_binary("say", "/explicit", {"T2S_BACKEND_BIN": "/environment"})
        == "/explicit"
    )
    assert (
        resolve_backend_binary("say", None, {"T2S_BACKEND_BIN": "/environment"})
        == "/environment"
    )
    assert resolve_backend_binary("say", None, {}) == "say"
    assert resolve_backend_binary("kokoro", None, {}) == "kokoro-tts"
    assert resolve_backend_binary("espeak", None, {}) == "espeak"


def test_resolve_play_binary_precedence() -> None:
    assert (
        resolve_play_binary("/explicit", {"T2S_PLAY_BIN": "/environment"}, "afplay")
        == "/explicit"
    )
    assert (
        resolve_play_binary(None, {"T2S_PLAY_BIN": "/environment"}, "afplay")
        == "/environment"
    )
    assert resolve_play_binary(None, {}, "afplay") == "afplay"
    assert resolve_play_binary(None, {}, "auto") == "afplay"
    assert resolve_play_binary(None, {}, "ffplay") == "ffplay"
    assert resolve_play_binary(None, {}, "mpv") == "mpv"


def test_resolve_cache_directory_precedence() -> None:
    assert resolve_cache_directory("/c", {}, Path.home()) == Path("/c")
    assert resolve_cache_directory(
        None, {"XDG_CACHE_HOME": "/xdg"}, Path("/Users/me")
    ) == Path("/xdg/t2s")
    assert resolve_cache_directory(None, {}, Path("/Users/me")) == Path(
        "/Users/me/.cache/t2s"
    )


def test_resolve_cache_directory_ignores_relative_xdg_cache_home() -> None:
    assert resolve_cache_directory(None, {"XDG_CACHE_HOME": "rel"}, Path("/u")) == Path(
        "/u/.cache/t2s"
    )


def test_engine_choice_matrix() -> None:
    assert engine_choice("afplay", True) == "afplay"
    assert engine_choice("afplay", False) == "afplay"
    assert engine_choice("ffplay", True) == "ffplay"
    assert engine_choice("ffplay", False) == "ffplay"
    assert engine_choice("mpv", True) == "mpv"
    assert engine_choice("mpv", False) == "mpv"
    assert engine_choice("test", False) == "test"
    assert engine_choice("miniaudio", True) == "miniaudio"
    assert engine_choice("miniaudio", False) == "missing-miniaudio"
    assert engine_choice("auto", True) == "miniaudio"
    assert engine_choice("auto", False) == "afplay-fallback"


def test_baked_gap_milliseconds_follows_engine_and_speed() -> None:
    assert baked_gap_milliseconds(300, 1.0, "ffplay") == 300
    assert baked_gap_milliseconds(300, 1.5, "afplay") == 200
    assert baked_gap_milliseconds(300, 1.0, "mpv") == 300
    assert baked_gap_milliseconds(300, 1.75, "afplay-fallback") == 171
    assert baked_gap_milliseconds(300, 1.0, "miniaudio") == 0
    assert baked_gap_milliseconds(300, 1.0, "test") == 0
    assert baked_gap_milliseconds(0, 1.0, "ffplay") == 0
    assert baked_gap_milliseconds(-5, 1.0, "ffplay") == 0


def test_say_command_translates_options_and_appends_wave_output() -> None:
    assert say_command("say", (), "LEI16@48000") == (
        "say",
        "--file-format",
        "WAVE",
        "--data-format",
        "LEI16@48000",
    )
    assert say_command(
        "/bin/say", ("voice=Fred", "r=44", "verbose"), "LEI16@22050"
    ) == (
        "/bin/say",
        "--voice",
        "Fred",
        "-r",
        "44",
        "--verbose",
        "--file-format",
        "WAVE",
        "--data-format",
        "LEI16@22050",
    )


@pytest.mark.parametrize("speed", ("0.4", "3.1"))
def test_prepare_app_rejects_speed_out_of_range(speed: str) -> None:
    arguments = arguments_from_namespace(build_parser().parse_args(["--speed", speed]))
    match io_run(prepare_app(arguments, "hello")):
        case Failure(error):
            assert error.exit_code == 2
            assert "--speed" in error.message
        case _:
            raise AssertionError("expected out-of-range speed to fail")
