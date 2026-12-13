import queue
from pathlib import Path

import pytest

from t2s.app import Arguments, RunMode, arguments_from_namespace
from t2s.cli import build_parser, prepare_app, queued_paragraphs
from t2s.monads import Failure, io_run
from t2s.pure import (
    baked_gap_milliseconds,
    engine_choice,
    resolve_backend_binary,
    resolve_cache_directory,
    say_command,
)


def test_arguments_from_namespace_maps_defaults_and_overrides() -> None:
    defaults = arguments_from_namespace(build_parser().parse_args([]))
    assert defaults == Arguments(
        file="-",
        backend="kokoro",
        backend_options=("voice=bf_emma,af_sarah",),
        backend_binary=None,
        width=72,
        start=1,
        split_long=None,
        ahead=20,
        cache_directory=None,
        cache_limit_megabytes=256.0,
        gap_milliseconds=1000,
        player="mpv",
        speed=1.0,
        run_mode="foreground",
    )
    say_defaults = arguments_from_namespace(build_parser().parse_args(["-B", "say"]))
    assert say_defaults.backend_options == ()
    overrides = arguments_from_namespace(
        build_parser().parse_args(
            [
                "book.txt",
                "-B",
                "say",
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
                "--gap",
                "150",
                "--player",
                "test",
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
        gap_milliseconds=150,
        player="test",
        speed=1.75,
        run_mode="foreground",
    )


@pytest.mark.parametrize(
    ("option", "run_mode"),
    [
        ("-d", "daemon"),
        ("--daemon", "daemon"),
        ("-c", "client"),
        ("--client", "client"),
    ],
)
def test_daemon_mode_options(option: str, run_mode: RunMode) -> None:
    arguments = arguments_from_namespace(build_parser().parse_args([option]))
    assert arguments.run_mode == run_mode


def test_daemon_batches_queued_documents_as_paragraphs() -> None:
    requests: queue.Queue[str] = queue.Queue()
    requests.put("Chapter two.\n\nSecond paragraph.")
    requests.put("Chapter three.")
    assert queued_paragraphs(requests, None) == (
        "Chapter two.",
        "Second paragraph.",
        "Chapter three.",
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


def test_engine_choice_maps_every_player_to_mpv() -> None:
    assert engine_choice("mpv") == "mpv"
    assert engine_choice("test") == "mpv"


def test_baked_gap_milliseconds_follows_engine_and_speed() -> None:
    assert baked_gap_milliseconds(300, 1.0, "mpv") == 300
    assert baked_gap_milliseconds(300, 1.5, "mpv") == 200
    assert baked_gap_milliseconds(300, 1.0, "test") == 0
    assert baked_gap_milliseconds(0, 1.0, "mpv") == 0
    assert baked_gap_milliseconds(-5, 1.0, "mpv") == 0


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
