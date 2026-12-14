import queue
from operator import attrgetter
from pathlib import Path

import pytest

from t2s.app import Arguments, RunMode, arguments_from_namespace
from t2s.cli import build_parser, queued_paragraphs
from t2s.monads import Failure, Success
from t2s.pure import (
    baked_gap_milliseconds,
    engine_choice,
    resolve_backend_binary,
    resolve_cache_directory,
    say_command,
)


def parsed(arguments: list[str]) -> Arguments:
    match arguments_from_namespace(build_parser().parse_args(arguments)):
        case Success(value):
            return value
        case Failure(error):
            raise AssertionError(f"unexpected failure: {error}")


def test_arguments_from_namespace_maps_defaults_and_overrides() -> None:
    defaults = parsed([])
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
    say_defaults = parsed(["-B", "say"])
    assert say_defaults.backend_options == ()
    mlx_defaults = parsed(["-B", "kokoro-mlx"])
    assert mlx_defaults.backend == "kokoro-mlx"
    assert mlx_defaults.backend_options == ("voice=bf_emma,af_sarah",)
    overrides = parsed(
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
    assert parsed([option]).run_mode == run_mode


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--speed", "0.4"),
        ("--speed", "3.1"),
        ("--ahead", "-1"),
        ("--gap", "-1"),
    ],
)
def test_out_of_range_numeric_options_are_rejected(option: str, value: str) -> None:
    match arguments_from_namespace(build_parser().parse_args([option, value])):
        case Failure(error):
            assert error.exit_code == 2
            assert f"{option} {value} is out of range" in error.message
        case _:
            raise AssertionError(f"expected {option} {value} to be rejected")


@pytest.mark.parametrize(
    ("arguments", "attribute", "expected"),
    [
        (["--speed", "0.5"], "speed", 0.5),
        (["--speed", "3.0"], "speed", 3.0),
        (["--ahead", "0"], "ahead", 0),
        (["--gap", "0"], "gap_milliseconds", 0),
    ],
)
def test_range_boundaries_are_accepted(
    arguments: list[str], attribute: str, expected: float
) -> None:
    assert attrgetter(attribute)(parsed(arguments)) == expected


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
