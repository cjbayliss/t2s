import argparse
import os
import queue
import select
import sys
from collections.abc import Callable
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Final

from t2s.app import (
    App,
    Arguments,
    arguments_from_namespace,
    open_app,
    open_key_source,
    restore_key_source,
    run,
    run_session,
)
from t2s.daemon import DaemonServer, send_request, start_server, stop_server
from t2s.effects import print_error
from t2s.errors import (
    DaemonAlreadyListening,
    DaemonFailure,
    DaemonListenFailed,
    DaemonPathNotASocket,
    DaemonRuntimeDirectoryInvalid,
    DaemonUnreachable,
    StartupError,
)
from t2s.monads import (
    IO,
    Failure,
    Result,
    Success,
    io,
    io_bind,
    io_map,
    io_pure,
    io_run,
)
from t2s.pure import split_paragraphs

minimum_speed: Final = 0.5
maximum_speed: Final = 3.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="t2s",
        description="Read a document aloud with a text-to-speech backend, "
        "paragraph by paragraph (space: pause/replay, n/p: skip, q: quit). "
        "Paragraphs are synthesized ahead to a cache and played "
        "gaplessly in-process.",
    )
    parser.add_argument(
        "file",
        nargs="?",
        default="-",
        help="text file to read ('-' or omitted: standard input)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "-d", "--daemon", action="store_true", help="stay available to receive text"
    )
    mode.add_argument(
        "-c",
        "--client",
        action="store_true",
        help="queue this file or standard input with a running daemon",
    )
    parser.add_argument(
        "-B",
        "--backend",
        default="kokoro",
        choices=["say", "phonon", "kokoro"],
        help="synthesis backend: say (macOS say(1) subprocess), "
        "phonon (in-process Gradium Phonon via the ptts package), or "
        "kokoro (kokoro-tts subprocess; the ONNX model and voices file "
        "are downloaded once to $XDG_DATA_HOME/t2s/kokoro)",
    )
    parser.add_argument(
        "-O",
        "--option",
        dest="backend_options",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="option passed to the backend, repeatable; for say, a "
        "single-letter key becomes a short flag (-O r=350 -> -r 350) "
        "and anything longer a long flag (-O rate=350 -> --rate=350); "
        "for phonon, keys are named settings: model, lang, quant, "
        "device, voice, voice_catalog, rewrites, temperature, seed, "
        "cfg_coef, eos_threshold, duration_delta; "
        "for kokoro, keys are named settings: voice, lang, speed, "
        "model, voices (model and voices override the downloaded "
        "files and skip the download)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=72,
        metavar="COLS",
        help="display wrap width (default: 72)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        metavar="N",
        help="paragraph number to start from (1-based)",
    )
    parser.add_argument(
        "--split-long",
        type=int,
        default=None,
        metavar="CHARS",
        help="also split paragraphs longer than CHARS at sentence boundaries",
    )
    parser.add_argument(
        "--ahead",
        type=int,
        default=20,
        metavar="N",
        help="paragraphs to synthesize ahead of playback (default: 20)",
    )
    parser.add_argument(
        "--cache-dir",
        dest="cache_directory",
        default=None,
        metavar="PATH",
        help="audio cache directory (default: $XDG_CACHE_HOME/t2s or ~/.cache/t2s)",
    )
    parser.add_argument(
        "--cache-limit-mb",
        dest="cache_limit_megabytes",
        type=float,
        default=256.0,
        metavar="MB",
        help="prune the cache when larger than this (default: 256; 0 = unlimited)",
    )
    parser.add_argument(
        "--backend-bin",
        dest="backend_binary",
        default=None,
        metavar="PATH",
        help="backend binary to run (default: the backend's own binary - "
        "say for the say backend, kokoro-tts for the kokoro backend - "
        "or $T2S_BACKEND_BIN); useful for testing with a fake",
    )
    parser.add_argument(
        "--gap",
        type=int,
        default=1000,
        metavar="MS",
        help="silence between paragraphs in milliseconds (default: 1000; "
        "baked into the synthesized audio)",
    )
    parser.add_argument(
        "--player",
        default="mpv",
        choices=["mpv", "test"],
        help="playback engine: mpv (default; queues paragraphs into one "
        "persistent mpv process over JSON IPC; on macOS it pins "
        "--audio-channels=stereo and --audio-format=float to work "
        "around a CoreAudio issue) or test (headless, for t2s's own "
        "tests)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        metavar="RATE",
        help="playback speed multiplier (default: 1.0; range 0.5-3.0). "
        "The mpv engine passes --speed to the player, which keeps "
        "the pitch",
    )
    parser.add_argument("--version", action="version", version=metadata.version("t2s"))
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = arguments_from_namespace(build_parser().parse_args(argv))
    try:
        return io_run(main_effect(arguments))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 130


def main_effect(arguments: Arguments) -> IO[int]:
    match arguments.run_mode:
        case "daemon":
            return io_bind(
                read_daemon_document(arguments),
                lambda document: start_daemon(arguments, document),
            )
        case "client":
            return io_bind(
                read_document(arguments),
                lambda document: queue_document(document),
            )
        case "foreground":
            return io_bind(read_document(arguments), play_document(arguments))


def read_daemon_document(
    arguments: Arguments,
) -> IO[Result[str, StartupError] | None]:
    def read() -> Result[str, StartupError] | None:
        if arguments.file == "-" and sys.stdin.isatty():
            return None
        match io_run(read_document(arguments)):
            case Failure(error):
                return Failure(error)
            case Success(""):
                return None
            case Success(text):
                return Success(text)

    return io(read)


def daemon_failure_detail(failure: DaemonFailure) -> str:
    match failure:
        case DaemonRuntimeDirectoryInvalid(value):
            return f"invalid XDG_RUNTIME_DIR '{value}'"
        case DaemonPathNotASocket(path):
            return f"refusing to replace non-socket path {path}"
        case DaemonAlreadyListening(path):
            return f"a t2s daemon is already listening at {path}"
        case DaemonListenFailed(_, detail) | DaemonUnreachable(_, detail):
            return detail


def daemon_start_error(failure: DaemonFailure) -> StartupError:
    return StartupError(
        message=f"t2s: cannot start daemon: {daemon_failure_detail(failure)}",
        exit_code=2,
    )


def daemon_contact_error(failure: DaemonFailure) -> StartupError:
    return StartupError(
        message=f"t2s: cannot contact daemon: {daemon_failure_detail(failure)}",
        exit_code=2,
    )


def queue_document(document: Result[str, StartupError]) -> IO[int]:
    match document:
        case Failure(error):
            return report_startup_error(error)
        case Success(text):

            def queued() -> int:
                match io_run(send_request(text)):
                    case Failure(failure):
                        return io_run(
                            report_startup_error(daemon_contact_error(failure))
                        )
                    case Success(None):
                        return 0

            return io(queued)


def start_daemon(
    arguments: Arguments, document: Result[str, StartupError] | None
) -> IO[int]:
    match document:
        case None:
            return serve_daemon_requests(arguments, None)
        case Failure(error):
            return report_startup_error(error)
        case Success(text):
            return serve_daemon_requests(arguments, text)


def serve_daemon_requests(arguments: Arguments, first_text: str | None) -> IO[int]:
    def started() -> int:
        match io_run(start_server()):
            case Failure(failure):
                return io_run(report_startup_error(daemon_start_error(failure)))
            case Success(server):
                try:
                    return io_run(daemon_loop(arguments, server, first_text))
                finally:
                    io_run(stop_server(server))

    return io(started)


def daemon_loop(
    arguments: Arguments, server: DaemonServer, first_text: str | None
) -> IO[int]:
    def looped() -> int:
        pending_text: str | None = first_text
        start_index = arguments.start
        exit_code = 0
        try:
            while True:
                if pending_text is None:
                    pending_text = io_run(wait_for_daemon_request(server))
                    if pending_text is None:
                        return exit_code
                    start_index = 1
                paragraphs = split_paragraphs(pending_text, arguments.split_long)
                pending_text = None
                paragraphs = (
                    *paragraphs,
                    *queued_paragraphs(server.requests, arguments.split_long),
                )
                app_arguments = replace(arguments, file="-", start=start_index)
                match io_run(prepare_paragraphs(app_arguments, paragraphs)):
                    case Failure(error):
                        exit_code = max(exit_code, io_run(report_startup_error(error)))
                    case Success(app):
                        code, quit_requested = io_run(run_session(app))
                        if quit_requested:
                            return 130 if code == 130 else max(exit_code, code)
                        exit_code = max(exit_code, code)
        except KeyboardInterrupt:
            return 130

    return io(looped)


def queued_paragraphs(
    requests: queue.Queue[str], split_long: int | None
) -> tuple[str, ...]:
    paragraphs: tuple[str, ...] = ()
    while True:
        try:
            text = requests.get_nowait()
        except queue.Empty:
            return paragraphs
        paragraphs = (*paragraphs, *split_paragraphs(text, split_long))


def pending_daemon_request(requests: queue.Queue[str]) -> str | None:
    try:
        return requests.get_nowait()
    except queue.Empty:
        return None


def wait_for_daemon_request(server: DaemonServer) -> IO[str | None]:
    def waited() -> str | None:
        key_source = io_run(open_key_source())
        try:
            while True:
                request = pending_daemon_request(server.requests)
                if request is not None:
                    return request
                if key_source is None:
                    return server.requests.get()
                try:
                    ready, _, _ = select.select(
                        [key_source.file_descriptor], [], [], 0.1
                    )
                except OSError, ValueError:
                    continue
                if key_source.file_descriptor not in ready:
                    continue
                try:
                    keys = os.read(key_source.file_descriptor, 256)
                except OSError:
                    continue
                if any(key in keys for key in (b"q", b"Q", b"\x03", b"\x04")):
                    return None
        finally:
            io_run(restore_key_source(key_source))

    return io(waited)


def read_document(arguments: Arguments) -> IO[Result[str, StartupError]]:
    def read() -> Result[str, StartupError]:
        if arguments.file == "-":
            return io_run(read_standard_input())
        try:
            return Success(Path(arguments.file).read_text(encoding="utf-8"))
        except OSError as exception:
            return unreadable_document(arguments.file, exception)
        except UnicodeDecodeError as exception:
            return undecodable_document(arguments.file, exception)

    return io(read)


def read_standard_input() -> IO[Result[str, StartupError]]:
    def read_result() -> Result[str, StartupError]:
        if sys.stdin.isatty():
            return Failure(
                StartupError(
                    message=(
                        "t2s: no input - pass a file path or pipe text (see t2s --help)"
                    ),
                    exit_code=2,
                )
            )
        try:
            return Success(sys.stdin.read())
        except UnicodeDecodeError as exception:
            return undecodable_document("-", exception)

    return io(read_result)


def undecodable_document(
    name: str, exception: UnicodeDecodeError
) -> Failure[StartupError]:
    return Failure(
        StartupError(message=f"t2s: cannot decode {name}: {exception}", exit_code=2)
    )


def unreadable_document(name: str, exception: OSError) -> Failure[StartupError]:
    return Failure(
        StartupError(message=f"t2s: cannot read {name}: {exception}", exit_code=2)
    )


def play_document(
    arguments: Arguments,
) -> Callable[[Result[str, StartupError]], IO[int]]:
    def continue_with(document: Result[str, StartupError]) -> IO[int]:
        match document:
            case Failure(error):
                return report_startup_error(error)
            case Success(text):
                return io_bind(prepare_app(arguments, text), launch_prepared)

    return continue_with


def prepare_app(arguments: Arguments, text: str) -> IO[Result[App, StartupError]]:
    paragraphs = split_paragraphs(text, arguments.split_long)
    return prepare_paragraphs(arguments, paragraphs)


def prepare_paragraphs(
    arguments: Arguments, paragraphs: tuple[str, ...]
) -> IO[Result[App, StartupError]]:
    if not paragraphs:
        return io_pure(
            Failure(StartupError(message="t2s: input contains no text", exit_code=1))
        )
    if not 1 <= arguments.start <= len(paragraphs):
        return io_pure(
            Failure(
                StartupError(
                    message=(
                        f"t2s: --start {arguments.start} is out of range "
                        f"(document has {len(paragraphs)} paragraphs)"
                    ),
                    exit_code=2,
                )
            )
        )
    if not minimum_speed <= arguments.speed <= maximum_speed:
        return io_pure(
            Failure(
                StartupError(
                    message=(
                        f"t2s: --speed {arguments.speed} is out of range "
                        f"({minimum_speed} to {maximum_speed})"
                    ),
                    exit_code=2,
                )
            )
        )
    if arguments.ahead < 0:
        return io_pure(
            Failure(
                StartupError(
                    message=(
                        f"t2s: --ahead {arguments.ahead} is out of range "
                        "(must be 0 or more)"
                    ),
                    exit_code=2,
                )
            )
        )
    if arguments.gap_milliseconds < 0:
        return io_pure(
            Failure(
                StartupError(
                    message=(
                        f"t2s: --gap {arguments.gap_milliseconds} is out of range "
                        "(must be 0 or more)"
                    ),
                    exit_code=2,
                )
            )
        )
    return open_app(arguments, paragraphs)


def launch_prepared(started: Result[App, StartupError]) -> IO[int]:
    match started:
        case Failure(error):
            return report_startup_error(error)
        case Success(app):
            return run(app)


def report_startup_error(error: StartupError) -> IO[int]:
    return io_map(print_error(error.message), lambda _: error.exit_code)
