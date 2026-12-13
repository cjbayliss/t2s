import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import reduce
from pathlib import Path
from typing import Final, final, get_type_hints

from t2s.effects import path_exists, print_error
from t2s.errors import StartupError
from t2s.monads import (
    IO,
    Failure,
    Result,
    Success,
    io,
    io_bind,
    io_map,
    io_pure,
)
from t2s.phonon import parse_field_value

model_file_name: Final = "kokoro-v1.0.onnx"
voices_file_name: Final = "voices-v1.0.bin"
model_url: Final = (
    "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/kokoro-v1.0.onnx"
)
voices_url: Final = (
    "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/voices-v1.0.bin"
)
download_suffix: Final = ".download"


@final
@dataclass(frozen=True, slots=True)
class KokoroSettings:
    voice: str | None = None
    lang: str = "en-us"
    speed: float = 1.0
    model: str | None = None
    voices: str | None = None


def known_option_names() -> str:
    return ", ".join(field.name for field in fields(KokoroSettings))


def parse_kokoro_settings(
    options: Sequence[str],
) -> Result[KokoroSettings, StartupError]:
    annotations = get_type_hints(KokoroSettings)

    def applied(
        outcome: Result[KokoroSettings, StartupError], option: str
    ) -> Result[KokoroSettings, StartupError]:
        match outcome:
            case Failure(_):
                return outcome
            case Success(settings):
                return parsed_kokoro_option(annotations, settings, option)

    initial: Result[KokoroSettings, StartupError] = Success(KokoroSettings())
    return reduce(applied, options, initial)


def parsed_kokoro_option(
    annotations: Mapping[str, object], settings: KokoroSettings, option: str
) -> Result[KokoroSettings, StartupError]:
    key, separator, raw = option.partition("=")
    annotation = annotations.get(key)
    match annotation, separator:
        case None, _:
            return Failure(
                StartupError(
                    message=(
                        f"t2s: unknown kokoro option '{key}' "
                        f"(known: {known_option_names()})"
                    ),
                    exit_code=2,
                )
            )
        case _, "":
            return Failure(
                StartupError(
                    message=(
                        f"t2s: malformed kokoro option '{option}' (expected KEY=VALUE)"
                    ),
                    exit_code=2,
                )
            )
        case _:
            match parse_field_value("kokoro", key, annotation, raw):
                case Success(value):
                    return Success(apply_kokoro_override(settings, key, value))
                case Failure(error):
                    return Failure(error)


def apply_kokoro_override(
    settings: KokoroSettings, key: str, value: str | float | int
) -> KokoroSettings:
    match key, value:
        case "voice", str() as voice:
            return replace(settings, voice=voice)
        case "lang", str() as lang:
            return replace(settings, lang=lang)
        case "speed", float() as speed:
            return replace(settings, speed=speed)
        case "model", str() as model:
            return replace(settings, model=model)
        case "voices", str() as voices:
            return replace(settings, voices=voices)
        case _:
            raise AssertionError(f"kokoro option '{key}' has an unsupported type")


def resolve_kokoro_data_directory(environment: Mapping[str, str], home: Path) -> Path:
    xdg_data_home = environment.get("XDG_DATA_HOME")
    if xdg_data_home and Path(xdg_data_home).is_absolute():
        return Path(xdg_data_home) / "t2s" / "kokoro"
    return home / ".local" / "share" / "t2s" / "kokoro"


@final
@dataclass(frozen=True, slots=True)
class KokoroFiles:
    model: Path
    voices: Path


def download_kokoro_file(
    path: Path, url: str, name: str
) -> IO[Result[Path, StartupError]]:
    def downloaded() -> Result[Path, StartupError]:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial_path = path.with_name(path.name + download_suffix)
        try:
            urllib.request.urlretrieve(url, partial_path)
        except OSError as error:
            partial_path.unlink(missing_ok=True)
            return Failure(
                StartupError(
                    message=(
                        f"t2s: could not download the kokoro {name} from {url}: {error}"
                    ),
                    exit_code=1,
                )
            )
        partial_path.replace(path)
        return Success(path)

    return io(downloaded)


def ensured_kokoro_file(
    path: Path, url: str, name: str
) -> IO[Result[Path, StartupError]]:
    def continued(exists: bool) -> IO[Result[Path, StartupError]]:
        if exists:
            return io_pure(Success(path))
        return io_bind(
            print_error(f"t2s: downloading kokoro {name} to {path}"),
            lambda _: download_kokoro_file(path, url, name),
        )

    return io_bind(path_exists(path), continued)


def kokoro_files_from(
    model_file: Path, voices_result: Result[Path, StartupError]
) -> Result[KokoroFiles, StartupError]:
    match voices_result:
        case Success(voices_path):
            return Success(KokoroFiles(model=model_file, voices=voices_path))
        case Failure(error):
            return Failure(error)


def ensure_kokoro_files(
    settings: KokoroSettings, data_directory: Path
) -> IO[Result[KokoroFiles, StartupError]]:
    model_path = (
        Path(settings.model) if settings.model else data_directory / model_file_name
    )
    voices_path = (
        Path(settings.voices) if settings.voices else data_directory / voices_file_name
    )

    def continued_model(
        model_result: Result[Path, StartupError],
    ) -> IO[Result[KokoroFiles, StartupError]]:
        match model_result:
            case Failure(error):
                return io_pure(Failure(error))
            case Success(model_file):
                return io_map(
                    ensured_kokoro_file(voices_path, voices_url, "voices"),
                    lambda voices_result: kokoro_files_from(model_file, voices_result),
                )

    return io_bind(ensured_kokoro_file(model_path, model_url, "model"), continued_model)


def kokoro_command(
    backend_binary: str, settings: KokoroSettings, files: KokoroFiles
) -> tuple[str, ...]:
    return (
        backend_binary,
        "-",
        "--model",
        str(files.model),
        "--voices",
        str(files.voices),
        *(("--voice", settings.voice) if settings.voice else ()),
        "--lang",
        settings.lang,
        "--speed",
        str(settings.speed),
    )
