import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import reduce
from pathlib import Path
from typing import Final, final, get_type_hints

from t2s.effects import print_error
from t2s.errors import StartupError
from t2s.kokoro_mlx_adapter_script import ADAPTER_SCRIPT
from t2s.monads import IO, Failure, Result, Success, io, io_bind, io_result_bind
from t2s.phonon import parse_field_value

adapter_file_name: Final = "kokoro-mlx-adapter.py"
adapter_permissions: Final = 0o755
default_model_repo: Final = "mlx-community/Kokoro-82M-bf16"
warmup_timeout_seconds: Final = 900.0


@final
@dataclass(frozen=True, slots=True)
class KokoroMlxSettings:
    voice: str | None = None
    lang: str = "en-us"
    speed: float = 1.0
    model: str = default_model_repo


def known_option_names() -> str:
    return ", ".join(field.name for field in fields(KokoroMlxSettings))


def parse_kokoro_mlx_settings(
    options: Sequence[str],
) -> Result[KokoroMlxSettings, StartupError]:
    annotations = get_type_hints(KokoroMlxSettings)

    def applied(
        outcome: Result[KokoroMlxSettings, StartupError], option: str
    ) -> Result[KokoroMlxSettings, StartupError]:
        match outcome:
            case Failure(_):
                return outcome
            case Success(settings):
                return parsed_kokoro_mlx_option(annotations, settings, option)

    initial: Result[KokoroMlxSettings, StartupError] = Success(KokoroMlxSettings())
    return reduce(applied, options, initial)


def parsed_kokoro_mlx_option(
    annotations: Mapping[str, object], settings: KokoroMlxSettings, option: str
) -> Result[KokoroMlxSettings, StartupError]:
    key, separator, raw = option.partition("=")
    annotation = annotations.get(key)
    match annotation, separator:
        case None, _:
            return Failure(
                StartupError(
                    message=(
                        f"t2s: unknown kokoro-mlx option '{key}' "
                        f"(known: {known_option_names()})"
                    ),
                    exit_code=2,
                )
            )
        case _, "":
            return Failure(
                StartupError(
                    message=(
                        f"t2s: malformed kokoro-mlx option '{option}' "
                        f"(expected KEY=VALUE)"
                    ),
                    exit_code=2,
                )
            )
        case _:
            match parse_field_value("kokoro-mlx", key, annotation, raw):
                case Success(value):
                    return Success(apply_kokoro_mlx_override(settings, key, value))
                case Failure(error):
                    return Failure(error)


def apply_kokoro_mlx_override(
    settings: KokoroMlxSettings, key: str, value: str | float | int
) -> KokoroMlxSettings:
    match key, value:
        case "voice", str() as voice:
            return replace(settings, voice=voice)
        case "lang", str() as lang:
            return replace(settings, lang=lang)
        case "speed", float() as speed:
            return replace(settings, speed=speed)
        case "model", str() as model:
            return replace(settings, model=model)
        case _:
            raise AssertionError(f"kokoro-mlx option '{key}' has an unsupported type")


def resolve_kokoro_mlx_data_directory(
    environment: Mapping[str, str], home: Path
) -> Path:
    xdg_data_home = environment.get("XDG_DATA_HOME")
    if xdg_data_home and Path(xdg_data_home).is_absolute():
        return Path(xdg_data_home) / "t2s" / "kokoro-mlx"
    return home / ".local" / "share" / "t2s" / "kokoro-mlx"


def ensure_kokoro_mlx_adapter(data_directory: Path) -> IO[Result[Path, StartupError]]:
    def ensured() -> Result[Path, StartupError]:
        adapter_path = data_directory / adapter_file_name
        try:
            current = adapter_path.read_text(encoding="utf-8")
        except OSError:
            current = None
        if current == ADAPTER_SCRIPT:
            return Success(adapter_path)
        try:
            data_directory.mkdir(parents=True, exist_ok=True)
            adapter_path.write_text(ADAPTER_SCRIPT, encoding="utf-8")
            adapter_path.chmod(adapter_permissions)
        except OSError as error:
            return Failure(
                StartupError(
                    message=(
                        f"t2s: could not write the kokoro-mlx adapter to "
                        f"{adapter_path}: {error}"
                    ),
                    exit_code=1,
                )
            )
        return Success(adapter_path)

    return io(ensured)


def kokoro_mlx_warmup_command(
    adapter_path: Path, settings: KokoroMlxSettings
) -> tuple[str, ...]:
    return (
        str(adapter_path),
        "--warmup",
        "--model",
        settings.model,
        *(("--voice", settings.voice) if settings.voice else ()),
        "--lang",
        settings.lang,
        "--speed",
        str(settings.speed),
    )


def kokoro_mlx_unavailable(detail: str) -> StartupError:
    return StartupError(
        message=(
            f"t2s: could not prepare the kokoro-mlx backend: {detail} - uv must be "
            "on PATH (https://docs.astral.sh/uv/), or fall back to -B kokoro"
        ),
        exit_code=1,
    )


def warmup_failure_detail(exit_code: int, standard_error: bytes) -> str:
    lines = tuple(
        line
        for line in standard_error.decode("utf-8", "replace").splitlines()
        if line.strip()
    )
    detail = " | ".join(lines[-5:])
    return detail or f"exit code {exit_code}"


def warm_kokoro_mlx_adapter(
    adapter_path: Path, settings: KokoroMlxSettings
) -> IO[Result[Path, StartupError]]:
    def warmed() -> Result[Path, StartupError]:
        try:
            completed = subprocess.run(
                kokoro_mlx_warmup_command(adapter_path, settings),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=warmup_timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return Failure(
                kokoro_mlx_unavailable(
                    f"warmup did not finish within {warmup_timeout_seconds:g} seconds"
                )
            )
        except OSError as error:
            return Failure(kokoro_mlx_unavailable(f"{type(error).__name__}: {error}"))
        if completed.returncode != 0:
            return Failure(
                kokoro_mlx_unavailable(
                    warmup_failure_detail(completed.returncode, completed.stderr)
                )
            )
        return Success(adapter_path)

    return io(warmed)


def ensure_kokoro_mlx_backend(
    settings: KokoroMlxSettings, data_directory: Path
) -> IO[Result[Path, StartupError]]:
    def continued(adapter_path: Path) -> IO[Result[Path, StartupError]]:
        return io_bind(
            print_error(
                "t2s: preparing kokoro-mlx backend "
                "(the first run installs mlx-audio and downloads the model weights)"
            ),
            lambda _: warm_kokoro_mlx_adapter(adapter_path, settings),
        )

    return io_result_bind(ensure_kokoro_mlx_adapter(data_directory), continued)


def kokoro_mlx_command(
    adapter_path: Path, settings: KokoroMlxSettings
) -> tuple[str, ...]:
    return (
        str(adapter_path),
        "-",
        "--model",
        settings.model,
        *(("--voice", settings.voice) if settings.voice else ()),
        "--lang",
        settings.lang,
        "--speed",
        str(settings.speed),
    )
