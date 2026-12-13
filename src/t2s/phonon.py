import builtins
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import reduce
from pathlib import Path
from typing import (
    Protocol,
    final,
    get_args,
    get_origin,
    get_type_hints,
)

from t2s.errors import PhononSynthesisError, StartupError, SynthesisError
from t2s.monads import (
    IO,
    Failure,
    Reference,
    Result,
    Success,
    io,
    io_bind,
    io_map,
    make_reference,
    read_reference,
    result_bind_io,
    write_reference,
)


@final
@dataclass(frozen=True, slots=True)
class PhononSettings:
    model: str | None = None
    lang: str = "en"
    quant: str | None = None
    device: str | None = None
    voice: str | None = None
    voice_catalog: str | None = None
    rewrites: str | None = None
    temperature: float = 0.3
    seed: int = 4242424242424242
    cfg_coef: float | None = None
    eos_threshold: float | None = None

    duration_delta: float | None = None


class PhononSpeechModel(Protocol):
    def save(self, path: str, text: str, *, voice: str | None = None) -> float: ...


def known_option_names() -> str:
    return ", ".join(field.name for field in fields(PhononSettings))


def unwrap_optional(annotation: object) -> object:
    members = tuple(
        member for member in get_args(annotation) if member is not type(None)
    )
    match get_origin(annotation), members:
        case types.UnionType, (member,):
            return member
        case _:
            return annotation


def unparsable_value(
    backend_name: str, name: str, raw: str, expected: str
) -> StartupError:
    return StartupError(
        message=f"t2s: {backend_name} option '{name}' expects {expected}, got '{raw}'",
        exit_code=2,
    )


def parse_field_value(
    backend_name: str, name: str, annotation: object, raw: str
) -> Result[str | float | int, StartupError]:
    match unwrap_optional(annotation):
        case builtins.str:
            return Success(raw)
        case builtins.float:
            try:
                return Success(float(raw))
            except ValueError:
                return Failure(unparsable_value(backend_name, name, raw, "a number"))
        case builtins.int:
            try:
                return Success(int(raw))
            except ValueError:
                return Failure(unparsable_value(backend_name, name, raw, "an integer"))
        case _:
            return Failure(
                StartupError(
                    message=(
                        f"t2s: {backend_name} option '{name}' has an unsupported type"
                    ),
                    exit_code=2,
                )
            )


def parse_phonon_settings(
    options: Sequence[str],
) -> Result[PhononSettings, StartupError]:
    annotations = get_type_hints(PhononSettings)

    def applied(
        outcome: Result[PhononSettings, StartupError], option: str
    ) -> Result[PhononSettings, StartupError]:
        match outcome:
            case Failure(_):
                return outcome
            case Success(settings):
                return parsed_phonon_option(annotations, settings, option)

    initial: Result[PhononSettings, StartupError] = Success(PhononSettings())
    return reduce(applied, options, initial)


def parsed_phonon_option(
    annotations: Mapping[str, object], settings: PhononSettings, option: str
) -> Result[PhononSettings, StartupError]:
    key, separator, raw = option.partition("=")
    annotation = annotations.get(key)
    match annotation, separator:
        case None, _:
            return Failure(
                StartupError(
                    message=(
                        f"t2s: unknown phonon option '{key}' "
                        f"(known: {known_option_names()})"
                    ),
                    exit_code=2,
                )
            )
        case _, "":
            return Failure(
                StartupError(
                    message=(
                        f"t2s: malformed phonon option '{option}' (expected KEY=VALUE)"
                    ),
                    exit_code=2,
                )
            )
        case _:
            match parse_field_value("phonon", key, annotation, raw):
                case Success(value):
                    return Success(apply_phonon_override(settings, key, value))
                case Failure(error):
                    return Failure(error)


def apply_phonon_override(
    settings: PhononSettings, key: str, value: str | float | int
) -> PhononSettings:
    match key, value:
        case "model", str() as model:
            return replace(settings, model=model)
        case "lang", str() as lang:
            return replace(settings, lang=lang)
        case "quant", str() as quant:
            return replace(settings, quant=quant)
        case "device", str() as device:
            return replace(settings, device=device)
        case "voice", str() as voice:
            return replace(settings, voice=voice)
        case "voice_catalog", str() as voice_catalog:
            return replace(settings, voice_catalog=voice_catalog)
        case "rewrites", str() as rewrites:
            return replace(settings, rewrites=rewrites)
        case "temperature", float() as temperature:
            return replace(settings, temperature=temperature)
        case "seed", int() as seed:
            return replace(settings, seed=seed)
        case "cfg_coef", float() as cfg_coef:
            return replace(settings, cfg_coef=cfg_coef)
        case "eos_threshold", float() as eos_threshold:
            return replace(settings, eos_threshold=eos_threshold)
        case "duration_delta", float() as duration_delta:
            return replace(settings, duration_delta=duration_delta)
        case _:
            raise AssertionError(f"phonon option '{key}' has an unsupported type")


def load_phonon_model(
    settings: PhononSettings,
) -> IO[Result[PhononSpeechModel, PhononSynthesisError]]:
    def loaded() -> Result[PhononSpeechModel, PhononSynthesisError]:
        try:
            import ptts
        except ImportError as error:
            return Failure(
                PhononSynthesisError(
                    "ptts is not installed - install it with: pip install t2s[phonon] "
                    f"({error})"
                )
            )
        conditions: dict[str, str | float] | None = (
            {"duration_delta": settings.duration_delta}
            if settings.duration_delta is not None
            else None
        )
        try:
            model: PhononSpeechModel = ptts.TTS(
                settings.model,
                device=settings.device,
                quant=settings.quant,
                voice=settings.voice,
                temperature=settings.temperature,
                seed=settings.seed,
                cfg_coef=settings.cfg_coef,
                eos_threshold=settings.eos_threshold,
                lang=settings.lang,
                rewrites=settings.rewrites,
                conditions=conditions,
                voice_catalog=settings.voice_catalog,
            )
        except Exception as error:
            return Failure(PhononSynthesisError(f"{type(error).__name__}: {error}"))
        return Success(model)

    return io(loaded)


@final
@dataclass(frozen=True, slots=True)
class PhononPlan:
    settings: PhononSettings
    model: Reference[PhononSpeechModel | None]


def make_phonon_plan(settings: PhononSettings) -> IO[PhononPlan]:
    model: IO[Reference[PhononSpeechModel | None]] = make_reference(None)
    return io_map(
        model,
        lambda loaded_model: PhononPlan(settings=settings, model=loaded_model),
    )


def saved_phonon_audio(
    model: PhononSpeechModel, plan: PhononPlan, text: str, path: Path
) -> IO[SynthesisError | None]:
    def saved() -> SynthesisError | None:
        try:
            model.save(str(path), text, voice=plan.settings.voice)
        except Exception as error:
            return PhononSynthesisError(f"{type(error).__name__}: {error}")
        return None

    return io(saved)


def phonon_render(plan: PhononPlan, text: str, path: Path) -> IO[SynthesisError | None]:
    def rendered(stored_model: PhononSpeechModel | None) -> IO[SynthesisError | None]:
        match stored_model:
            case None:
                return io_bind(
                    load_phonon_model(plan.settings),
                    lambda loaded: first_phonon_render(plan, loaded, text, path),
                )
            case model:
                return saved_phonon_audio(model, plan, text, path)

    return io_bind(read_reference(plan.model), rendered)


def first_phonon_render(
    plan: PhononPlan,
    loaded: Result[PhononSpeechModel, PhononSynthesisError],
    text: str,
    path: Path,
) -> IO[SynthesisError | None]:
    def cached(model: PhononSpeechModel) -> IO[SynthesisError | None]:
        return io_bind(
            write_reference(plan.model, model),
            lambda _: saved_phonon_audio(model, plan, text, path),
        )

    return io_map(result_bind_io(loaded, cached), carried_phonon_error)


def carried_phonon_error(
    outcome: Result[SynthesisError | None, PhononSynthesisError],
) -> SynthesisError | None:
    match outcome:
        case Success(error):
            return error
        case Failure(error):
            return error
