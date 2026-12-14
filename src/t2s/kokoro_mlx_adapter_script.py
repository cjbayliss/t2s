from typing import Final

ADAPTER_SCRIPT: Final[str] = """#!/usr/bin/env -S uv run --script --python 3.12
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "mlx-audio",
#     "misaki[en]",
#     "numpy",
# ]
# ///

from __future__ import annotations

import argparse
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from mlx_audio.tts.models.kokoro.kokoro import Model
    from mlx_audio.tts.models.kokoro.pipeline import KokoroPipeline

adapter_name: Final = "kokoro-mlx-adapter"
default_model: Final = "mlx-community/Kokoro-82M-bf16"
default_voice: Final = "af_heart"
default_lang: Final = "en-us"

language_codes: Final[dict[str, str]] = {
    "en-us": "a",
    "en-gb": "b",
    "ja": "j",
    "zh": "z",
    "es": "e",
    "fr": "f",
    "hi": "h",
    "it": "i",
    "pt-br": "p",
}


def fail_usage(message: str) -> None:
    sys.stderr.write(f"{adapter_name}: {message}\\n")
    raise SystemExit(2)


def resolve_lang_code(code: str) -> str:
    resolved = language_codes.get(code.strip().lower())
    if resolved is None:
        known = ", ".join(language_codes)
        fail_usage(f"unsupported language '{code}' (known: {known})")
    return resolved


def parse_voice_spec(spec: str) -> tuple[tuple[str, ...], tuple[float, ...]]:
    parts = tuple(part.strip() for part in spec.split(","))
    if not all(parts):
        fail_usage(f"malformed voice spec '{spec}'")
    names: list[str] = []
    weights: list[float] = []
    for part in parts:
        name, separator, raw_weight = part.partition(":")
        stripped = name.strip()
        if not stripped:
            fail_usage(f"malformed voice spec '{spec}'")
        if not separator:
            names.append(stripped)
            weights.append(1.0)
            continue
        try:
            weight = float(raw_weight)
        except ValueError:
            fail_usage(f"voice '{part}' has a malformed weight '{raw_weight}'")
        if weight <= 0.0:
            fail_usage(f"voice '{part}' has a non-positive weight '{raw_weight}'")
        names.append(stripped)
        weights.append(weight)
    return tuple(names), tuple(weights)


def resolve_voice_pack(pipeline: KokoroPipeline, spec: str) -> None:
    import mlx.core as mx

    names, weights = parse_voice_spec(spec)
    if all(weight == weights[0] for weight in weights):
        pipeline.load_voice(spec)
        return
    total = sum(weights)
    normalized = [weight / total for weight in weights]
    packs = [pipeline.load_single_voice(name) for name in names]
    shape = (-1, *(1 for _ in range(packs[0].ndim)))
    blended = (mx.stack(packs) * mx.array(normalized).reshape(shape)).sum(axis=0)
    pipeline.voices[spec] = blended


def prepare_pipeline(
    model_name: str, lang_code: str, voice: str
) -> KokoroPipeline:
    from mlx_audio.tts.models.kokoro.pipeline import KokoroPipeline
    from mlx_audio.tts.utils import load_model

    model = load_model(model_name)
    pipeline = KokoroPipeline(
        lang_code=lang_code,
        model=model,
        repo_id=model.repo_id if model.repo_id is not None else model.REPO_ID,
        model_path=model.config.model_path,
    )
    resolve_voice_pack(pipeline, voice)
    return pipeline


def warm_up(arguments: AdapterArguments) -> None:
    prepare_pipeline(
        arguments.model, resolve_lang_code(arguments.lang), arguments.voice
    )


def audio_segment(audio: mx.array) -> np.ndarray:
    import mlx.core as mx
    import numpy as np

    samples = audio.astype(mx.float32) if audio.dtype == mx.bfloat16 else audio
    return np.asarray(samples).reshape(-1)


def write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    import numpy as np

    frames = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames.tobytes())


def synthesize(arguments: AdapterArguments, paragraph: str, output: str) -> None:
    import numpy as np

    pipeline = prepare_pipeline(
        arguments.model, resolve_lang_code(arguments.lang), arguments.voice
    )
    segments = [
        audio_segment(result.audio)
        for result in pipeline(paragraph, voice=arguments.voice, speed=arguments.speed)
        if result.audio is not None
    ]
    if not segments:
        sys.stderr.write(f"{adapter_name}: no audio generated\\n")
        raise SystemExit(1)
    write_wav(
        output, np.concatenate(segments), int(pipeline.model.sample_rate)
    )


@dataclass(frozen=True, slots=True)
class AdapterArguments:
    model: str
    voice: str
    lang: str
    speed: float
    output: str | None
    warmup: bool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=adapter_name,
        description=(
            "Synthesize one paragraph of text with Kokoro on Metal via mlx-audio."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="paragraph source, '-' reads the text from standard input",
    )
    parser.add_argument("output", nargs="?", default=None, help="WAV file to write")
    parser.add_argument(
        "--model",
        default=default_model,
        help="Hugging Face repo id or local path of the Kokoro model",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="voice name or blend spec, e.g. af_bella:0.6,af_sarah:0.4",
    )
    parser.add_argument(
        "--lang", default=default_lang, help="language code, e.g. en-us"
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="speech speed multiplier"
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="load the model and resolve the voice, then exit",
    )
    return parser


def parse_arguments(argv: list[str]) -> AdapterArguments:
    parser = build_parser()
    namespace = parser.parse_args(argv)
    if namespace.input != "-":
        parser.error("input must be '-' (the paragraph arrives on standard input)")
    return AdapterArguments(
        model=namespace.model,
        voice=namespace.voice if namespace.voice else default_voice,
        lang=namespace.lang,
        speed=namespace.speed,
        output=namespace.output,
        warmup=namespace.warmup,
    )


def run_adapter(arguments: AdapterArguments) -> None:
    match arguments:
        case AdapterArguments(warmup=True):
            warm_up(arguments)
        case AdapterArguments(output=str() as output):
            synthesize(arguments, sys.stdin.read(), output)
        case _:
            fail_usage("an output path is required unless --warmup is given")


def main() -> int:
    arguments = parse_arguments(sys.argv[1:])
    try:
        run_adapter(arguments)
    except Exception as error:
        sys.stderr.write(f"{adapter_name}: {type(error).__name__}: {error}\\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
