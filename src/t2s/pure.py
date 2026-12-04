import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import reduce
from itertools import accumulate, chain
from operator import attrgetter
from pathlib import Path
from typing import Final, Literal, final

from t2s.errors import (
    AudioLoadError,
    GapSilenceError,
    KokoroSynthesisError,
    PhononSynthesisError,
    PlaybackError,
    PlayerExitError,
    SaySynthesisError,
    SimulatedDeviceError,
    SynthesisError,
    SynthesisShutdown,
)


def nominal_output_rate(reported_rate: int) -> int:
    return reported_rate if 8000 <= reported_rate <= 384000 else 48000


def frames_to_bytes(frames: int, channels: int) -> int:
    return frames * channels * 2


def gap_bytes(gap_milliseconds: int, rate: int, channels: int) -> int:
    return frames_to_bytes(int(round(gap_milliseconds * rate / 1000)), channels)


def normalize(text: str) -> str:
    return " ".join(text.split())


spoken_ellipsis: Final = "ellipsis"
ellipsis_only_pattern: Final = re.compile(r"(?:\.{2,}|…|\s)+")


def spoken_paragraph_text(paragraph: str) -> str:
    return spoken_ellipsis if ellipsis_only_pattern.fullmatch(paragraph) else paragraph


def split_sentences(text: str) -> tuple[str, ...]:
    return tuple(
        m.group(0).strip()
        for m in re.finditer(r"[^.!?…]*[.!?…]+[\"'”’)\]]*(?:\s+|$)|[^.!?…]+$", text)
        if m.group(0).strip()
    )


def pack_sentences(
    sentences: Sequence[str], maximum_characters: int
) -> tuple[str, ...]:
    def extend(packed: tuple[str, ...], sentence: str) -> tuple[str, ...]:
        match packed:
            case ():
                return (sentence,)
            case (*previous, current) if (
                len(current) + 1 + len(sentence) <= maximum_characters
            ):
                return (*previous, f"{current} {sentence}")
            case _:
                return (*packed, sentence)

    return reduce(extend, sentences, ())


def split_long_paragraph(text: str, maximum_characters: int) -> tuple[str, ...]:
    if maximum_characters <= 0:
        return (text,)
    return pack_sentences(split_sentences(text), maximum_characters) or (text,)


def split_paragraphs(
    text: str, maximum_characters: int | None = None
) -> tuple[str, ...]:
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = (normalize(paragraph) for paragraph in re.split(r"\n+", unified))
    expanded = (
        split_long_paragraph(paragraph, maximum_characters)
        if maximum_characters
        else (paragraph,)
        for paragraph in normalized
        if paragraph
    )
    return tuple(
        spoken_paragraph_text(paragraph) for paragraph in chain.from_iterable(expanded)
    )


def _line_end(text: str, start: int, width: int) -> int:
    end = min(start + width, len(text))
    if end < len(text):
        space_index = text.rfind(" ", start, end + 1)
        if space_index > start:
            end = space_index
    return end


def _next_line_start(text: str, end: int) -> int:
    return end + 1 if end < len(text) and text[end] == " " else end


def wrap_offsets(text: str, width: int) -> tuple[tuple[str, int], ...]:

    def lines() -> Iterator[tuple[str, int]]:
        start = 0
        while start < len(text):
            end = _line_end(text, start, width)
            yield text[start:end], start
            start = _next_line_start(text, end)

    width = max(1, width)
    return tuple(lines()) or (("", 0),)


def _is_continuation(byte: int) -> bool:
    return 0x80 <= byte <= 0xBF


def _sequence_length(lead: int) -> int:
    if lead < 0x80:
        return 1
    if 0xC2 <= lead <= 0xDF:
        return 2
    if 0xE0 <= lead <= 0xEF:
        return 3
    if 0xF0 <= lead <= 0xF4:
        return 4
    return 0


def split_partial(blob: bytes) -> tuple[bytes, bytes]:
    index = len(blob)
    while index > 0 and len(blob) - index < 3 and _is_continuation(blob[index - 1]):
        index -= 1
    if index == 0:
        return blob, b""
    start = index - 1
    want = _sequence_length(blob[start])
    if want == 0 or len(blob) - start >= want:
        return blob, b""
    return blob[:start], blob[start:]


def decode_chunk(pending: bytes, data: bytes) -> tuple[str, bytes]:
    head, hold = split_partial(pending + data)
    return head.decode("utf-8", "ignore"), hold


def cache_key(material: Sequence[str], text: str) -> str:
    return hashlib.sha1("\x1f".join((*material, text)).encode("utf-8")).hexdigest()


@final
@dataclass(frozen=True, slots=True)
class CacheFile:
    path: Path
    size: int
    mtime: float


def evictions(cache_files: Sequence[CacheFile], limit_bytes: float) -> tuple[Path, ...]:
    ordered = sorted(cache_files, key=attrgetter("mtime"))
    total = sum(cache_file.size for cache_file in ordered)
    remaining = (
        total - cumulative_size
        for cumulative_size in accumulate(
            chain((0,), (cache_file.size for cache_file in ordered))
        )
    )
    evict_count = sum(1 for remaining_size in remaining if remaining_size > limit_bytes)
    return tuple(cache_file.path for cache_file in ordered[:evict_count])


@final
@dataclass(frozen=True, slots=True)
class StreamState:
    sources: Mapping[int, bytes] = field(default_factory=dict[int, bytes])
    paths: Mapping[int, Path] = field(default_factory=dict[int, Path])
    current_index: int | None = None
    data: bytes = b""
    data_position: int = 0
    chained_index: int | None = None
    gap_bytes_left: int = 0
    start_count: int = 0


def stream_gc(state: StreamState) -> StreamState:
    if state.current_index is None and state.chained_index is None:
        return state
    floor = min(
        index
        for index in (state.current_index, state.chained_index)
        if index is not None
    )
    return replace(
        state,
        sources={
            index: data for index, data in state.sources.items() if index >= floor
        },
        paths={index: path for index, path in state.paths.items() if index >= floor},
    )


def stream_play(state: StreamState, index: int, path: Path, data: bytes) -> StreamState:
    return stream_gc(
        replace(
            state,
            sources={**state.sources, index: data},
            paths={**state.paths, index: path},
            current_index=index,
            data=data,
            data_position=0,
            chained_index=None,
        )
    )


def stream_prime(
    state: StreamState, index: int, path: Path, data: bytes
) -> StreamState:
    chained_index = (
        index
        if state.current_index is not None and index == state.current_index + 1
        else state.chained_index
    )
    return replace(
        state,
        sources={**state.sources, index: data},
        paths={**state.paths, index: path},
        chained_index=chained_index,
    )


def stream_stop(state: StreamState) -> StreamState:
    return stream_gc(
        replace(
            state,
            current_index=None,
            data=b"",
            data_position=0,
            chained_index=None,
            gap_bytes_left=0,
        )
    )


@final
@dataclass(frozen=True, slots=True)
class StreamStarted:
    index: int


@final
@dataclass(frozen=True, slots=True)
class StreamFinished:
    index: int
    chained: bool


@final
@dataclass(frozen=True, slots=True)
class StreamChained:
    index: int


@final
@dataclass(frozen=True, slots=True)
class StreamCrashed:
    index: int
    error: PlaybackError


type EngineEvent = StreamStarted | StreamFinished | StreamChained | StreamCrashed


def stream_next_chunk(
    state: StreamState,
    want_bytes: int,
    gap_size_bytes: int,
    fail_at: int = 0,
) -> tuple[bytes | None, StreamState, tuple[EngineEvent, ...]]:
    parts: tuple[bytes, ...] = ()
    events: tuple[EngineEvent, ...] = ()
    remaining = want_bytes
    while remaining > 0:
        if state.gap_bytes_left > 0:
            take = min(remaining, state.gap_bytes_left)
            parts += (b"\x00" * take,)
            state = replace(state, gap_bytes_left=state.gap_bytes_left - take)
            remaining -= take
            continue
        if state.current_index is None:
            break
        index = state.current_index
        if state.data_position >= len(state.data):
            next_index = state.chained_index
            chained = next_index is not None and next_index in state.sources
            events += (StreamFinished(index, chained),)
            if next_index is None or next_index not in state.sources:
                state = stream_stop(state)
                break
            state = stream_gc(
                replace(
                    state,
                    current_index=next_index,
                    data=state.sources[next_index],
                    data_position=0,
                    chained_index=None,
                    gap_bytes_left=gap_size_bytes,
                )
            )
            events += (StreamChained(next_index),)
            continue
        if state.data_position == 0:
            start_count = state.start_count + 1
            state = replace(state, start_count=start_count)
            if fail_at and start_count == fail_at:
                events += (StreamCrashed(index, SimulatedDeviceError()),)
                state = replace(
                    state,
                    current_index=None,
                    data=b"",
                    data_position=0,
                    chained_index=None,
                )
                break
            events += (StreamStarted(index),)
        take = min(remaining, len(state.data) - state.data_position)
        parts += (state.data[state.data_position : state.data_position + take],)
        state = replace(state, data_position=state.data_position + take)
        remaining -= take
    if not parts:
        return None, state, events
    return b"".join(parts), state, events


type PlayMode = Literal["playing", "paused", "stopped"]
type PlayOutcome = Literal["playing", "paused", "failed"]


@final
@dataclass(frozen=True, slots=True)
class AppState:
    index: int
    paragraph_count: int
    mode: PlayMode = "stopped"
    running: bool = True
    had_errors: bool = False
    interactive: bool = False


@final
@dataclass(frozen=True, slots=True)
class TryPlay:
    index: int
    note: str | None = None


@final
@dataclass(frozen=True, slots=True)
class StopStream:
    pass


@final
@dataclass(frozen=True, slots=True)
class ClearFailure:
    index: int


@final
@dataclass(frozen=True, slots=True)
class SyncTo:
    index: int


@final
@dataclass(frozen=True, slots=True)
class Note:
    text: str


@final
@dataclass(frozen=True, slots=True)
class Warn:
    text: str


@final
@dataclass(frozen=True, slots=True)
class ResetDevice:
    pass


type Effect = TryPlay | StopStream | ClearFailure | SyncTo | Note | Warn | ResetDevice
type Effects = tuple[Effect, ...]


def handle_key(
    state: AppState, key: str, engine_index: int | None = None
) -> tuple[AppState, Effects]:
    match key:
        case "q" | "Q" | "\x03":
            return replace(state, running=False), (
                Note(f"stopped at {state.index + 1}/{state.paragraph_count}"),
            )
        case " ":
            match state.mode:
                case "playing" if engine_index is not None:
                    return replace(state, mode="paused"), (
                        StopStream(),
                        Note(
                            "paused - space: replay paragraph, n/p: paragraph, q: quit"
                        ),
                    )
                case "paused":
                    return state, (
                        ClearFailure(state.index),
                        TryPlay(state.index, "resumed"),
                    )
                case _:
                    return state, ()
        case "n" | "N" | "p" | "P":
            delta = 1 if key in ("n", "N") else -1
            target = state.index + delta
            if not 0 <= target < state.paragraph_count:
                edge = "last" if delta > 0 else "first"
                return state, (Note(f"already at {edge} paragraph"),)
            return state, (TryPlay(target),)
        case _:
            return state, ()


def handle_engine_event(
    state: AppState, event: EngineEvent
) -> tuple[AppState, Effects]:
    match event:
        case StreamCrashed(index, error):
            if state.mode != "playing":
                return state, ()
            message = f"! playback failed: {playback_failure_message(error)}"
            if state.interactive:
                return replace(state, mode="paused", had_errors=True), (
                    Warn(message),
                    Note("device error - space: replay, n/p: skip, q: quit"),
                )
            next_state, effects = advance(
                replace(state, mode="stopped", had_errors=True), after_error=True
            )
            return next_state, (
                Warn(message + " - continuing with next paragraph"),
                *effects,
            )
        case StreamFinished(index, chained):
            if state.mode != "playing":
                return state, ()
            if index < state.index:
                return state, ()
            next_state = replace(state, index=index)
            if chained:
                return next_state, ()
            if index + 1 < state.paragraph_count:
                return next_state, (TryPlay(index + 1),)
            return replace(next_state, running=False), (
                Note(done_message(state.paragraph_count, next_state.had_errors)),
            )
        case StreamChained(index):
            if state.mode == "playing":
                return replace(state, index=index), (SyncTo(index),)
            return state, ()
        case StreamStarted():
            return state, ()


def apply_play_outcome(
    state: AppState, index: int, outcome: PlayOutcome
) -> tuple[AppState, Effects]:
    if outcome == "playing":
        return replace(state, index=index, mode="playing"), ()
    if outcome == "paused":
        return replace(state, index=index, mode="paused", had_errors=True), ()
    return advance(replace(state, index=index, mode="stopped", had_errors=True))


def advance(state: AppState, *, after_error: bool = False) -> tuple[AppState, Effects]:
    next_index = state.index + 1
    if next_index < state.paragraph_count:
        return state, (TryPlay(next_index),)
    return replace(state, running=False), (
        Note(done_message(state.paragraph_count, after_error or state.had_errors)),
    )


def backend_option_arguments(option: str) -> tuple[str, ...]:
    key, separator, value = option.partition("=")
    flag = f"-{key}" if len(key) == 1 else f"--{key}"
    return (flag, value) if separator else (flag,)


def say_command(
    backend_binary: str, options: Sequence[str], data_format: str
) -> tuple[str, ...]:
    return (
        backend_binary,
        *chain.from_iterable(backend_option_arguments(option) for option in options),
        "--file-format",
        "WAVE",
        "--data-format",
        data_format,
    )


def done_message(count: int, had_errors: bool) -> str:
    if had_errors:
        return "done (with errors)"
    return f"done - {count} paragraph{'s' if count != 1 else ''}"


def collapsed_detail(text: str) -> str:
    return " ".join(text.split())[:200]


def playback_failure_message(error: PlaybackError) -> str:
    match error:
        case AudioLoadError(file_name, exception_type, detail):
            rendered = collapsed_detail(f"{exception_type}: {detail}")
            return f"could not load {file_name}: {rendered}"
        case PlayerExitError(exit_code, standard_error):
            tail = collapsed_detail(standard_error)
            return f"player exited with code {exit_code}: {tail}"
        case SimulatedDeviceError():
            return "simulated device error"


def synthesis_failure_message(error: SynthesisError) -> str:
    match error:
        case (
            SaySynthesisError(exit_code=exit_code, standard_error=standard_error)
            | KokoroSynthesisError(exit_code=exit_code, standard_error=standard_error)
        ):
            return collapsed_detail(f"exit code {exit_code}: {standard_error}")
        case PhononSynthesisError(detail=detail):
            return collapsed_detail(detail)
        case GapSilenceError(detail=detail):
            return collapsed_detail(detail)
        case SynthesisShutdown():
            return "shutting down"


def prefetch_window(cursor: int, ahead: int, count: int) -> tuple[int, ...]:
    return tuple(range(cursor, min(cursor + ahead + 1, count)))


type EngineChoice = Literal[
    "miniaudio",
    "test",
    "afplay",
    "ffplay",
    "mpv",
    "afplay-fallback",
    "missing-miniaudio",
]


def engine_choice(player: str, have_miniaudio: bool) -> EngineChoice:
    match player, have_miniaudio:
        case "afplay", _:
            return "afplay"
        case "ffplay", _:
            return "ffplay"
        case "mpv", _:
            return "mpv"
        case "test", _:
            return "test"
        case _, True:
            return "miniaudio"
        case "miniaudio", _:
            return "missing-miniaudio"
        case _:
            return "afplay-fallback"


def bakes_gap_silence(choice: EngineChoice) -> bool:
    return choice in ("afplay", "ffplay", "mpv", "afplay-fallback")


def baked_gap_milliseconds(
    gap_milliseconds: int, speed: float, choice: EngineChoice
) -> int:
    if not bakes_gap_silence(choice) or gap_milliseconds <= 0:
        return 0
    return round(gap_milliseconds / speed)


default_backend_binaries: Final = {"kokoro": "kokoro-tts"}


def resolve_backend_binary(
    backend: str, explicit: str | None, environment: Mapping[str, str]
) -> str:
    return (
        explicit
        or environment.get("T2S_BACKEND_BIN")
        or default_backend_binaries.get(backend, backend)
    )


def default_play_binary(player: str) -> str:
    players: Final[dict[str, str]] = {"ffplay": "ffplay", "mpv": "mpv"}
    return players.get(player, "afplay")


def resolve_play_binary(
    explicit: str | None, environment: Mapping[str, str], player: str
) -> str:
    return explicit or environment.get("T2S_PLAY_BIN") or default_play_binary(player)


def resolve_cache_directory(
    explicit: str | None, environment: Mapping[str, str], home: Path
) -> Path:
    if explicit:
        return Path(explicit)
    xdg_cache_home = environment.get("XDG_CACHE_HOME")
    if xdg_cache_home and Path(xdg_cache_home).is_absolute():
        return Path(xdg_cache_home) / "t2s"
    return home / ".cache" / "t2s"
