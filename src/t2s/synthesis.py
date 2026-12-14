import contextlib
import os
import signal
import subprocess
import threading
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Final, final

from t2s.effects import sleep
from t2s.errors import (
    GapSilenceError,
    KokoroSynthesisError,
    SaySynthesisError,
    SynthesisError,
    SynthesisShutdown,
)
from t2s.monads import (
    IO,
    Reference,
    io,
    io_bind,
    io_map,
    io_pure,
    io_rescue,
    io_run,
    make_reference,
    modify_reference,
    read_reference,
)
from t2s.phonon import PhononPlan, phonon_render
from t2s.pure import CacheFile, evictions, prefetch_window

say_render_attempts: Final = 3
say_retry_backoff_seconds: Final = 0.25
say_timeout_base_seconds: Final = 10.0
say_timeout_seconds_per_character: Final = 0.05
kokoro_timeout_base_seconds: Final = 120.0
kokoro_timeout_seconds_per_character: Final = 0.5
missing_backend_exit_code: Final = 127
wave_failures: Final = (OSError, wave.Error)


def say_timeout_seconds(paragraph: str) -> float:
    return say_timeout_base_seconds + say_timeout_seconds_per_character * len(paragraph)


def kokoro_timeout_seconds(paragraph: str) -> float:
    return kokoro_timeout_base_seconds + kokoro_timeout_seconds_per_character * len(
        paragraph
    )


def prune_cache(cache_directory: Path, limit_megabytes: float) -> IO[None]:
    def pruned() -> None:
        if not cache_directory.is_dir():
            return
        for part in cache_directory.glob("*.part"):
            part.unlink(missing_ok=True)
        if limit_megabytes <= 0:
            return
        wav_files = (
            (path, path.stat())
            for path in cache_directory.glob("*.wav")
            if path.is_file()
        )
        cache_files = [
            CacheFile(path, stat_result.st_size, stat_result.st_mtime)
            for path, stat_result in wav_files
        ]
        for path in evictions(cache_files, limit_megabytes * 1024 * 1024):
            path.unlink(missing_ok=True)

    return io(pruned)


@final
@dataclass(frozen=True, slots=True)
class WorkerState:
    cursor: int
    failed: Mapping[int, SynthesisError]
    stop_requested: bool


@final
@dataclass(frozen=True, slots=True)
class SayPlan:
    command: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True)
class KokoroPlan:
    command: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True)
class KokoroMlxPlan:
    command: tuple[str, ...]


type SynthesisPlan = SayPlan | KokoroPlan | PhononPlan | KokoroMlxPlan


@final
@dataclass(frozen=True, slots=True)
class SynthesisWorker:
    paragraphs: tuple[str, ...]
    keys: tuple[str, ...]
    cache_directory: Path
    synthesis_plan: SynthesisPlan
    ahead: int
    gap_milliseconds: int
    state: Reference[WorkerState]


def make_worker(
    paragraphs: Sequence[str],
    keys: Sequence[str],
    cache_directory: Path,
    synthesis_plan: SynthesisPlan,
    ahead: int = 3,
    gap_milliseconds: int = 0,
) -> IO[SynthesisWorker]:
    return io_bind(
        make_reference(WorkerState(cursor=0, failed={}, stop_requested=False)),
        lambda state: io_pure(
            SynthesisWorker(
                paragraphs=tuple(paragraphs),
                keys=tuple(keys),
                cache_directory=cache_directory,
                synthesis_plan=synthesis_plan,
                ahead=ahead,
                gap_milliseconds=gap_milliseconds,
                state=state,
            )
        ),
    )


def path_for(worker: SynthesisWorker, index: int) -> Path:
    return worker.cache_directory / f"{worker.keys[index]}.wav"


def set_cursor(worker: SynthesisWorker, index: int) -> IO[None]:
    return modify_reference(
        worker.state,
        lambda state: replace(state, cursor=index) if state.cursor != index else state,
    )


def clear_failure(worker: SynthesisWorker, index: int) -> IO[None]:
    return modify_reference(
        worker.state,
        lambda state: replace(
            state,
            failed={
                failed_index: error
                for failed_index, error in state.failed.items()
                if failed_index != index
            },
        ),
    )


@final
@dataclass(frozen=True, slots=True)
class SynthesisFailed:
    index: int
    error: SynthesisError


def ensure(worker: SynthesisWorker, index: int) -> IO[Path | SynthesisFailed]:
    def awaited() -> Path | SynthesisFailed:
        while True:
            path = path_for(worker, index)
            if path.exists():
                return path
            state = io_run(read_reference(worker.state))
            failed_error = state.failed.get(index)
            if failed_error is not None:
                return SynthesisFailed(index, failed_error)
            if state.stop_requested:
                return SynthesisFailed(index, SynthesisShutdown())
            io_run(sleep(0.1))

    return io(awaited)


def stop_worker(worker: SynthesisWorker) -> IO[None]:
    return modify_reference(
        worker.state, lambda state: replace(state, stop_requested=True)
    )


def start_worker(worker: SynthesisWorker) -> IO[None]:
    def started() -> None:
        threading.Thread(target=run_worker, args=(worker,), daemon=True).start()

    return io(started)


def missing_candidates(worker: SynthesisWorker, state: WorkerState) -> tuple[int, ...]:
    return tuple(
        index
        for index in prefetch_window(state.cursor, worker.ahead, len(worker.keys))
        if index not in state.failed
    )


def run_worker(worker: SynthesisWorker) -> None:
    while True:
        state = io_run(read_reference(worker.state))
        if state.stop_requested:
            return
        candidates = missing_candidates(worker, state)
        target = next(
            (index for index in candidates if not path_for(worker, index).exists()),
            None,
        )
        match target:
            case None:
                io_run(sleep(0.1))
            case _:
                io_run(render(worker, target))


def record_failure(
    worker: SynthesisWorker, index: int, error: SynthesisError
) -> IO[None]:
    return modify_reference(
        worker.state,
        lambda state: replace(state, failed={**state.failed, index: error}),
    )


def run_synthesis(
    arguments: Sequence[str],
    paragraph: str,
    partial_file_path: Path,
    timeout_seconds: float,
    make_error: Callable[[int, str], SynthesisError],
) -> IO[SynthesisError | None]:
    def ran() -> SynthesisError | None:
        try:
            process = subprocess.Popen(
                arguments,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exception:
            return make_error(
                missing_backend_exit_code, f"{type(exception).__name__}: {exception}"
            )
        exit_code: int
        try:
            standard_output, standard_error = process.communicate(
                paragraph.encode("utf-8"), timeout=timeout_seconds
            )
            exit_code = process.returncode
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            standard_output, standard_error = process.communicate()
            exit_code = process.returncode
        if exit_code == 0 and partial_file_path.exists():
            return None
        detail_bytes = standard_error if standard_error.strip() else standard_output
        detail_lines = tuple(
            line
            for line in detail_bytes.decode("utf-8", "replace").splitlines()
            if line.strip()
        )
        return make_error(exit_code, " | ".join(detail_lines[-5:]))

    return io(ran)


def run_say(
    command: Sequence[str], paragraph: str, partial_file_path: Path
) -> IO[SynthesisError | None]:
    return run_synthesis(
        (*command, "-o", str(partial_file_path)),
        paragraph,
        partial_file_path,
        say_timeout_seconds(paragraph),
        SaySynthesisError,
    )


def run_kokoro(
    command: Sequence[str], paragraph: str, partial_file_path: Path
) -> IO[SynthesisError | None]:
    return run_synthesis(
        (*command[:2], str(partial_file_path), *command[2:]),
        paragraph,
        partial_file_path,
        kokoro_timeout_seconds(paragraph),
        KokoroSynthesisError,
    )


def synthesis_error_is_transient(error: SynthesisError) -> bool:
    match error:
        case (
            SaySynthesisError(exit_code=exit_code)
            | KokoroSynthesisError(exit_code=exit_code)
        ):
            return exit_code < 0
        case _:
            return False


def render_process_attempt(
    runner: Callable[[Sequence[str], str, Path], IO[SynthesisError | None]],
    command: Sequence[str],
    paragraph: str,
    partial_file_path: Path,
    attempt: int,
) -> IO[SynthesisError | None]:
    backoff = (
        io_pure(None) if attempt == 0 else sleep(say_retry_backoff_seconds * attempt)
    )
    return io_bind(
        backoff,
        lambda _: io_bind(
            io(lambda: partial_file_path.unlink(missing_ok=True)),
            lambda _: runner(command, paragraph, partial_file_path),
        ),
    )


def render_process(
    runner: Callable[[Sequence[str], str, Path], IO[SynthesisError | None]],
    command: Sequence[str],
    paragraph: str,
    partial_file_path: Path,
) -> IO[SynthesisError | None]:
    def chained(
        effect: IO[SynthesisError | None], attempt: int
    ) -> IO[SynthesisError | None]:
        return io_bind(
            effect,
            lambda error: (
                io_pure(error)
                if error is None or not synthesis_error_is_transient(error)
                else render_process_attempt(
                    runner, command, paragraph, partial_file_path, attempt
                )
            ),
        )

    return reduce(
        chained,
        range(1, say_render_attempts),
        render_process_attempt(runner, command, paragraph, partial_file_path, 0),
    )


def run_phonon(
    plan: PhononPlan, paragraph: str, partial_file_path: Path
) -> IO[SynthesisError | None]:
    return phonon_render(plan, paragraph, partial_file_path)


def silence_frames(path: Path, gap_milliseconds: int) -> IO[bytes]:
    def measured() -> bytes:
        with wave.open(str(path), "rb") as wav:
            samples_per_frame = wav.getsampwidth() * wav.getnchannels()
            frame_count = int(round(gap_milliseconds * wav.getframerate() / 1000))
        return bytes(frame_count * samples_per_frame)

    return io(measured)


def append_gap_silence(path: Path, gap_milliseconds: int) -> IO[SynthesisError | None]:
    if gap_milliseconds <= 0:
        return io_pure(None)
    return io_bind(
        io_rescue(silence_frames(path, gap_milliseconds), wave_failures),
        lambda silence: appended_gap_silence(path, silence),
    )


def appended_gap_silence(
    path: Path, silence: bytes | BaseException
) -> IO[SynthesisError | None]:
    match silence:
        case BaseException() as exception:
            return io_pure(GapSilenceError(detail=str(exception)))
        case bytes() as silence_bytes:

            def appended() -> None:
                with wave.open(str(path), "rb") as source:
                    parameters = source.getparams()
                    frames = source.readframes(source.getnframes())
                with wave.open(str(path), "wb") as target:
                    target.setparams(parameters)
                    target.writeframes(frames + silence_bytes)

            return io_map(io_rescue(io(appended), wave_failures), gap_silence_outcome)


def gap_silence_outcome(outcome: None | BaseException) -> SynthesisError | None:
    match outcome:
        case BaseException() as exception:
            return GapSilenceError(detail=str(exception))
        case None:
            return None


@final
@dataclass(frozen=True, slots=True)
class SynthesisOutput:
    partial_file_path: Path
    error: SynthesisError | None


def render(worker: SynthesisWorker, index: int) -> IO[None]:
    def published(output: SynthesisOutput) -> IO[None]:
        return io_bind(
            gapped_output(worker, output),
            lambda gapped: publish_render(worker, index, gapped),
        )

    return io_bind(synthesized_output(worker, index), published)


def synthesized_output(worker: SynthesisWorker, index: int) -> IO[SynthesisOutput]:
    path = path_for(worker, index)
    paragraph = worker.paragraphs[index]
    match worker.synthesis_plan:
        case SayPlan(command=command):
            partial_file_path = path.with_name(path.name + ".part")
            return io_map(
                render_process(run_say, command, paragraph, partial_file_path),
                lambda error: SynthesisOutput(partial_file_path, error),
            )
        case KokoroPlan(command=command):
            partial_file_path = path.with_name(f"{path.stem}.part.wav")
            return io_map(
                render_process(run_kokoro, command, paragraph, partial_file_path),
                lambda error: SynthesisOutput(partial_file_path, error),
            )
        case KokoroMlxPlan(command=command):
            partial_file_path = path.with_name(f"{path.stem}.part.wav")
            return io_map(
                render_process(run_kokoro, command, paragraph, partial_file_path),
                lambda error: SynthesisOutput(partial_file_path, error),
            )
        case PhononPlan() as plan:
            partial_file_path = path.with_name(path.name + ".part")
            return io_map(
                run_phonon(plan, paragraph, partial_file_path),
                lambda error: SynthesisOutput(partial_file_path, error),
            )


def gapped_output(
    worker: SynthesisWorker, output: SynthesisOutput
) -> IO[SynthesisOutput]:
    match output.error:
        case None:
            return io_map(
                append_gap_silence(output.partial_file_path, worker.gap_milliseconds),
                lambda error: SynthesisOutput(output.partial_file_path, error),
            )
        case _:
            return io_pure(output)


def publish_render(
    worker: SynthesisWorker, index: int, output: SynthesisOutput
) -> IO[None]:
    if output.error is None:

        def published() -> None:
            output.partial_file_path.replace(path_for(worker, index))

        return io(published)
    return record_failure(worker, index, output.error)
