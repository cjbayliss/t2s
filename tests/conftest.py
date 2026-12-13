import importlib.util
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final, final

import pytest

REPO: Final = Path(__file__).resolve().parent.parent
FAKE_SAY_SRC: Final = Path(__file__).resolve().parent / "fake_say.py"
FAKE_MPV_SRC: Final = Path(__file__).resolve().parent / "fake_mpv.py"
FAKE_PTTS_SRC: Final = Path(__file__).resolve().parent / "fake_ptts.py"
FAKE_KOKORO_SRC: Final = Path(__file__).resolve().parent / "fake_kokoro.py"


@pytest.fixture(scope="session", autouse=True)
def coverage_process_start() -> None:
    os.environ.setdefault("COVERAGE_PROCESS_START", str(REPO / "pyproject.toml"))


def wait_until(
    predicate: Callable[[], bool], timeout: float = 10.0, step: float = 0.02
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


@final
@dataclass(frozen=True, slots=True)
class Fakes:
    say_binary: str
    say_log: Path
    kokoro_binary: str
    kokoro_log: Path
    kokoro_args_log: Path
    mpv_binary: str
    mpv_log: Path
    mpv_args_log: Path

    def mpv_played_texts(self) -> list[str]:
        return texts_played(self.say_log, self.mpv_log)

    def mpv_invocation_lines(self) -> tuple[str, ...]:
        if not self.mpv_args_log.exists():
            return ()
        return tuple(self.mpv_args_log.read_text(encoding="utf-8").splitlines())

    def kokoro_played_texts(self, play_log: Path) -> list[str]:
        return texts_played(self.kokoro_log, play_log)

    def kokoro_invocation_lines(self) -> tuple[str, ...]:
        if not self.kokoro_args_log.exists():
            return ()
        return tuple(self.kokoro_args_log.read_text(encoding="utf-8").splitlines())


def texts_played(say_log: Path, play_log: Path) -> list[str]:
    mapping: dict[str, str] = {}
    if say_log.exists():
        for line in say_log.read_text().splitlines():
            path, _, text = line.partition("\t")
            mapping[path] = text
    if not play_log.exists():
        return []
    return [
        mapping.get(path, path)
        for path in play_log.read_text().splitlines()
        if path.strip()
    ]


def fake_binary_wrapper(
    tmp_path: Path, name: str, source: Path, environment: Mapping[str, str | Path]
) -> str:
    script = tmp_path / name
    exports = tuple(
        line
        for key, value in environment.items()
        for line in (f"{key}='{value}'", f"export {key}")
    )
    lines = ("#!/bin/sh", *exports, f"exec '{sys.executable}' '{source}' \"$@\"")
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return str(script)


@pytest.fixture
def fakes(tmp_path: Path) -> Fakes:
    if os.name != "posix":
        pytest.skip("fake binaries require a POSIX shell")
    say_log = tmp_path / "say.log"
    kokoro_log = tmp_path / "kokoro.log"
    kokoro_args_log = tmp_path / "kokoro-args.log"
    mpv_log = tmp_path / "mpv-play.log"
    mpv_args_log = tmp_path / "mpv-args.log"
    say = fake_binary_wrapper(
        tmp_path, "fake_say", FAKE_SAY_SRC, {"FAKE_SAY_LOG": say_log}
    )
    mpv = fake_binary_wrapper(
        tmp_path,
        "mpv",
        FAKE_MPV_SRC,
        {
            "FAKE_MPV_LOG": mpv_log,
            "FAKE_MPV_ARGS_LOG": mpv_args_log,
            "FAKE_MPV_DELAY": "0.01",
        },
    )
    kokoro = fake_binary_wrapper(
        tmp_path,
        "fake_kokoro",
        FAKE_KOKORO_SRC,
        {
            "FAKE_KOKORO_LOG": kokoro_log,
            "FAKE_KOKORO_ARGS_LOG": kokoro_args_log,
        },
    )
    return Fakes(
        say_binary=say,
        say_log=say_log,
        kokoro_binary=kokoro,
        kokoro_log=kokoro_log,
        kokoro_args_log=kokoro_args_log,
        mpv_binary=mpv,
        mpv_log=mpv_log,
        mpv_args_log=mpv_args_log,
    )


@final
@dataclass(frozen=True, slots=True)
class FakePhonon:
    module_directory: Path
    log: Path

    def lines(self) -> tuple[str, ...]:
        if not self.log.exists():
            return ()
        return tuple(self.log.read_text(encoding="utf-8").splitlines())

    def played_texts(self, play_log: Path) -> list[str]:
        mapping: dict[str, str] = {}
        for line in self.lines():
            kind, _, rest = line.partition("\t")
            if kind == "save":
                path, _, text = rest.partition("\t")
                mapping[path.removesuffix(".part")] = text
        if not play_log.exists():
            return []
        return [
            mapping.get(path, path)
            for path in play_log.read_text(encoding="utf-8").splitlines()
            if path.strip()
        ]

    def saved_lines(self) -> tuple[str, ...]:
        return tuple(line for line in self.lines() if line.startswith("save\t"))

    def load_lines(self) -> tuple[str, ...]:
        return tuple(line for line in self.lines() if line.startswith("load\t"))


@pytest.fixture
def fake_phonon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakePhonon:
    module_directory = tmp_path / "ptts-module"
    module_directory.mkdir()
    module_path = module_directory / "ptts.py"
    module_path.write_text(FAKE_PTTS_SRC.read_text(encoding="utf-8"), encoding="utf-8")
    log = tmp_path / "phonon.log"
    monkeypatch.setenv("T2S_FAKE_PTTS_LOG", str(log))
    return FakePhonon(module_directory=module_directory, log=log)


@pytest.fixture
def fake_ptts(fake_phonon: FakePhonon, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("ptts", FAKE_PTTS_SRC)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "ptts", module)
    return module


def run_t2s(
    arguments: list[str],
    fakes: Fakes | None = None,
    environment_extra: dict[str, str] | None = None,
    input: bytes | None = None,
    timeout: float = 30.0,
    backend_bin: bool = True,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "t2s"]
    environment = os.environ.copy()
    if fakes is not None:
        fake_directory = Path(fakes.mpv_binary).parent
        environment["PATH"] = (
            f"{fake_directory}{os.pathsep}{environment.get('PATH', '')}"
        )
        if backend_bin:
            command += ["--backend-bin", fakes.say_binary]
    command += arguments
    if environment_extra:
        environment.update(environment_extra)
    result = subprocess.run(
        command,
        input=input,
        stdin=subprocess.DEVNULL if input is None else None,
        capture_output=True,
        env=environment,
        timeout=timeout,
        cwd=REPO,
        start_new_session=True,
    )
    return subprocess.CompletedProcess(
        result.args,
        result.returncode,
        result.stdout.decode("utf-8", "replace"),
        result.stderr.decode("utf-8", "replace"),
    )
