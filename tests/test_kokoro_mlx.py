import runpy
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pytest
from conftest import fake_binary_wrapper

from t2s.kokoro_mlx import (
    KokoroMlxSettings,
    ensure_kokoro_mlx_adapter,
    kokoro_mlx_command,
    parse_kokoro_mlx_settings,
    resolve_kokoro_mlx_data_directory,
)
from t2s.kokoro_mlx_adapter_script import ADAPTER_SCRIPT
from t2s.monads import Failure, Success, io_run
from t2s.pure import cache_key
from t2s.synthesis import (
    KokoroMlxPlan,
    SynthesisWorker,
    ensure,
    make_worker,
    start_worker,
)

FAKE_KOKORO: Final = Path(__file__).resolve().parent / "fake_kokoro.py"


def test_parse_kokoro_mlx_settings_defaults() -> None:
    assert parse_kokoro_mlx_settings(()) == Success(
        KokoroMlxSettings(
            voice=None,
            lang="en-us",
            speed=1.0,
            model="mlx-community/Kokoro-82M-bf16",
        )
    )


def test_parse_kokoro_mlx_settings_overrides() -> None:
    assert parse_kokoro_mlx_settings(
        (
            "voice=bf_emma,af_sarah",
            "lang=en-gb",
            "speed=1.5",
            "model=mlx-community/Kokoro-82M-8bit",
        )
    ) == Success(
        KokoroMlxSettings(
            voice="bf_emma,af_sarah",
            lang="en-gb",
            speed=1.5,
            model="mlx-community/Kokoro-82M-8bit",
        )
    )


def test_parse_kokoro_mlx_settings_rejects_unknown_option() -> None:
    match parse_kokoro_mlx_settings(("nonsense=1",)):
        case Failure(error):
            assert "unknown kokoro-mlx option 'nonsense'" in error.message
            assert "voice, lang, speed, model" in error.message
            assert error.exit_code == 2
        case _:
            pytest.fail("expected a failure")


def test_parse_kokoro_mlx_settings_rejects_missing_value() -> None:
    match parse_kokoro_mlx_settings(("speed",)):
        case Failure(error):
            assert "malformed kokoro-mlx option 'speed'" in error.message
        case _:
            pytest.fail("expected a failure")


def test_parse_kokoro_mlx_settings_rejects_bad_number() -> None:
    match parse_kokoro_mlx_settings(("speed=quick",)):
        case Failure(error):
            assert "kokoro-mlx option 'speed' expects a number, got 'quick'" in (
                error.message
            )
        case _:
            pytest.fail("expected a failure")


def test_resolve_kokoro_mlx_data_directory_uses_absolute_xdg_data_home() -> None:
    directory = resolve_kokoro_mlx_data_directory(
        {"XDG_DATA_HOME": "/tmp/data"}, Path("/home/user")
    )
    assert directory == Path("/tmp/data/t2s/kokoro-mlx")


def test_resolve_kokoro_mlx_data_directory_falls_back_to_home() -> None:
    home = Path("/home/user")
    relative = resolve_kokoro_mlx_data_directory({"XDG_DATA_HOME": "relative"}, home)
    empty = resolve_kokoro_mlx_data_directory({}, home)
    expected = home / ".local" / "share" / "t2s" / "kokoro-mlx"
    assert relative == expected
    assert empty == expected


def test_kokoro_mlx_command_without_voice() -> None:
    settings = KokoroMlxSettings()
    command = kokoro_mlx_command(Path("/data/kokoro-mlx-adapter.py"), settings)
    assert command == (
        "/data/kokoro-mlx-adapter.py",
        "-",
        "--model",
        "mlx-community/Kokoro-82M-bf16",
        "--lang",
        "en-us",
        "--speed",
        "1.0",
    )


def test_kokoro_mlx_command_with_voice() -> None:
    settings = KokoroMlxSettings(voice="af_sarah", speed=1.25)
    command = kokoro_mlx_command(Path("/data/adapter.py"), settings)
    assert command[0] == "/data/adapter.py"
    assert command[1] == "-"
    assert command[4:6] == ("--voice", "af_sarah")
    assert command[8:10] == ("--speed", "1.25")


def adapter_module(tmp_path: Path) -> dict[str, Any]:
    script = tmp_path / "kokoro_mlx_adapter.py"
    script.write_text(ADAPTER_SCRIPT, encoding="utf-8")
    return runpy.run_path(str(script))


def adapter_function(tmp_path: Path, name: str) -> Callable[..., object]:
    function: Callable[..., object] = adapter_module(tmp_path)[name]
    assert callable(function)
    return function


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("en-us", "a"),
        ("en-gb", "b"),
        ("ja", "j"),
        ("zh", "z"),
        ("es", "e"),
        ("fr", "f"),
        ("hi", "h"),
        ("it", "i"),
        ("pt-br", "p"),
        ("EN-US", "a"),
    ],
)
def test_resolve_lang_code_maps_supported_languages(
    tmp_path: Path, code: str, expected: str
) -> None:
    resolve_lang_code = adapter_function(tmp_path, "resolve_lang_code")
    assert resolve_lang_code(code) == expected


def test_resolve_lang_code_rejects_unknown_language(tmp_path: Path) -> None:
    resolve_lang_code = adapter_function(tmp_path, "resolve_lang_code")
    with pytest.raises(SystemExit) as raised:
        resolve_lang_code("de")
    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("af_bella", (("af_bella",), (1.0,))),
        ("bf_emma,af_sarah", (("bf_emma", "af_sarah"), (1.0, 1.0))),
        (
            "af_bella:0.6,af_sarah:0.4",
            (("af_bella", "af_sarah"), (0.6, 0.4)),
        ),
        (
            " af_bella : 0.6 , af_sarah : 0.4 ",
            (("af_bella", "af_sarah"), (0.6, 0.4)),
        ),
    ],
)
def test_parse_voice_spec_splits_names_and_weights(
    tmp_path: Path, spec: str, expected: tuple[tuple[str, ...], tuple[float, ...]]
) -> None:
    parse_voice_spec = adapter_function(tmp_path, "parse_voice_spec")
    assert parse_voice_spec(spec) == expected


@pytest.mark.parametrize(
    "spec",
    [
        "",
        ",",
        "af_bella,",
        ":0.5",
        "af_bella:quick",
        "af_bella:0",
        "af_bella:-1.0",
    ],
)
def test_parse_voice_spec_rejects_malformed_specs(tmp_path: Path, spec: str) -> None:
    parse_voice_spec = adapter_function(tmp_path, "parse_voice_spec")
    with pytest.raises(SystemExit) as raised:
        parse_voice_spec(spec)
    assert raised.value.code == 2


def test_ensure_kokoro_mlx_adapter_writes_executable_script(tmp_path: Path) -> None:
    data_directory = tmp_path / "xdg" / "t2s" / "kokoro-mlx"
    match io_run(ensure_kokoro_mlx_adapter(data_directory)):
        case Success(adapter_path):
            assert adapter_path == data_directory / "kokoro-mlx-adapter.py"
            assert adapter_path.read_text(encoding="utf-8") == ADAPTER_SCRIPT
            assert adapter_path.stat().st_mode & 0o111 != 0
        case _:
            pytest.fail("expected success")


def test_ensure_kokoro_mlx_adapter_rewrites_stale_content(tmp_path: Path) -> None:
    data_directory = tmp_path / "t2s" / "kokoro-mlx"
    data_directory.mkdir(parents=True)
    adapter_path = data_directory / "kokoro-mlx-adapter.py"
    adapter_path.write_text("stale adapter", encoding="utf-8")
    adapter_path.chmod(0o644)
    match io_run(ensure_kokoro_mlx_adapter(data_directory)):
        case Success(path):
            assert path == adapter_path
            assert path.read_text(encoding="utf-8") == ADAPTER_SCRIPT
            assert path.stat().st_mode & 0o111 != 0
        case _:
            pytest.fail("expected success")


def test_ensure_kokoro_mlx_adapter_is_a_no_op_when_current(tmp_path: Path) -> None:
    data_directory = tmp_path / "t2s" / "kokoro-mlx"
    match io_run(ensure_kokoro_mlx_adapter(data_directory)):
        case Success(adapter_path):
            written = adapter_path.stat()
        case _:
            pytest.fail("expected success")
    match io_run(ensure_kokoro_mlx_adapter(data_directory)):
        case Success(adapter_path):
            rewritten = adapter_path.stat()
        case _:
            pytest.fail("expected success")
    assert rewritten.st_mtime_ns == written.st_mtime_ns
    assert rewritten.st_mode == written.st_mode


def spawn_kokoro_mlx_worker(tmp_path: Path, paragraphs: list[str]) -> SynthesisWorker:
    fake_kokoro = fake_binary_wrapper(tmp_path, "fake_kokoro_mlx", FAKE_KOKORO, {})
    cache = tmp_path / "cache"
    cache.mkdir()
    cache_keys = tuple(cache_key(("LEI16@24000",), p) for p in paragraphs)
    plan = KokoroMlxPlan(
        command=(
            fake_kokoro,
            "-",
            "--model",
            "mlx-community/Kokoro-82M-bf16",
            "--voice",
            "bf_emma,af_sarah",
            "--lang",
            "en-us",
            "--speed",
            "1.0",
        )
    )
    worker = io_run(make_worker(paragraphs, cache_keys, cache, plan))
    io_run(start_worker(worker))
    return worker


def test_kokoro_mlx_plan_renders_through_run_kokoro(tmp_path: Path) -> None:
    worker = spawn_kokoro_mlx_worker(tmp_path, ["only paragraph"])
    rendered = io_run(ensure(worker, 0))
    assert isinstance(rendered, Path)
    with wave.open(str(rendered), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 24000


def test_kokoro_mlx_plan_is_part_of_the_synthesis_plan_union() -> None:
    plan = KokoroMlxPlan(command=("adapter", "-", "--model", "m"))
    match plan:
        case KokoroMlxPlan(command=("adapter", "-", "--model", "m")):
            pass
        case _:
            pytest.fail("expected the kokoro-mlx plan to dispatch")


def test_adapter_script_requires_output_path_without_warmup(
    tmp_path: Path,
) -> None:
    run_adapter = adapter_function(tmp_path, "run_adapter")
    make_arguments = adapter_function(tmp_path, "AdapterArguments")
    arguments = make_arguments(
        model="m",
        voice="af_heart",
        lang="en-us",
        speed=1.0,
        output=None,
        warmup=False,
    )
    with pytest.raises(SystemExit) as raised:
        run_adapter(arguments)
    assert raised.value.code == 2
