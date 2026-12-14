import os
import subprocess
import sys
from pathlib import Path
from typing import Final

from conftest import FakePhonon, Fakes, run_t2s, wait_until

DOC: Final = (
    "First paragraph has a few words.\n"
    "\n"
    "Second paragraph is here with CRASHER inside.\n"
    "\n"
    "Third and final paragraph."
)

PARAGRAPHS: Final = (
    "First paragraph has a few words.",
    "Second paragraph is here with CRASHER inside.",
    "Third and final paragraph.",
)


def run_doc(
    fakes: Fakes,
    tmp_path: Path,
    text: str,
    *extra: str,
    environment_extra: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    doc = tmp_path / "doc.txt"
    doc.write_text(text)
    cache = tmp_path / "cache"
    arguments = [str(doc), "--cache-dir", str(cache), "-B", "say", *extra]
    result = run_t2s(arguments, fakes, environment_extra=environment_extra)
    return result, cache


def run_phonon_doc(
    fake_phonon: FakePhonon,
    fakes: Fakes,
    tmp_path: Path,
    text: str,
    *extra: str,
    environment_extra: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    doc = tmp_path / "doc.txt"
    doc.write_text(text)
    cache = tmp_path / "cache"
    python_path = os.pathsep.join(
        (str(fake_phonon.module_directory), os.environ.get("PYTHONPATH", ""))
    ).rstrip(os.pathsep)
    environment = {"PYTHONPATH": python_path}
    if environment_extra:
        environment.update(environment_extra)
    arguments = [
        str(doc),
        "--cache-dir",
        str(cache),
        "-B",
        "phonon",
        *extra,
    ]
    result = run_t2s(arguments, fakes, environment_extra=environment, backend_bin=False)
    return result, cache


def test_reads_all_paragraphs_in_order(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(fakes, tmp_path, DOC)
    assert result.returncode == 0, result.stderr
    for marker in ("1/3", "2/3", "3/3"):
        assert marker in result.stdout
    assert "done" in result.stdout
    assert result.stderr == ""
    assert fakes.mpv_played_texts() == list(PARAGRAPHS)
    assert result.stdout.count("- ") >= 3


def test_mpv_pins_core_audio_flags_only_on_macos(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(fakes, tmp_path, DOC)
    assert result.returncode == 0, result.stderr
    raw_log = fakes.mpv_args_log.read_text(encoding="utf-8")
    blocks = [block for block in raw_log.split("---") if block.strip()]
    assert blocks, "fake mpv recorded no arguments"
    arguments = blocks[0].splitlines()
    assert "--idle=yes" in arguments
    assert ("--audio-channels=stereo" in arguments) == (sys.platform == "darwin")
    assert ("--audio-format=float" in arguments) == (sys.platform == "darwin")


def test_stdin_pipeline(fakes: Fakes, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    result = run_t2s(
        ["--cache-dir", str(cache), "-B", "say"],
        fakes,
        input=b"Piped in.\n\nSecond piped.\n",
    )
    assert result.returncode == 0, result.stderr
    assert "1/2" in result.stdout and "2/2" in result.stdout
    assert fakes.mpv_played_texts() == ["Piped in.", "Second piped."]


def test_start_flag_skips_earlier_paragraphs(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(fakes, tmp_path, DOC, "--start", "2")
    assert result.returncode == 0, result.stderr
    assert "2/3" in result.stdout
    assert "1/3" not in result.stdout
    assert fakes.mpv_played_texts() == list(PARAGRAPHS[1:])


def test_start_out_of_range_is_usage_error(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(fakes, tmp_path, DOC, "--start", "99")
    assert result.returncode == 2
    assert "out of range" in result.stderr


def test_missing_file_is_usage_error(fakes: Fakes) -> None:
    result = run_t2s(["/nonexistent/nope.txt", "--cache-dir", "/tmp/t2s-x"], fakes)
    assert result.returncode == 2
    assert "cannot read" in result.stderr


def test_empty_input_errors(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(fakes, tmp_path, "\n\n   \n")
    assert result.returncode == 1
    assert "no text" in result.stderr


def test_empty_stdin_errors(fakes: Fakes, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    result = run_t2s(["--cache-dir", str(cache), "-B", "say"], fakes, input=b"")
    assert result.returncode == 1
    assert "no text" in result.stderr


def test_synthesis_failure_skips_paragraph(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(
        fakes, tmp_path, DOC, environment_extra={"FAKE_SAY_FAIL_TEXT": "CRASHER"}
    )
    assert result.returncode == 1, result.stderr
    assert "1/3" in result.stdout and "3/3" in result.stdout
    assert "could not render" in result.stderr
    assert "continuing with next paragraph" in result.stderr
    played = fakes.mpv_played_texts()
    assert played[0] == PARAGRAPHS[0]
    assert PARAGRAPHS[2] in played


def test_synthesis_failure_on_last_paragraph(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(
        fakes,
        tmp_path,
        "Only paragraph with CRASHER here.",
        environment_extra={"FAKE_SAY_FAIL_TEXT": "CRASHER"},
    )
    assert result.returncode == 1
    assert "could not render" in result.stderr
    assert "done (with errors)" in result.stdout


def test_playback_failure_continues_noninteractive(
    fakes: Fakes, tmp_path: Path
) -> None:
    result, _ = run_doc(
        fakes, tmp_path, DOC, environment_extra={"FAKE_MPV_FAIL_AT": "2"}
    )
    assert result.returncode == 1, result.stderr
    assert "playback failed" in result.stderr
    assert "continuing with next paragraph" in result.stderr
    played = fakes.mpv_played_texts()
    assert played[0] == PARAGRAPHS[0]
    assert PARAGRAPHS[2] in played


def test_exit_code_reflects_errors(fakes: Fakes, tmp_path: Path) -> None:
    clean, _ = run_doc(fakes, tmp_path, DOC)
    assert clean.returncode == 0, clean.stderr
    failing, _ = run_doc(
        fakes, tmp_path, DOC, environment_extra={"FAKE_MPV_FAIL_AT": "1"}
    )
    assert failing.returncode == 1, failing.stderr
    assert "done (with errors)" in failing.stdout


def test_corrupt_cache_file_degrades_noninteractive(
    fakes: Fakes, tmp_path: Path
) -> None:
    result, _ = run_doc(
        fakes, tmp_path, DOC, environment_extra={"FAKE_SAY_CORRUPT_TEXT": "CRASHER"}
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "could not render paragraph" in result.stderr
    assert "file does not start with RIFF id" in result.stderr
    assert "continuing with next paragraph" in result.stderr
    played = fakes.mpv_played_texts()
    assert played[0] == PARAGRAPHS[0]
    assert PARAGRAPHS[1] not in played
    assert PARAGRAPHS[2] in played


def test_cache_reused_across_runs(fakes: Fakes, tmp_path: Path) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text(DOC)
    cache = tmp_path / "cache"
    arguments = [str(doc), "--cache-dir", str(cache), "-B", "say"]

    run_t2s(arguments, fakes)
    assert wait_until(lambda: len(list(cache.glob("*.wav"))) >= len(PARAGRAPHS)), (
        "every paragraph rendered"
    )
    renders_after_first = fakes.say_log.read_text().splitlines()

    result = run_t2s(arguments, fakes)
    assert result.returncode == 0, result.stderr
    renders_after_second = fakes.say_log.read_text().splitlines()

    assert renders_after_second == renders_after_first
    assert fakes.mpv_played_texts() == list(PARAGRAPHS + PARAGRAPHS)


def test_gap_option_preserves_order(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(fakes, tmp_path, DOC, "--gap", "150")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert fakes.mpv_played_texts() == list(PARAGRAPHS)


def test_width_flag(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_doc(
        fakes,
        tmp_path,
        "one two three four five six seven eight nine ten",
        "--width",
        "20",
    )
    assert result.returncode == 0
    out_lines = [
        line
        for line in result.stdout.splitlines()
        if line and not line.startswith("- ") and "done" not in line
    ]
    assert out_lines
    assert all(len(line) <= 20 for line in out_lines)


def test_long_paragraph_display(fakes: Fakes, tmp_path: Path) -> None:
    text = (
        "The quick brown fox jumps over the lazy dog again and again "
        "while the sleepy farmer counts his sheep twice before dawn "
        "breaks over the eastern ridge and the rooster crows."
    )
    result, _ = run_doc(fakes, tmp_path, text)
    assert result.returncode == 0, result.stderr
    display = [
        line
        for line in result.stdout.splitlines()
        if line and not line.startswith("- ") and "done" not in line
    ]
    assert display
    assert all(len(line) <= 72 for line in display)
    assert " ".join(display) == text


def test_split_long_flag(fakes: Fakes, tmp_path: Path) -> None:
    paragraph = (
        "One two three four five six seven eight. "
        "Nine ten eleven twelve thirteen fourteen fifteen. "
        "Sixteen seventeen eighteen nineteen twenty."
    )
    result, _ = run_doc(
        fakes,
        tmp_path,
        paragraph + "\n\nTail paragraph.",
        "--split-long",
        "60",
    )
    assert result.returncode == 0, result.stderr
    assert "1/4" in result.stdout
    assert "4/4" in result.stdout
    assert len(fakes.mpv_played_texts()) == 4


def test_phonon_backend_reads_all_paragraphs(
    fakes: Fakes, fake_phonon: FakePhonon, tmp_path: Path
) -> None:
    result, _ = run_phonon_doc(fake_phonon, fakes, tmp_path, DOC)
    assert result.returncode == 0, result.stderr
    for marker in ("1/3", "2/3", "3/3"):
        assert marker in result.stdout
    assert "done" in result.stdout
    assert result.stderr == ""
    assert fake_phonon.played_texts(fakes.mpv_log) == list(PARAGRAPHS)


def test_phonon_failure_skips_paragraph(
    fakes: Fakes, fake_phonon: FakePhonon, tmp_path: Path
) -> None:
    result, _ = run_phonon_doc(
        fake_phonon,
        fakes,
        tmp_path,
        DOC,
        environment_extra={"T2S_FAKE_PTTS_FAIL_TEXT": "CRASHER"},
    )
    assert result.returncode == 1, result.stderr
    assert "could not render" in result.stderr
    assert "phonon refused" in result.stderr
    assert "done (with errors)" in result.stdout
    assert fake_phonon.played_texts(fakes.mpv_log) == [PARAGRAPHS[0], PARAGRAPHS[2]]


def test_phonon_unknown_option_exits_before_playback(
    fakes: Fakes, fake_phonon: FakePhonon, tmp_path: Path
) -> None:
    result, _ = run_phonon_doc(fake_phonon, fakes, tmp_path, DOC, "-O", "nonsense=1")
    assert result.returncode == 2
    assert "unknown phonon option 'nonsense'" in result.stderr
    assert not fakes.mpv_log.exists()


def run_kokoro_doc(
    fakes: Fakes,
    tmp_path: Path,
    text: str,
    *extra: str,
    environment_extra: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    doc = tmp_path / "doc.txt"
    doc.write_text(text)
    cache = tmp_path / "cache"
    kokoro_data = tmp_path / "xdg" / "t2s" / "kokoro"
    kokoro_data.mkdir(parents=True)
    (kokoro_data / "kokoro-v1.0.onnx").write_bytes(b"model")
    (kokoro_data / "voices-v1.0.bin").write_bytes(b"voices")
    environment = {"XDG_DATA_HOME": str(tmp_path / "xdg")}
    if environment_extra:
        environment.update(environment_extra)
    arguments = [
        str(doc),
        "--cache-dir",
        str(cache),
        "-B",
        "kokoro",
        "--backend-bin",
        fakes.kokoro_binary,
        *extra,
    ]
    result = run_t2s(arguments, fakes, environment_extra=environment)
    return result, cache, kokoro_data


def run_kokoro_mlx_doc(
    fakes: Fakes,
    tmp_path: Path,
    text: str,
    *extra: str,
    environment_extra: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    doc = tmp_path / "doc.txt"
    doc.write_text(text)
    cache = tmp_path / "cache"
    arguments = [
        str(doc),
        "--cache-dir",
        str(cache),
        "-B",
        "kokoro-mlx",
        "--backend-bin",
        fakes.kokoro_binary,
        *extra,
    ]
    result = run_t2s(arguments, fakes, environment_extra=environment_extra)
    return result, cache


def test_kokoro_mlx_backend_reads_all_paragraphs(fakes: Fakes, tmp_path: Path) -> None:
    result, _ = run_kokoro_mlx_doc(fakes, tmp_path, DOC)
    assert result.returncode == 0, result.stderr
    for marker in ("1/3", "2/3", "3/3"):
        assert marker in result.stdout
    assert "done" in result.stdout
    assert result.stderr == ""
    assert fakes.kokoro_played_texts(fakes.mpv_log) == list(PARAGRAPHS)
    invocations = fakes.kokoro_invocation_lines()
    assert len(invocations) == 3
    for line in invocations:
        assert "--model\tmlx-community/Kokoro-82M-bf16" in line
        assert "--voice\tbf_emma,af_sarah" in line
        assert "--lang\ten-us" in line
        assert "--speed\t1.0" in line


def test_kokoro_mlx_backend_unknown_option_exits_before_playback(
    fakes: Fakes, tmp_path: Path
) -> None:
    result, _ = run_kokoro_mlx_doc(fakes, tmp_path, DOC, "-O", "voices=x.bin")
    assert result.returncode == 2
    assert "unknown kokoro-mlx option 'voices'" in result.stderr
    assert not fakes.mpv_log.exists()


def test_kokoro_backend_reads_all_paragraphs(fakes: Fakes, tmp_path: Path) -> None:
    result, _, kokoro_data = run_kokoro_doc(fakes, tmp_path, DOC)
    assert result.returncode == 0, result.stderr
    for marker in ("1/3", "2/3", "3/3"):
        assert marker in result.stdout
    assert "done" in result.stdout
    assert result.stderr == ""
    assert fakes.kokoro_played_texts(fakes.mpv_log) == list(PARAGRAPHS)
    invocations = fakes.kokoro_invocation_lines()
    assert len(invocations) == 3
    model_flag = f"--model\t{kokoro_data / 'kokoro-v1.0.onnx'}"
    voices_flag = f"--voices\t{kokoro_data / 'voices-v1.0.bin'}"
    for line in invocations:
        fields = line.split("\t")
        assert fields[0] == "-"
        assert fields[1].endswith(".part.wav")
        assert model_flag in line
        assert voices_flag in line
        assert "--lang\ten-us" in line
        assert "--speed\t1.0" in line
        assert "--voice\tbf_emma,af_sarah" in line


def test_kokoro_forwards_voice_and_speed_options(fakes: Fakes, tmp_path: Path) -> None:
    result, _, _ = run_kokoro_doc(
        fakes,
        tmp_path,
        DOC,
        "-O",
        "voice=bf_emma,af_sarah",
        "-O",
        "speed=1.2",
    )
    assert result.returncode == 0, result.stderr
    invocations = fakes.kokoro_invocation_lines()
    assert len(invocations) == 3
    for line in invocations:
        assert "--voice\tbf_emma,af_sarah" in line
        assert "--speed\t1.2" in line
    assert fakes.kokoro_played_texts(fakes.mpv_log) == list(PARAGRAPHS)


def test_kokoro_failure_skips_paragraph(fakes: Fakes, tmp_path: Path) -> None:
    result, _, _ = run_kokoro_doc(
        fakes,
        tmp_path,
        DOC,
        environment_extra={"FAKE_KOKORO_FAIL_TEXT": "CRASHER"},
    )
    assert result.returncode == 1, result.stderr
    assert "voices file unreadable" in result.stderr
    assert "done (with errors)" in result.stdout
    assert fakes.kokoro_played_texts(fakes.mpv_log) == [PARAGRAPHS[0], PARAGRAPHS[2]]


def test_kokoro_unknown_option_exits_before_playback(
    fakes: Fakes, tmp_path: Path
) -> None:
    result, _, _ = run_kokoro_doc(fakes, tmp_path, DOC, "-O", "nonsense=1")
    assert result.returncode == 2
    assert "unknown kokoro option 'nonsense'" in result.stderr
    assert not fakes.mpv_log.exists()


def test_backend_bin_is_rejected_for_phonon(fakes: Fakes, tmp_path: Path) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text(DOC)
    result = run_t2s(
        [str(doc), "-B", "phonon", "--backend-bin", fakes.say_binary],
        fakes,
        backend_bin=False,
    )
    assert result.returncode == 2
    assert "--backend-bin does not apply to the phonon backend" in result.stderr


def test_missing_backend_binary_reports_a_render_failure(
    fakes: Fakes, tmp_path: Path
) -> None:
    result, _ = run_doc(fakes, tmp_path, DOC, "--backend-bin", "/nonexistent/say")
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "could not render paragraph" in result.stderr
    assert "No such file or directory" in result.stderr
    assert "done (with errors)" in result.stdout
