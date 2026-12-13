import os
import signal
import sys
import time
import wave


def main() -> int:
    text = sys.stdin.read()
    arguments = sys.argv[1:]
    fail_text = os.environ.get("FAKE_SAY_FAIL_TEXT")
    if fail_text and fail_text in text:
        sys.stderr.write("fake synthesis error: voice pack missing\n")
        return 1

    output_path = next(
        (
            arguments[position + 1]
            for position, argument in enumerate(arguments)
            if argument == "-o" and position + 1 < len(arguments)
        ),
        None,
    )
    if output_path is None:
        sys.stderr.write("fake say: no -o argument\n")
        return 2

    log_path = os.environ.get("FAKE_SAY_LOG")
    if log_path:
        logged_path = output_path.removesuffix(".part")
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"{logged_path}\t{' '.join(text.split())[:60]}\n")

    first_attempt = first_attempt_for(output_path)

    crash_text = os.environ.get("FAKE_SAY_CRASH_TEXT")
    if crash_text and crash_text in text:
        os.kill(os.getpid(), signal.SIGABRT)

    once_crash_text = os.environ.get("FAKE_SAY_CRASH_ONCE_TEXT")
    if first_attempt and once_crash_text and once_crash_text in text:
        os.kill(os.getpid(), signal.SIGABRT)

    stall_text = os.environ.get("FAKE_SAY_STALL_TEXT")
    if first_attempt and stall_text and stall_text in text:
        time.sleep(30)

    corrupt_text = os.environ.get("FAKE_SAY_CORRUPT_TEXT")
    if corrupt_text and corrupt_text in text:
        with open(output_path, "wb") as corrupt_file:
            corrupt_file.write(b"plainly not riff data")
        return 0

    with wave.open(output_path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 800)
    return 0


def first_attempt_for(output_path: str) -> bool:
    if not os.environ.get("FAKE_SAY_ATTEMPT_MARKER"):
        return True
    marker = f"{output_path}.attempted"
    if os.path.exists(marker):
        return False
    with open(marker, "w", encoding="utf-8") as marker_file:
        marker_file.write("attempted")
    return True


if __name__ == "__main__":
    sys.exit(main())
