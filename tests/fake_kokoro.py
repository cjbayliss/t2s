import os
import sys
import wave


def main() -> int:
    text = sys.stdin.read()
    arguments = sys.argv[1:]
    if not arguments:
        sys.stderr.write("fake kokoro: expected input argument\n")
        return 2
    input_name = arguments[0]
    output_path = (
        arguments[1]
        if len(arguments) > 1 and not arguments[1].startswith("--")
        else None
    )
    if output_path is None:
        sys.stderr.write("fake kokoro: no output argument after input\n")
        return 2
    if not output_path.endswith(".wav"):
        sys.stderr.write(f"fake kokoro: output must end with .wav: {output_path}\n")
        return 2
    if input_name not in ("-", "/dev/stdin"):
        sys.stderr.write(f"fake kokoro: expected stdin input: {input_name}\n")
        return 2

    args_log_path = os.environ.get("FAKE_KOKORO_ARGS_LOG")
    if args_log_path:
        with open(args_log_path, "a", encoding="utf-8") as args_log_file:
            args_log_file.write("\t".join(arguments) + "\n")

    fail_text = os.environ.get("FAKE_KOKORO_FAIL_TEXT")
    if fail_text and fail_text in text:
        sys.stderr.write("fake kokoro synthesis error: voices file unreadable\n")
        return 1

    log_path = os.environ.get("FAKE_KOKORO_LOG")
    if log_path:
        logged_path = output_path.removesuffix(".part.wav") + ".wav"
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"{logged_path}\t{' '.join(text.split())[:60]}\n")

    with wave.open(output_path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * 24000)
    return 0


if __name__ == "__main__":
    sys.exit(main())
