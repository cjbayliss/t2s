import json
import os
import socket
import sys
import threading
import time
from typing import TextIO, final


def file_is_corrupt(path: str) -> bool:
    try:
        with open(path, "rb") as audio_file:
            return audio_file.read(4) != b"RIFF"
    except OSError:
        return False


@final
class Server:
    def __init__(self, socket_path: str) -> None:
        self.lock = threading.Lock()
        self.listeners: list[TextIO] = []
        self.playlist: list[int] = []
        self.paths: dict[int, str] = {}
        self.playing: int | None = None
        self.next_entry_id = 0
        self.append_count = 0
        self.failing: set[int] = set()
        self.delay = float(os.environ.get("FAKE_MPV_DELAY", "0.05"))
        fail_at_text = os.environ.get("FAKE_MPV_FAIL_AT")
        self.fail_at = int(fail_at_text) if fail_at_text else None
        self.log_path = os.environ.get("FAKE_MPV_LOG")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(socket_path)
        self.server.listen(8)

    def broadcast(self, message: dict[str, object]) -> None:
        encoded = json.dumps(message) + "\n"
        with self.lock:
            listeners = tuple(self.listeners)
        for writer in listeners:
            try:
                writer.write(encoded)
                writer.flush()
            except OSError:
                pass

    def log(self, path: str) -> None:
        if not self.log_path:
            return
        with open(self.log_path, "a", encoding="utf-8") as log_file:
            log_file.write(path + "\n")

    def append(self, path: str) -> int:
        with self.lock:
            self.next_entry_id += 1
            entry_id = self.next_entry_id
            self.playlist.append(entry_id)
            self.paths[entry_id] = path
            self.append_count += 1
            if self.fail_at is not None and self.append_count == self.fail_at:
                self.failing.add(entry_id)
            start = self.playing is None
            if start:
                self.playing = entry_id
        if start:
            threading.Thread(target=self.play, args=(entry_id,), daemon=True).start()
        return entry_id

    def play(self, entry_id: int) -> None:
        path = self.paths.get(entry_id)
        if self.delay:
            time.sleep(self.delay)
        self.broadcast({"event": "start-file", "playlist_entry_id": entry_id})
        if path is not None and file_is_corrupt(path):
            self.broadcast(
                {
                    "event": "end-file",
                    "reason": "error",
                    "playlist_entry_id": entry_id,
                    "file_error": "unrecognized file format",
                }
            )
        elif entry_id in self.failing:
            self.broadcast(
                {
                    "event": "end-file",
                    "reason": "error",
                    "playlist_entry_id": entry_id,
                    "file_error": "fake playback error: output device vanished",
                }
            )
        else:
            if path:
                self.log(path)
            self.broadcast(
                {
                    "event": "end-file",
                    "reason": "eof",
                    "playlist_entry_id": entry_id,
                }
            )
        with self.lock:
            if entry_id in self.playlist:
                self.playlist.remove(entry_id)
            following = self.playlist[0] if self.playlist else None
            self.playing = following
        if following is not None:
            self.play(following)

    def stop(self) -> None:
        with self.lock:
            playing = self.playing
            self.playing = None
            self.playlist.clear()
        if playing is not None:
            self.broadcast(
                {
                    "event": "end-file",
                    "reason": "stop",
                    "playlist_entry_id": playing,
                }
            )

    def playlist_state(self) -> list[dict[str, object]]:
        with self.lock:
            return [
                {
                    "id": entry_id,
                    "filename": f"entry-{entry_id}",
                    "playing": entry_id == self.playing,
                }
                for entry_id in self.playlist
            ]

    def serve(self, reader: TextIO, writer: TextIO) -> None:
        with self.lock:
            self.listeners.append(writer)
        try:
            while True:
                line = reader.readline()
                if not line:
                    return
                self.dispatch(json.loads(line), writer)
        except OSError, ValueError:
            return
        finally:
            with self.lock:
                if writer in self.listeners:
                    self.listeners.remove(writer)

    def dispatch(self, request: dict[str, object], writer: TextIO) -> None:
        command = request.get("command", [])
        request_id = request.get("request_id", 0)
        match command:
            case ["loadfile", str() as path, "append-play"]:
                entry_id = self.append(path)
                self.reply(
                    writer,
                    {
                        "error": "success",
                        "data": {"playlist_entry_id": entry_id},
                        "request_id": request_id,
                    },
                )
            case ["get_property", "playlist"]:
                self.reply(
                    writer,
                    {
                        "error": "success",
                        "data": self.playlist_state(),
                        "request_id": request_id,
                    },
                )
            case ["stop"]:
                self.stop()
                self.reply(
                    writer, {"error": "success", "data": None, "request_id": request_id}
                )
            case ["quit"]:
                self.reply(
                    writer, {"error": "success", "data": None, "request_id": request_id}
                )
                os._exit(0)
            case _:
                self.reply(
                    writer,
                    {"error": "invalid parameter", "request_id": request_id},
                )

    def reply(self, writer: TextIO, message: dict[str, object]) -> None:
        try:
            writer.write(json.dumps(message) + "\n")
            writer.flush()
        except OSError:
            pass


def main() -> int:
    arguments = sys.argv[1:]
    socket_path = next(
        (
            argument.partition("=")[2]
            for argument in arguments
            if argument.startswith("--input-ipc-server=")
        ),
        "?",
    )
    args_log = os.environ.get("FAKE_MPV_ARGS_LOG")
    if args_log:
        with open(args_log, "a", encoding="utf-8") as log_file:
            log_file.write("\n".join(arguments) + "\n---\n")
    server = Server(socket_path)
    while True:
        connection, _ = server.server.accept()
        reader = connection.makefile("r", encoding="utf-8", newline="\n")
        writer = connection.makefile("w", encoding="utf-8", newline="\n")
        threading.Thread(
            target=server.serve, args=(reader, writer), daemon=True
        ).start()


if __name__ == "__main__":
    sys.exit(main())
