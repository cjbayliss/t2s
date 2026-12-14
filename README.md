# t2s

**NOTE:** This project is created using an LLM (mostly GLM 5.3 Flash)

Read documents aloud on macOS, one paragraph at a time - gapless mpv
playback, pausable and skippable from the keyboard, with a 72-column
paragraph display that survives audio device changes. The default
backend is Kokoro via the `kokoro-tts` CLI, using the blended
`bf_emma,af_sarah` voice, synthesizing 20 paragraphs ahead, with one
second of silence between paragraphs. The built-in `say(1)` and Gradium
Phonon neural models are also available as alternative backends, along
with a Metal GPU Kokoro backend (`kokoro-mlx`) for Apple Silicon Macs.

## Installation

Install as a standalone tool from the repository:

```sh
uv tool install git+https://github.com/cjbayliss/t2s
```

For the Phonon backend, also install the `phonon` extra, which pulls in
the `ptts` Python bindings:

```sh
uv tool install git+https://github.com/cjbayliss/t2s --with ptts
```

## Requirements

- Python 3.15 or later
- [`uv`](https://docs.astral.sh/uv/) for installation and development
- `mpv`
- Optional: the `ptts` Python package for the optional Phonon backend
- Optional: the `kokoro-tts` CLI for the optional Kokoro backend
  (`uv tool install kokoro-tts`)
- Optional (kokoro-mlx backend): Apple Silicon Mac running macOS 13.5 or
  later, with `uv` on PATH
- Optional (if using the say backend): macOS

## Usage

Read a file:

```sh
t2s document.txt
```

Read from standard input:

```sh
curl -s https://example.org/article.txt | t2s
```

Keys (read from the terminal even when the text arrives on stdin):

- `space` - pause; press again to replay the current paragraph
- `n` / `p` - skip to the next / previous paragraph
- `q`, `Ctrl-C`, or `Ctrl-D` - quit

Run a persistent foreground daemon and queue documents into it from
another terminal:

```sh
t2s --daemon
t2s --client document.txt
cat another-document.txt | t2s -c
```

The daemon accepts the regular playback and synthesis options at
startup. Queued documents are batched into one playback run when
available together, so `--ahead` can synthesize across their paragraph
boundaries. It stays available between batches. Press `q`, `Ctrl-C`, or
`Ctrl-D` in the daemon's terminal to stop it.

More examples:

```sh
# Specific voice and speech rate
t2s -O voice=Daniel -O rate=190 thesis.txt

# Start from a later paragraph
t2s --start 4 long-article.txt

# Also split paragraphs longer than 1200 characters at sentence boundaries
t2s --split-long 1200 report.txt

# Gradium Phonon backend with a catalog voice and slightly faster speech
t2s -B phonon -O voice=Easton -O duration_delta=-0.1 document.txt

# Kokoro backend with a blended voice (downloads the model and voices
# file once to $XDG_DATA_HOME/t2s/kokoro on first use)
t2s -B kokoro -O voice=bf_emma,af_sarah document.txt

# Metal GPU Kokoro backend on Apple Silicon (same blended voice)
t2s -B kokoro-mlx -O voice=bf_emma,af_sarah document.txt
```

Each paragraph is synthesized ahead of playback into an audio cache and
appended to a single persistent mpv process, so paragraphs play without
gaps. Paragraphs are numbered from 1 in the displayed output, and
`--start N` resumes from a known position.
