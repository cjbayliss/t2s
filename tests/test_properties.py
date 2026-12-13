from operator import attrgetter
from pathlib import Path
from typing import Final

from hypothesis import given, settings
from hypothesis import strategies as st

from t2s.pure import (
    CacheFile,
    EngineEvent,
    StreamChained,
    StreamFinished,
    StreamStarted,
    StreamState,
    cache_key,
    evictions,
    normalize,
    split_paragraphs,
    spoken_paragraph_text,
    stream_next_chunk,
    stream_play,
    stream_prime,
    wrap_offsets,
)

PARAGRAPH_TEXT: Final = st.text(alphabet="abckmorsu.,?! ", min_size=1, max_size=60).map(
    normalize
)

PARAGRAPHS: Final = st.lists(PARAGRAPH_TEXT.filter(bool), max_size=6)


@given(PARAGRAPHS)
def test_split_paragraphs_round_trips_joined_normalized_paragraphs(
    paragraphs: list[str],
) -> None:
    assert split_paragraphs("\n\n".join(paragraphs)) == tuple(
        map(spoken_paragraph_text, paragraphs)
    )


@given(st.text(max_size=400))
def test_split_paragraphs_yields_normalized_nonempty_paragraphs(text: str) -> None:
    paragraphs = split_paragraphs(text)
    assert all(
        paragraph and normalize(paragraph) == paragraph for paragraph in paragraphs
    )
    assert bool(paragraphs) == bool(text.strip())


@given(st.text(max_size=300), st.integers(1, 40))
def test_wrapped_lines_fit_width_and_map_back(text: str, width: int) -> None:
    source = normalize(text) or "x"
    previous = -1
    for line, offset in wrap_offsets(source, width):
        assert len(line) <= width
        assert offset > previous
        assert source[offset : offset + len(line)] == line
        previous = offset


@given(
    st.lists(st.tuples(st.integers(1, 10**6), st.integers(0, 2**40)), max_size=20),
    st.integers(0, 5 * 10**6),
)
def test_evictions_take_the_oldest_prefix_until_under_budget(
    entries: list[tuple[int, int]], limit: int
) -> None:
    files = tuple(
        CacheFile(Path(f"{index}.wav"), size, float(mtime))
        for index, (size, mtime) in enumerate(entries)
    )
    evicted = evictions(files, float(limit))
    ordered = sorted(files, key=attrgetter("mtime"))
    evicted_count = len(evicted)
    assert evicted == tuple(cache_file.path for cache_file in ordered[:evicted_count])
    total = sum(cache_file.size for cache_file in files)
    remaining = total - sum(cache_file.size for cache_file in ordered[:evicted_count])
    assert remaining <= limit
    if total <= limit:
        assert evicted_count == 0
    if evicted_count > 0:
        assert (
            total - sum(cache_file.size for cache_file in ordered[: evicted_count - 1])
            > limit
        )


@settings(max_examples=25)
@given(
    st.binary(min_size=1, max_size=64),
    st.binary(min_size=1, max_size=64),
    st.lists(st.integers(1, 50), min_size=1, max_size=30),
)
def test_stream_chunks_concatenate_to_body_plus_gap_at_any_request_sizes(
    first: bytes, second: bytes, wants: list[int]
) -> None:
    gap = 7
    state = stream_play(StreamState(), 0, Path("a"), first)
    state = stream_prime(state, 1, Path("b"), second)
    collected: list[bytes] = []
    events: list[EngineEvent] = []
    while True:
        chunk, state, new_events = stream_next_chunk(
            state, wants[len(collected) % len(wants)], gap
        )
        events.extend(new_events)
        if chunk is None:
            break
        collected.append(chunk)
    assert b"".join(collected) == first + bytes(gap) + second
    assert events == [
        StreamStarted(0),
        StreamFinished(0, True),
        StreamChained(1),
        StreamStarted(1),
        StreamFinished(1, False),
    ]


@settings(max_examples=25)
@given(
    st.text(max_size=60),
    st.lists(st.text(alphabet="abcXYZ=", max_size=10), max_size=3),
)
def test_cache_key_is_deterministic_and_field_sensitive(
    text: str, options: list[str]
) -> None:
    data_format = "LEI16@22050"
    material = (*options, data_format)
    key = cache_key(material, text)
    assert cache_key(material, text) == key
    assert cache_key(material, text + "x") != key
    assert cache_key((*options, "rate=180", data_format), text) != key
    assert cache_key((*options, "LEI16@999"), text) != key
