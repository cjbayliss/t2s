from functools import reduce
from typing import Final

from hypothesis import given, settings
from hypothesis import strategies as st

from t2s.pure import (
    pack_sentences,
    split_long_paragraph,
    split_paragraphs,
    split_sentences,
)

SENTENCES: Final = st.lists(
    st.text(alphabet="ab ck.,", min_size=1, max_size=12), max_size=20
)


def reference_pack(
    sentences: tuple[str, ...], maximum_characters: int
) -> tuple[str, ...]:
    def pack(packed: tuple[str, ...], sentence: str) -> tuple[str, ...]:
        if not packed:
            return (sentence,)
        current = packed[-1]
        if len(current) + 1 + len(sentence) > maximum_characters:
            return (*packed, sentence)
        return (*packed[:-1], f"{current} {sentence}")

    return reduce(pack, sentences, ())


@settings(max_examples=50)
@given(SENTENCES, st.integers(0, 40))
def test_pack_sentences_matches_reference(
    sentences: list[str], maximum_characters: int
) -> None:
    packed = tuple(sentences)
    assert pack_sentences(packed, maximum_characters) == reference_pack(
        packed, maximum_characters
    )


@settings(max_examples=50)
@given(SENTENCES, st.integers(1, 40))
def test_pack_sentences_preserves_join_and_limit(
    sentences: list[str], maximum_characters: int
) -> None:
    packed = pack_sentences(tuple(sentences), maximum_characters)
    assert " ".join(packed) == " ".join(sentences)
    inputs = set(sentences)
    for group in packed:
        assert len(group) <= maximum_characters or group in inputs


def test_split_long_with_nonpositive_limit_keeps_text_whole() -> None:
    assert split_long_paragraph("One. Two.", 0) == ("One. Two.",)
    assert split_long_paragraph("One. Two.", -5) == ("One. Two.",)


def test_split_on_blank_lines() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\n\n\nThird paragraph."
    assert split_paragraphs(text) == (
        "First paragraph.",
        "Second paragraph.",
        "Third paragraph.",
    )


def test_blank_lines_with_spaces_and_crlf() -> None:
    text = "One.\r\n   \r\nTwo.\r\n\r\n\t\nThree."
    assert split_paragraphs(text) == ("One.", "Two.", "Three.")


def test_split_on_single_newlines() -> None:
    text = "First paragraph.\nSecond paragraph.\nThird paragraph."
    assert split_paragraphs(text) == (
        "First paragraph.",
        "Second paragraph.",
        "Third paragraph.",
    )


def test_internal_whitespace_collapsed() -> None:
    text = "Second\ttabbed  paragraph."
    assert split_paragraphs(text) == ("Second tabbed paragraph.",)


def test_empty_paragraphs_dropped() -> None:
    assert split_paragraphs("\n\n\nOnly one.\n\n   \n") == ("Only one.",)
    assert split_paragraphs("") == ()


def test_ellipsis_only_paragraphs_become_spoken_ellipsis() -> None:
    assert split_paragraphs("One.\n\n...\n\nTwo.") == ("One.", "-", "Two.")
    assert split_paragraphs("One.\n\n…\n\nTwo.") == ("One.", "-", "Two.")
    assert split_paragraphs("One.\n\n......\n\nTwo.") == ("One.", "-", "Two.")
    assert split_paragraphs("One.\n\n... ...\n\nTwo.") == (
        "One.",
        "-",
        "Two.",
    )
    assert split_paragraphs("…\n\n. . .") == ("-", ". . .")


def test_ellipsis_inside_paragraphs_is_kept() -> None:
    assert split_paragraphs("Wait for it... then go.") == ("Wait for it... then go.",)
    assert split_paragraphs("He said… nothing.\n\n......") == (
        "He said… nothing.",
        "-",
    )


def test_no_split_long_by_default() -> None:
    text = "Aaa bbb. " * 100
    assert split_paragraphs(text) == (text.strip(),)


def test_split_long_breaks_at_sentences() -> None:
    paragraph = (
        "One two three four five six. "
        "Seven eight nine ten eleven twelve. "
        "Thirteen fourteen fifteen. "
    )
    paragraphs = split_paragraphs(paragraph, maximum_characters=40)
    assert len(paragraphs) == 3
    assert all(len(paragraph) <= 40 for paragraph in paragraphs)
    assert " ".join(paragraphs) == paragraph.strip()
    assert split_paragraphs(paragraph, maximum_characters=40) == paragraphs


def test_split_long_keeps_short_paragraph_whole() -> None:
    paragraph = "Short. Also short."
    assert split_paragraphs(paragraph, maximum_characters=100) == (paragraph,)


def test_split_long_overlong_sentence_stays_whole() -> None:
    paragraph = "Word " * 100 + "end."
    paragraphs = split_paragraphs(paragraph, maximum_characters=50)
    assert paragraphs == (paragraph.strip(),)


def test_numbering_matches_paragraph_list() -> None:
    text = "A.\n\nB.\n\nC.\n\nD."
    paragraphs = split_paragraphs(text)
    assert len(paragraphs) == 4
    assert paragraphs[2] == "C."


def test_pack_sentences_greedy_and_pure() -> None:
    sentences = ("One two.", "Three four.", "Five.")
    packed = pack_sentences(sentences, maximum_characters=24)
    assert packed == ("One two. Three four.", "Five.")
    assert " ".join(packed) == " ".join(sentences)


def test_split_sentences_drops_ends() -> None:
    assert split_sentences("One two. Three! Four?") == ("One two.", "Three!", "Four?")
