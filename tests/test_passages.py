from __future__ import annotations

import pytest

from bicardinal.services.chunking import count_tokens
from bicardinal.services.passages import split_passages

SENTENCE = "The cook stirs the pot slowly until the sauce is thick and smooth. "


def _squeezed(text):
    return "".join(text.split())


def _check(segments, passages, max_size):
    """What must hold for any text: nothing lost, added or moved, every
    place right, and no passage too long."""
    assert _squeezed("".join(p.text for p in passages)) == _squeezed("".join(segments))
    for p in passages:
        (a, i), (b, j) = p.start, p.end
        if a == b:
            assert segments[a][i:j] == p.text
        else:
            assert "\n".join([segments[a][i:], *segments[a + 1 : b], segments[b][:j]]) == p.text
        assert count_tokens(p.text) <= max_size * 1.05  # sizes of parts are summed


@pytest.mark.parametrize(
    "segments",
    [
        [SENTENCE * 100],
        [SENTENCE * 30, "", SENTENCE * 3, "   \n\n", SENTENCE * 40],
        ["word " * 3000],
        ["x" * 20000],
        ["\n".join(["salt", "pepper", "thyme"] * 400)],
        ["| a | b |\n| --- | --- |\n" + "| one | two |\n" * 500],
        ["يوضع الدقيق في وعاء كبير ثم يضاف إليه الماء والملح بالتدريج، " * 200],
        ["これは料理の本です。塩を少し入れます。" * 200],
        ["這是一段沒有標點的文字" * 300],
        ["# A\n# B\n# C\n" * 100],
        ["\r\n".join([SENTENCE] * 50)],
    ],
)
def test_holds_for_any_text(segments):
    passages = split_passages(segments, max_size=128)
    assert len(passages) > 1
    _check(segments, passages, 128)


def test_nothing_gives_nothing():
    assert split_passages([], max_size=128) == []
    assert split_passages(["", " \n "], max_size=128) == []


def test_short_text_is_one_passage():
    (only,) = split_passages(["Just a line."], max_size=128)
    assert (only.text, only.start, only.end, only.headings) == ("Just a line.", (0, 0), (0, 12), [])


@pytest.mark.parametrize("sizes", [(0, None), (10, 11), (10, 0)])
def test_refuses_impossible_sizes(sizes):
    with pytest.raises(ValueError):
        split_passages(["x"], max_size=sizes[0], target_size=sizes[1])


def test_cuts_at_headings_and_says_what_a_passage_is_under():
    text = "# Sauces\n\n" + "\n\n".join(f"## Sauce {i}\n\n{SENTENCE * 5}" for i in range(6))
    passages = split_passages([text], max_size=128)
    assert len(passages) == 6
    assert passages[0].text.startswith("# Sauces\n\n## Sauce 0")
    assert [p.headings for p in passages] == [["Sauces", f"Sauce {i}"] for i in range(6)]


def test_small_sections_are_joined_and_never_parted_from_their_heading():
    text = "\n\n".join(f"# Sauce {i}\n\nAdd butter and salt." for i in range(40))
    passages = split_passages([text], max_size=128)
    assert len(passages) < 15
    assert all(p.text.startswith("# Sauce") and p.text.endswith("salt.") for p in passages)


def test_a_sentence_runs_on_over_a_page():
    pages = [SENTENCE * 4 + "The flour is then", "mixed with cold water. " + SENTENCE * 4]
    passages = split_passages(pages, max_size=110)
    assert len(passages) == 2
    assert any("then\nmixed with cold water." in p.text for p in passages)


def test_a_line_that_ends_with_the_page_width_is_not_a_paragraph():
    wrapped = (SENTENCE * 20).strip().split()
    lines = "\n".join(" ".join(wrapped[i : i + 7]) for i in range(0, len(wrapped), 7))
    for p in split_passages([lines], max_size=128):
        assert p.text.endswith(".")


def test_an_unmarked_title_is_noticed_and_a_reference_is_not():
    body = (SENTENCE * 5).strip()
    titled = split_passages([f"{body} (30)\nOn the making of bread\n{body}"], max_size=100)
    assert [p.headings for p in titled] == [[], ["On the making of bread"]]
    cited = split_passages([f"{body}\n(Smith 3 : 426)\n{body}"], max_size=100)
    assert all(p.headings == [] for p in cited)


def test_a_guessed_title_does_not_last_and_a_marked_one_does():
    body = SENTENCE * 60
    guessed = split_passages([f"On bread\n{body}"], max_size=128)
    marked = split_passages([f"# On bread\n{body}"], max_size=128)
    assert guessed[0].headings == ["On bread"] and guessed[-1].headings == []
    assert marked[-1].headings == ["On bread"]


def test_a_table_cut_in_two_keeps_its_column_names():
    rows = "".join(f"| Food {i} | {i} days |\n" for i in range(60))
    text = f"# Storage\n\n| Food | Keeps |\n| --- | --- |\n{rows}\nAfter the table. {SENTENCE * 8}"
    passages = split_passages([text], max_size=128)
    assert passages[0].table_header is None or passages[0].text.startswith("# Storage")
    inside = [p for p in passages if p.text.startswith("| Food ")]
    assert inside and all(p.table_header == "| Food | Keeps |" for p in inside)
    assert passages[-1].table_header is None


def test_a_title_in_two_headings_is_kept_whole():
    text = f"# Old\n\n{SENTENCE * 6}\n\n# Almond Soup\n\n# Soupe aux amandes\n\n{SENTENCE * 6}\n\n# Next\n\n{SENTENCE * 6}"
    headings = [p.headings for p in split_passages([text], max_size=128)]
    assert headings == [["Old"], ["Almond Soup", "Soupe aux amandes"], ["Next"]]
