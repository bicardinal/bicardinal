"""One way to compare text, whatever its script: spellings that mean the same
word come out the same. Used on both sides of a comparison, never on what is
stored or shown."""

from __future__ import annotations

import re
import unicodedata

from brinicle import split_words

# What Unicode keeps apart but writers do not: Persian and Arabic forms of one
# letter. Alef and the hamza letters need no entry, since their marks are
# separated by decomposition and dropped with the other marks.
_LETTERS = {
    "ی": "ي", "ى": "ي", "ې": "ي", "ے": "ي",
    "ک": "ك", "ڪ": "ك",
    "ة": "ه", "ە": "ه", "ہ": "ه", "ھ": "ه",
    "ٱ": "ا",
    "ـ": "",  # a stretch between letters, not a letter
    "\u200c": " ",  # splits a word from its ending, which may also be spaced
    "_": " ",
}

# Arabic writes "the", and "and the", "with the" and so on, as part of the word.
ARTICLES = ("ال", "وال", "بال", "فال", "كال", "لل")
# Thai, Lao, Burmese, Khmer, Japanese and Chinese, written without spaces.
_RUN = r"\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff"
_RUNS = re.compile(rf"[{_RUN}]+|[^{_RUN}]+")
UNSPACED = re.compile(rf"[{_RUN}]")


def _is_optional_mark(ch: str) -> bool:
    """Accents, and Arabic and Hebrew vowel marks: often left out, and the
    word is the same. Marks that other scripts spell words with, such as
    Indic and Thai vowels and Japanese voicing, are kept."""
    kind = unicodedata.combining(ch)
    return 10 <= kind <= 36 or kind >= 200


class _Table(dict):
    """What each character becomes, worked out the first time it is met."""

    def __missing__(self, code: int) -> str:
        ch = chr(code)
        digit = unicodedata.digit(ch, None)
        if _is_optional_mark(ch) or unicodedata.category(ch) == "Cf":
            new = ""
        else:
            new = ch if digit is None else str(digit)
        self[code] = new
        return new


_TABLE = _Table(str.maketrans(_LETTERS))


def normalize(text: str) -> str:
    """``text`` without case, accents, vowel marks and letter variants."""
    if text.isascii():
        return text.lower().replace("_", " ")
    plain = unicodedata.normalize("NFKD", text).translate(_TABLE)
    return unicodedata.normalize("NFC", plain).casefold()


def words(text: str) -> list[str]:
    """The normalized words of ``text``, in order."""
    return split_words(normalize(text))


def without_article(word: str) -> str:
    for article in ARTICLES:
        if word.startswith(article) and len(word) - len(article) >= 3:
            return word[len(article):]
    return word


def keywords(text: str, *, query: bool = False) -> str:
    """``text`` as a keyword index takes it: its words, apart by spaces.
    Where a script has no spaces, each pair of neighbouring letters stands
    for a word, and a passage also has each letter, for a query of one."""
    out: list[str] = []
    for word in words(text):
        if not UNSPACED.search(word):
            out.append(without_article(word))
            continue
        for run in _RUNS.findall(word):
            if not UNSPACED.match(run):
                out.append(run)
                continue
            if len(run) == 1 or not query:
                out.extend(run)
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return " ".join(out)
