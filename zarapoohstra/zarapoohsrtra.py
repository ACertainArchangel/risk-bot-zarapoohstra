"""
Word-level trigram babbler over a blend of public-domain books.

Each flag of generate_message() switches one book on. The model is P(w3 | w1, w2), estimated from the
chosen books with each book's counts scaled by 1/its length, so a short book (Pooh) carries as much weight as
a long one (Zarathustra) and the sentences mix where the books share word pairs.
"""

import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOKS = ("alice", "bible", "pooh", "prince", "war", "zarathustra")

START = "<s>"
ENDS = {".", "!", "?"}
TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.!?,;:]")
MIN_WORDS, MAX_TOKENS, TRIES = 6, 40, 50


# ---- cleaning ----

GUTENBERG_END = "*** END OF THE PROJECT GUTENBERG EBOOK"
BODY = { # book: (opening words of the text proper, marker just past its last line)
    "alice": ("Alice was beginning to get very tired", "THE END"),
    "bible": ("1:1 In the beginning God created", GUTENBERG_END),
    "pooh": ("Here is Edward Bear, coming downstairs", "Printed in Canada"),
    "prince": ("All states, all powers, that have held", "DESCRIPTION OF THE METHODS ADOPTED"), # Not the appended essays
    "war": ("1. Sun Tzŭ said: The art of war is of vital", GUTENBERG_END),
    "zarathustra": ("WHEN Zarathustra was thirty years old", "\nTHE END\n"),
}
# Zarathustra (a Feedbooks edition) interleaves section headers and contents lists with the speeches
ZARATHUSTRA_JUNK = re.compile(r"^(\d+\.\s|Prologue \(\d+\)|Part \d+, \(\d+\)|\w+ Part$|Return to First Page)")


def body(book, text):
    """The text proper: no front matter, contents, licence or appendices."""
    first, last = BODY[book]
    i = text.index(first)
    j = text.find(last, i)
    text = text[i:j if j >= 0 else None].replace("\f", "") # Form feeds start each page of the Feedbooks text
    if book == "zarathustra":
        text = "\n".join(line for line in text.splitlines() if not ZARATHUSTRA_JUNK.match(line))
    return text


def clean(book, text):
    """Book body only, as plain prose: no headings, illustration tags, italics marks or quote marks."""
    text = body(book, text).replace("’", "'").replace("‘", "'")
    text = re.sub(r"\[[^\]]*\]", " ", text) # [Illustration], [Footnote ...]
    lines = (line for line in text.splitlines() if re.search(r"[a-z]", line)) # Drops headings, numerals, blanks
    return " ".join(lines).replace("_", "")


# ---- model ----

def sentences(text):
    """Token lists, each ending in . ! or ?"""
    out, cur = [], []
    for tok in TOKEN.findall(text):
        if tok in ",;:" and not cur:
            continue
        cur.append(tok)
        if tok in ENDS:
            out.append(cur)
            cur = []
    return out


@lru_cache(maxsize=None)
def book_counts(book):
    """{(w1, w2): {w3: share}} for one book, normalised so all its shares sum to 1."""
    counts = defaultdict(lambda: defaultdict(float))
    total = 0
    for sent in sentences(clean(book, (HERE / f"{book}.txt").read_text(encoding="utf-8"))):
        a, b = START, START
        for tok in sent:
            counts[(a, b)][tok] += 1
            a, b = b, tok
            total += 1
    return {ctx: {w: n / total for w, n in nxt.items()} for ctx, nxt in counts.items()}


@lru_cache(maxsize=None)
def model(books):
    """{(w1, w2): (next words, weights)} over the given books, each book weighted equally."""
    merged = defaultdict(lambda: defaultdict(float))
    for book in books:
        for ctx, nxt in book_counts(book).items():
            for w, share in nxt.items():
                merged[ctx][w] += share
    return {ctx: (list(nxt), list(nxt.values())) for ctx, nxt in merged.items()}


# ---- override ----

OVERRIDE = re.compile(rb'\{m"([^"\r\n]*)"\}')


def take_override():
    """
    The first {m"..."} token in this folder's non-.py files, cut out of its file, or None.

    A token alone on its line takes the whole line (and its line break) with it, so the file is byte-for-byte
    what it was before the line went in; a token inside a line takes only itself.
    """
    for path in sorted(HERE.iterdir()):
        if not path.is_file() or path.suffix in (".py", ".pyc"):
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        m = OVERRIDE.search(data)
        if not m:
            continue
        start, end = m.span()
        line_start = data.rfind(b"\n", 0, start) + 1
        k = data.find(b"\n", end)
        line_end = k + 1 if k >= 0 else len(data)  # Past the \n (or \r\n), so the break goes too
        if not data[line_start:start].strip() and not data[end:line_end].strip():
            start, end = line_start, line_end
        path.write_bytes(data[:start] + data[end:])
        return m.group(1).decode("utf-8", "replace")
    return None


# ---- generation ----

def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r" ([.!?,;:])", r"\1", text)
    return text[0].upper() + text[1:]


def babble(table, rng=random):
    """One sentence: a walk from (START, START) to an end mark, or None if it runs past MAX_TOKENS."""
    a, b, out = START, START, []
    while len(out) < MAX_TOKENS:
        words, weights = table[(a, b)]
        tok = rng.choices(words, weights)[0]
        out.append(tok)
        if tok in ENDS:
            return out
        a, b = b, tok
    return None


def generate_message(alice=False, bible=False, pooh=True, prince=False, war=False, zarathustra=True, override=True):
    if override and (msg := take_override()) is not None:
        return msg
    flags = dict(alice=alice, bible=bible, pooh=pooh, prince=prince, war=war, zarathustra=zarathustra)
    books = tuple(book for book in BOOKS if flags[book])
    if not books:
        raise ValueError("generate_message needs at least one book switched on")
    table = model(books)
    for _ in range(TRIES):
        sent = babble(table)
        if sent and sum(tok[0].isalpha() for tok in sent) >= MIN_WORDS:
            return detokenize(sent)
    return detokenize(sent or ["..."])


if __name__ == "__main__":
    for _ in range(10):
        print(generate_message())
