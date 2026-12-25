"""Deterministic text normalisation shared by the linker and the evals."""

import re
import threading
import unicodedata
from functools import lru_cache

import snowballstemmer

# A snowball stemmer keeps the word it is working on in the object, so one shared stemmer gives wrong
# stems, or an IndexError, when lines are scored from several threads (verify, the evals and the web
# server all do). One stemmer per thread.
_local = threading.local()

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "once": "1", "twice": "2", "single": "1", "couple": "2",
}  # fmt: skip

# Function words and conversational filler. Kept small on purpose: clinical words must survive.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "so",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "done",
        "have",
        "has",
        "had",
        "having",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "their",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "what",
        "which",
        "who",
        "whom",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "some",
        "no",
        "not",
        "nor",
        "than",
        "then",
        "too",
        "very",
        "just",
        "also",
        "only",
        "own",
        "same",
        "such",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "about",
        "into",
        "over",
        "under",
        "again",
        "further",
        "once",
        "up",
        "down",
        "out",
        "off",
        "per",
        "okay",
        "ok",
        "yeah",
        "yes",
        "um",
        "uh",
        "erm",
        "hmm",
        "mm",
        "right",
        "well",
        "like",
        "really",
        "actually",
        "basically",
        "so",
        "get",
        "got",
        "patient",
        "pt",
        "reports",
        "report",
        "reported",
        "states",
        "stated",
        "says",
        "said",
        "describes",
        "described",
        "mentions",
        "mentioned",
        "notes",
        "noted",
        "denies",
        "denied",
        "advised",
        "advise",
        "discussed",
        "discuss",
    ]
)

# Clinical shorthand in notes -> stems a patient or doctor would say aloud.
# Values are stems (the Snowball output) so they compare directly with tokens.
LEXICON: dict[str, tuple[str, ...]] = {
    "dysuria": ("pee", "urin", "burn", "sting", "wee", "hurt"),
    "diarrhoea": ("loo", "toilet", "stool", "poo", "runni", "diarrhea", "watery"),
    "diarrhea": ("loo", "toilet", "stool", "poo", "runni", "diarrhoea", "watery"),
    "pyrexia": ("fever", "temperatur", "hot"),
    "febril": ("fever", "temperatur", "hot"),
    "analgesia": ("painkil", "paracetamol", "ibuprofen"),
    "analges": ("painkil", "paracetamol", "ibuprofen"),
    "hx": ("histori",),
    "sx": ("symptom",),
    "abx": ("antibiot",),
    "sob": ("breath", "breathless"),
    "dyspnoea": ("breath", "breathless"),
    "dyspnea": ("breath", "breathless"),
    "emesi": ("vomit", "sick"),
    "nausea": ("sick", "queasi"),
    "pmh": ("histori", "condit"),
    "dh": ("medic", "tablet", "take"),
    "nkda": ("allerg",),
    "etoh": ("alcohol", "drink"),
    "lethargi": ("tire", "energi", "exhaust"),
    "fatigu": ("tire", "energi", "exhaust"),
    "cephalgia": ("headach", "head"),
    "abdomin": ("tummi", "stomach", "belli"),
    "abdo": ("tummi", "stomach", "belli", "abdomin"),
    "rhinorrhoea": ("runni", "nose"),
    "rhinorrhea": ("runni", "nose"),
    "pruritus": ("itch", "itchi"),
    "erythema": ("red",),
    "bd": ("twice",),
    "tds": ("three",),
    "qds": ("four",),
    "otc": ("counter", "pharmaci", "chemist"),
    "review": ("back", "call", "see", "follow"),
    "safeti": ("wors", "back", "call", "seek"),
}

_WORD_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")

# UK clinical duration shorthand: 3/7 = 3 days, 2/52 = 2 weeks, 6/12 = 6 months.
_DURATION_RE = re.compile(r"\b(\d{1,2})/(7|52|12)\b")
_DURATION_UNIT = {"7": "days", "52": "weeks", "12": "months"}


def normalise(text: str) -> str:
    """Lowercase, fold accents and curly quotes, collapse whitespace. Used for verbatim checks."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"')
    text = text.replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text.lower()).strip()


def expand_shorthand(text: str) -> str:
    return _DURATION_RE.sub(lambda m: f"{m.group(1)} {_DURATION_UNIT[m.group(2)]}", text)


@lru_cache(maxsize=65536)
def _stem(word: str) -> str:
    stemmer = getattr(_local, "stemmer", None)
    if stemmer is None:
        stemmer = _local.stemmer = snowballstemmer.stemmer("english")
    return stemmer.stemWord(word)


def words(text: str) -> list[str]:
    return _WORD_RE.findall(normalise(expand_shorthand(text)))


def _number_words(tokens: list[str]) -> list[str]:
    """Number words as digits, with spoken compounds joined: "thirty one" -> 31, "two hundred and fifty"
    -> 250, and spoken years "nineteen eighty two" -> 1982, "twenty twenty six" -> 2026. Only words
    join; digits the speech-to-text already wrote ("20 20") are left alone."""
    out: list[str] = []
    spoken: list[bool] = []  # out[i] came from number words
    i = 0
    while i < len(tokens):
        w = tokens[i]
        if w not in NUMBER_WORDS or w in ("once", "twice", "single", "couple"):
            out.append(NUMBER_WORDS.get(w, w))
            spoken.append(False)
            i += 1
            continue
        value, i = int(NUMBER_WORDS[w]), i + 1

        def peek(j: int) -> int | None:
            return int(NUMBER_WORDS[tokens[j]]) if j < len(tokens) and tokens[j] in NUMBER_WORDS else None

        if value < 10 and peek(i) == 100:  # two hundred (and) fifty
            value, i = value * 100, i + 1
            j = i + 1 if i < len(tokens) and tokens[i] == "and" else i
            tens = peek(j)
            if tens is not None and tens < 100:
                value, i = value + tens, j + 1
                unit = peek(i)
                if tens >= 20 and tens % 10 == 0 and unit is not None and unit < 10:
                    value, i = value + unit, i + 1
        elif value >= 20 and value % 10 == 0 and value < 100:  # thirty one
            unit = peek(i)
            if unit is not None and unit < 10:
                value, i = value + unit, i + 1
        if out and spoken[-1] and out[-1] in ("19", "20") and 10 <= value < 100:  # spoken year
            out[-1] += str(value)
            continue
        out.append(str(value))
        spoken.append(True)
    return out


def content_tokens(text: str) -> list[str]:
    """Stemmed content words with number words mapped to digits."""
    out = []
    for w in _number_words(words(text)):
        if w in STOPWORDS or (len(w) < 2 and not w.isdigit()):
            continue
        out.append(w if w[0].isdigit() else _stem(w))
    return out


def numbers(text: str) -> set[str]:
    """Every number in the text, digits or words, as canonical digit strings ('3', '0.5')."""
    found = set()
    for w in _number_words(words(text)):
        if w[0].isdigit():
            found.add(w.rstrip("0").rstrip(".") if "." in w else w)
    return found


def is_covered(token: str, source_tokens: set[str]) -> bool:
    """A note token is covered if the source has it, or a lay equivalent of it."""
    return token in source_tokens or any(lay in source_tokens for lay in LEXICON.get(token, ()))


def contains_verbatim(haystack: str, needle: str) -> bool:
    """True if needle appears in haystack after normalisation, ignoring punctuation differences."""

    def squash(s: str) -> str:
        return " ".join(words(s))

    n = squash(needle)
    return bool(n) and n in squash(haystack)


# Negation, NegEx-style (Chapman et al. 2001) with a phrase scope instead of a clause scope.
# Whisper often drops punctuation, so "no injury a little swelling" must not negate "swelling".
# A negator covers the next phrase: it reaches past function words to the first content word,
# runs over adjacent content words ("no back pain"), carries across "or"/"and"/"nor"
# ("no fever or chills"), and stops at any other function word or punctuation. Stopping early only
# turns a line amber (check this); running on too far could turn a wrong line green, so scope is tight.
NEGATORS = frozenset({"no", "not", "nil", "denies", "denied", "deny", "without", "never", "negative",
                      "none", "nor", "t", "nothing", "absent",
                      # ConText's historical triggers: "quit smoking" does not back "smokes"
                      "quit", "stopped", "former", "formerly", "ex"})  # fmt: skip
_CONJUNCTIONS = frozenset({"or", "and", "nor"})
MAX_NEGATED_WORDS = 6  # NegEx caps its scope at a few words; a symptom list rarely runs longer
UTTERANCE_SEP = "\n"  # joins transcript segments; an utterance boundary is a clause boundary
_SENTENCE_SPLIT = re.compile(r"(?<=[.;!?\n])")  # a question is a whole sentence ending in "?"
_CLAUSE_SPLIT = re.compile(r"(?<=[.,;!?\n])|\bbut\b|\bhowever\b")


def _negated_flags(clause: str) -> list[tuple[str, bool]]:
    """(content token, negated) for each content word of one clause, in order."""
    out: list[tuple[str, bool]] = []
    scope = 0  # content words the current negation may still cover
    reached = False  # the scope has reached its first content word
    for w in words(clause):
        if w in NEGATORS:
            scope, reached = MAX_NEGATED_WORDS, False
            continue
        toks = content_tokens(w)
        if not toks:
            if reached and w not in _CONJUNCTIONS:
                scope = 0
            continue
        out.extend((tok, scope > 0) for tok in toks)
        if scope:
            scope -= 1
            reached = True
    return out


def polarity(text: str, skip_questions: bool = False) -> dict[str, set[bool]]:
    """Map each content token to the polarities it appears with (True = negated).

    Questions ("Any fever?") assert nothing, so evidence can skip them.
    A bare answer ("Any nausea? No, not at all.") also negates the clause before it, as ConText's
    backward triggers do. It adds the negated reading without removing the other, so a token asked
    about and denied is ambiguous rather than present.
    """
    out: dict[str, set[bool]] = {}
    previous: list[str] = []  # content tokens of the last sentence that had any
    for sentence in _SENTENCE_SPLIT.split(expand_shorthand(text)):
        if not sentence.strip():
            continue
        clauses = [c for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]
        if not clauses:  # e.g. a lone "but"
            continue
        flags = [f for clause in clauses for f in _negated_flags(clause)]
        # "No." / "No, not that I've noticed": the opening clause is only a negator
        if any(w in NEGATORS for w in words(clauses[0])) and not _negated_flags(clauses[0]):
            for tok in previous:
                out.setdefault(tok, set()).add(True)
        if not flags:
            continue
        previous = [tok for tok, _ in flags]
        if skip_questions and sentence.strip().endswith("?"):
            continue
        for tok, negated in flags:
            out.setdefault(tok, set()).add(negated)
    return out


def negation_conflicts(sentence: str, source: str) -> list[str]:
    """Tokens the sentence asserts with one polarity while the source only states the other."""
    sent = polarity(sentence)
    src = polarity(source, skip_questions=True)
    conflicts = []
    for tok, pols in sent.items():
        if len(pols) != 1 or tok not in src:
            continue
        (p,) = pols
        if src[tok] == {not p}:
            conflicts.append(tok)
    return sorted(conflicts)


def drop_questions(text: str) -> str:
    """Remove question clauses: "Any fever?" is not evidence that there was a fever."""
    return " ".join(c for c in _CLAUSE_SPLIT.split(text) if c and c.strip() and not c.strip().endswith("?"))
