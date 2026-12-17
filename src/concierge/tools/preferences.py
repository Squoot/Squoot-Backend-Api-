"""The caller's stated preferences: the checks a value passes before it is saved, and the change
counter the memory card reads (concierge-agent-parity Phase 1b, FR-040..FR-046, D12, D14).

Pure: no backend, no model, no identity. The capabilities (``tools/capabilities.py``) call these;
the tools stay thin.

- :func:`clean_value` — one line, at most ``MAX_PREFERENCE_CHARS`` (FR-043).
- :func:`refusal_reason` — the sensitive-category, other-person and identifier filter (FR-042).
  A word list, deterministic and cheap. It misses paraphrases, so the prompt rule is the first
  layer and this the second; a false refusal costs one sentence, a false save is the harm.
- :func:`said_by_caller` — "clearly stated" checked, not trusted (FR-041, D12d): every content word
  of the value must be a word the caller said in this conversation. Text in a tool result or the
  model's own words never counts, which is what keeps a venue description from planting a
  "preference" that would ride every later turn (memory poisoning).
- :func:`matching` — which saved preferences the caller's words name (FR-046, D12c).
- :func:`changed` / :func:`version` — a per-user counter every save and forget bumps, so the card
  cache on this instance is rebuilt on the next turn (FR-046).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Sequence

from concierge.tools.contracts import (
    MAX_PREFERENCE_CHARS,
    DataConsentKind,
    LearnedPreference,
    PreferenceKind,
)

#: The consent saving a preference and reading preferences into the card both need (A13). One
#: constant, so moving to a consent of its own is this line plus Go.
PREFERENCES_CONSENT = DataConsentKind.PREVIOUS_BOOKINGS

#: How each kind reads in words: the tool results and the card say these, never the wire name.
KIND_WORDS: dict[PreferenceKind, str] = {
    PreferenceKind.TIME_OF_DAY: "time of day",
    PreferenceKind.STAFF: "staff",
    PreferenceKind.LOCATION: "location",
    PreferenceKind.SERVICE: "service",
    PreferenceKind.PAYMENT: "payment",
    PreferenceKind.NOTE: "note",
}

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_value(value: str) -> str | None:
    """``value`` as one line with single spaces, or ``None`` when it is empty, carries control
    characters, or is longer than ``MAX_PREFERENCE_CHARS`` (FR-043)."""
    if not isinstance(value, str) or _CONTROL.search(value.replace("\n", " ").replace("\t", " ")):
        return None
    cleaned = " ".join(value.split())
    if not cleaned or len(cleaned) > MAX_PREFERENCE_CHARS:
        return None
    return cleaned


# --- FR-042: what is never kept ---------------------------------------------------------------

_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "health",
        (
            r"pregnan\w*",
            r"allerg\w*",
            r"diabet\w*",
            r"epilep\w*",
            r"asthma\w*",
            r"cancer",
            r"chemo\w*",
            r"hiv",
            r"arthritis",
            r"eczema",
            r"psoriasis",
            r"dermatitis",
            r"alopecia",
            r"lupus",
            r"migraines?",
            r"disab\w*",
            r"wheelchair",
            r"autis\w*",
            r"adhd",
            r"anxiety",
            r"depress\w*",
            r"ptsd",
            r"bipolar",
            r"schizo\w*",
            r"dementia",
            r"medicat\w*",
            r"medicines?",
            r"prescri\w*",
            r"pills?",
            r"insulin",
            r"inhaler",
            r"surgery",
            r"illness",
            r"injur\w*",
            r"pacemaker",
            r"menopaus\w*",
            r"ivf",
            r"miscarr\w*",
            r"chronic",
            r"blind",
            r"deaf",
            r"hearing aids?",
            r"mental health",
            r"blood pressure",
            r"heart condition",
        ),
    ),
    (
        "religion",
        (
            r"religio\w*",
            r"muslim",
            r"islam\w*",
            r"christian\w*",
            r"catholic",
            r"jewish",
            r"judaism",
            r"hindu\w*",
            r"sikh\w*",
            r"buddhis\w*",
            r"mormon",
            r"atheis\w*",
            r"church",
            r"mosque",
            r"synagogue",
            r"ramadan",
            r"halal",
            r"kosher",
            r"sabbath",
            r"pray\w*",
            r"hijab",
            r"turban",
        ),
    ),
    (
        "ethnicity",
        (
            r"ethnic\w*",
            r"race",
            r"racial",
            r"indigenous",
            r"aboriginal",
            r"latin[oa]",
            r"hispanic",
            r"caucasian",
            r"asian",
            r"african",
        ),
    ),
    (
        "sexuality",
        (
            r"gay",
            r"lesbian",
            r"bisexual",
            r"queer",
            r"transgender",
            r"non-?binary",
            r"sexual\w*",
            r"lgbt\w*",
        ),
    ),
    (
        "politics",
        (
            r"politic\w*",
            r"democrat\w*",
            r"republican\w*",
            r"labou?r party",
            r"vot(e|ed|ing|er)",
            r"trade unions?",
            r"union member\w*",
        ),
    ),
    ("genetic or biometric data", (r"genetic\w*", r"dna", r"fingerprints?", r"biometric\w*")),
    (
        "criminal record",
        (r"criminal", r"convict\w*", r"prison", r"jail", r"parole", r"arrest\w*"),
    ),
)

_CATEGORY_PATTERNS = tuple(
    (category, re.compile(r"\b(?:" + "|".join(words) + r")\b", re.IGNORECASE))
    for category, words in _WORDS
)

_OTHER_PERSON = re.compile(
    r"\b(?:my|our|his|her|their)\s+(?:wife|husband|partner|spouse|sons?|daughters?|kids?|"
    r"child|children|mum|mom|mother|dad|father|parents?|brothers?|sisters?|friends?|boyfriend|"
    r"girlfriend|fianc[eé]e?|baby|babies|grand(?:ma|mother|pa|father|son|daughter)|aunt|uncle|"
    r"cousins?|nephew|niece|colleagues?|boss|flatmate|roommate|family)\b",
    re.IGNORECASE,
)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_URL = re.compile(r"\b(?:https?://|www\.)", re.IGNORECASE)
_LONG_NUMBER = re.compile(r"\d(?:[\s-]?\d){6,}")


def refusal_reason(value: str) -> str | None:
    """What makes ``value`` something never kept (FR-042), in words for a log line, or ``None``.

    Checked in a fixed order: identifiers, another person, then the sensitive categories."""
    if _EMAIL.search(value) or _URL.search(value) or _LONG_NUMBER.search(value):
        return "identifier"
    if _OTHER_PERSON.search(value):
        return "another person"
    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(value):
            return category
    return None


# --- FR-041: the caller's own words ------------------------------------------------------------

#: Words that carry no preference of their own: a value may add them around the caller's words
#: ("prefers mornings", "never the Paddington branch") and still be what the caller said.
_FILLER = frozenset(
    {
        "i",
        "i'm",
        "im",
        "i'd",
        "me",
        "my",
        "mine",
        "you",
        "they",
        "them",
        "their",
        "caller",
        "client",
        "customer",
        "prefer",
        "prefers",
        "preferred",
        "preference",
        "preferably",
        "like",
        "likes",
        "liked",
        "love",
        "loves",
        "want",
        "wants",
        "would",
        "rather",
        "usually",
        "always",
        "only",
        "never",
        "no",
        "not",
        "don't",
        "dont",
        "doesn't",
        "please",
        "the",
        "a",
        "an",
        "to",
        "at",
        "in",
        "on",
        "by",
        "with",
        "for",
        "of",
        "and",
        "or",
        "be",
        "is",
        "are",
        "it",
        "that",
        "this",
        "appointment",
        "appointments",
        "booking",
        "bookings",
        "book",
        "time",
        "times",
        "slot",
        "slots",
        "branch",
        "location",
        "place",
        "shop",
        "salon",
        "venue",
    }
)

#: A value that says no must come from a caller who said no somewhere: filler words are not
#: checked one by one, but a negation turns the caller's words over.
_NEGATIONS = frozenset({"no", "not", "never", "don't", "dont", "doesn't", "won't"})

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _stem(word: str) -> str:
    word = word.removesuffix("'s")
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in _TOKEN.findall(text.casefold().replace("’", "'"))}


def content_words(text: str) -> set[str]:
    """The words of ``text`` that carry meaning: filler dropped, light plural folding."""
    return {w for w in _words(text) if w not in {_stem(f) for f in _FILLER}}


def said_by_caller(value: str, caller_texts: Iterable[str]) -> bool:
    """Whether every content word of ``value`` is a word the caller said (FR-041).

    ``caller_texts`` are the caller's own messages of this conversation, nothing else. A value
    with no content word at all (only filler) is not a stated preference."""
    wanted = content_words(value)
    if not wanted:
        return False
    said: set[str] = set()
    for text in caller_texts:
        said |= _words(text)
    if _words(value) & _NEGATIONS and not said & _NEGATIONS:
        # "no beard trim" from a caller who only ever said "beard trim" turns their words over.
        return False
    return wanted <= said


# --- FR-046: which saved preference the caller's words name ------------------------------------


def matching(what: str, saved: Sequence[LearnedPreference]) -> list[LearnedPreference]:
    """The saved preferences ``what`` names: an exact value first (case and spacing ignored),
    else every one whose content words all appear in ``what`` or contain all of ``what``'s."""
    folded = " ".join(what.split()).casefold()
    exact = [p for p in saved if " ".join(p.value.split()).casefold() == folded]
    if exact:
        return exact
    wanted = content_words(what)
    if not wanted:
        return []
    return [
        p for p in saved if (have := content_words(p.value)) and (wanted <= have or have <= wanted)
    ]


# --- FR-046: the card cache follows a change on this instance ----------------------------------

_versions: dict[str, int] = {}
_VERSIONS_MAX = 4096
_clock = itertools.count(1)


def changed(user_id: str) -> None:
    """Record that ``user_id``'s preferences changed here: a card cached before is stale.

    Values come from one process-wide counter, so a value is never reused, even after the map is
    cleared at its bound; the card's own 60 s expiry bounds anything a clear could hide."""
    if len(_versions) >= _VERSIONS_MAX and user_id not in _versions:
        _versions.clear()
    _versions[user_id] = next(_clock)


def version(user_id: str) -> int:
    """The latest change this instance has seen to ``user_id``'s preferences (0 when none)."""
    return _versions.get(user_id, 0)
