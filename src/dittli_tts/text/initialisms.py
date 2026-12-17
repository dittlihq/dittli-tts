"""Initialism expansion for the German G2P front end.

A run of two or more uppercase letters that german_kitten did not lowercase
(TV, ARD, ISBN) is spoken letter by letter. It runs before the text is
lowercased: each run becomes the space-separated German letter names, which
the G2P then reads as words. `packages/tts-de/src/norm_de.js` mirrors this.
"""

from __future__ import annotations

import re

# Letter-name spellings chosen so the German G2P pronounces each one as the
# spoken name of the letter (verified to yield vowel-bearing phoneme strings).
DE_LETTER_NAMES = {
    "A": "a",
    "B": "be",
    "C": "ze",
    "D": "de",
    "E": "e",
    "F": "ef",
    "G": "ge",
    "H": "ha",
    "I": "i",
    "J": "jot",
    "K": "ka",
    "L": "el",
    "M": "em",
    "N": "en",
    "O": "o",
    "P": "pe",
    "Q": "ku",
    "R": "er",
    "S": "es",
    "T": "te",
    "U": "u",
    "V": "vau",
    "W": "we",
    "X": "iks",
    "Y": "ypsilon",
    "Z": "zet",
    "Ä": "ä",
    "Ö": "ö",
    "Ü": "ü",
}

# A single capital (sentence start, German noun) is left alone.
_RUN_RE = re.compile(r"[A-ZÄÖÜ]{2,}")


def expand_initialisms(text: str) -> str:
    """Replace runs of >=2 uppercase letters with their German letter names."""

    def _replace(match: re.Match[str]) -> str:
        spelled = " ".join(DE_LETTER_NAMES.get(ch, ch) for ch in match.group())
        return f" {spelled} "

    return _RUN_RE.sub(_replace, text)
