"""Initialism expansion in the German G2P front end.

Regression tests for the bug where consecutive uppercase letters ("TV",
"USB", ...) were lowercased and fed to the word-level G2P, producing
near-empty or garbled audio.
"""

from __future__ import annotations

import pytest

from dittli_tts.text import german_kitten as gk
from dittli_tts.text.initialisms import DE_LETTER_NAMES, expand_initialisms

_VOWELS = set("aeiouyɑɛɔœøʏʊɪəɐɜWIY")


def _vowels(phonemes: str) -> int:
    return sum(c in _VOWELS for c in phonemes)


def test_expand_leaves_normal_text_untouched():
    # Capitalised German nouns are single capitals (runs of 1).
    assert expand_initialisms("Die Serie") == "Die Serie"


def test_expand_spells_out_uppercase_runs():
    assert expand_initialisms("TV").split() == ["te", "vau"]
    assert expand_initialisms("TV-Serie").split() == ["te", "vau", "-Serie"]


@pytest.mark.parametrize("letter, name", sorted(DE_LETTER_NAMES.items()))
def test_every_letter_name_yields_a_vowel(letter: str, name: str):
    assert _vowels(gk.phonemize(name)) >= 1, f"{letter!r} -> {name!r}"


@pytest.mark.parametrize("acronym", ["TV", "USB", "ABC", "ARD"])
def test_acronyms_phonemise_with_vowels(acronym: str):
    assert _vowels(gk.phonemize(acronym)) >= 2, gk.phonemize(acronym)
