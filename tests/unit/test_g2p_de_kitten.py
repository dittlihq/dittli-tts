"""Rule behaviour of the Kitten German G2P (dittli_tts.text.german_kitten)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dittli_tts.text import german_kitten as gk


@pytest.mark.parametrize(
    "word, phonemes",
    [
        ("Morgen", "mˈɔɾɡən"),  # coda r, unstressed -en
        ("Bäcker", "bˈɛkɜ"),  # final -er
        ("verkauft", "fɛɾkˈWft"),  # unstressed prefix, diphthong
        ("Straße", "ʃtɾˈɑːsə"),  # st- onset, long vowel before ß
        ("fahren", "fˈɑːrən"),  # silent h lengthens, r between vowels
        ("gesperrt", "ɡəʃpˈɛɾt"),  # ge- prefix, sp- onset after it
        ("Brötchen", "bɾˈøːtçən"),  # diminutive keeps the stem's long vowel
        ("Tasse", "tˈasə"),  # doubled consonant: short vowel, voiceless s
        ("Hamburg", "hˈambʊɐk"),  # short u + r, final devoicing
        ("trägt", "tɾˈɛːkt"),  # inflected long stem
        ("lustig", "lˈʊstɪç"),  # -ig
        ("Fußballspiel", "fˈuːsbalʃpˌiːl"),  # compound head: ʃp onset, secondary stress
        ("Wanderung", "vˈandərʊŋ"),  # -er before a vowel suffix
        ("Regierung", "reːɡˈiːrʊŋ"),  # stressed -ier stem
        ("funktioniert", "fʊŋkʦjoːnˈiːɾt"),  # -tion-, -iert stress
        ("zweitausendvierundzwanzig", "ʦvˈI tˈWzənt fˈiːɾ ʊntʦvˈanʦɪç"),
    ],
)
def test_word_phonemes(word: str, phonemes: str) -> None:
    assert gk.word_phonemes(word) == phonemes


def test_sentence_punctuation_and_function_words() -> None:
    assert gk.phonemize("Guten Morgen, wie geht es dir?") == "ɡˈuːtən mˈɔɾɡən, viː ɡˈeːt ɛs diːɾ?"


def test_normalization_symbols() -> None:
    ps = gk.phonemize("12,5 % und 1.299 €")
    assert ps == "ʦvˈœlf kˈɔmɑː fˈʏnf pɾoːʦˈɛnt ʊnt ˈIn tˈWzənt ʦvˈI hˈʊndɜt nˈɔøn ʊntnˈɔønʦɪç ˈɔøroː"


def test_output_is_in_kitten_vocab() -> None:
    meta = Path(__file__).resolve().parents[2] / "packages" / "tts-de" / "assets" / "de" / "metadata.json"
    if not meta.exists():
        pytest.skip(f"missing {meta}")
    allowed = set(json.loads(meta.read_text(encoding="utf-8"))["vocab"])
    for text in ["Die Kinder spielen im Garten Fußball.", "Das Orchester spielt eine Sinfonie."]:
        assert set(gk.phonemize(text)) <= allowed


def test_chunks_split_long_text() -> None:
    runs = gk.chunks("Hallo Welt. " * 60)
    assert len(runs) > 1
    assert all(len(r) <= gk.MAX_PHON for r in runs)
    assert gk.chunks("") == []


def test_overlong_sentence_splits_at_clause_mark() -> None:
    runs = gk.chunks("Als der Zug endlich ankam, stiegen alle Reisenden hastig ein, " * 12 + "und fuhr los.")
    assert len(runs) > 1
    assert all(len(r) <= gk.MAX_PHON for r in runs)
    assert all(r.endswith(",") for r in runs[:-1])


@pytest.mark.parametrize(
    "word, expected",
    [("nasa", True), ("grosse", True), ("superpapagei", True), ("tv", False), ("isbn", False), ("oecd", False)],
)
def test_pronounceable(word: str, expected: bool) -> None:
    assert gk.pronounceable(word) is expected


@pytest.mark.parametrize(
    "text, normalized",
    [
        # pronounceable, >= 4 letters: read; initialisms and the spell list: spelled
        ("NASA und die ARD", "nasa und die  a er de "),
        ("Der ADAC", "Der  a de a ze "),
        # mostly capitals (a title): short words are read too
        ("Kapitel 3: DER GROSSE TAG", "Kapitel drei: der grosse tag"),
        # lexicon words and the read list are read in any case
        ("Ein UFO", "Ein ufo"),
        # spaced dashes become a pause; brackets are kept for the model
        ("Folge 12 - Das Zoo-Fest (Teil 1)", "Folge zwölf, Das Zoo-Fest (Teil eins)"),
        ("Die drei ??? und die drei !!!", "Die drei Fragezeichen und die drei Ausrufezeichen"),
    ],
)
def test_title_normalization(text: str, normalized: str) -> None:
    assert gk.normalize(text) == normalized


def test_english_title_words() -> None:
    assert gk.phonemize("PAW-Patrol") == "pˈɔː pɛtɾˈoːl"
