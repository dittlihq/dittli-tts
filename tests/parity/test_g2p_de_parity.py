"""Cross-check Python and JS German G2P (Kitten phoneme set).

Drift between src/dittli_tts/text/german_kitten.py and
packages/tts-de/src/g2p_de.js is the most common silent inference bug in
this repo, so this runs on every `pytest` invocation (no opt-in marker).
Words cover the rules; sentences also cover normalization and punctuation.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dittli_tts.text import german_kitten as gk

REPO_ROOT = Path(__file__).resolve().parents[2]
WORDLIST = REPO_ROOT / "scripts" / "de_test_words.txt"
SENTENCES = REPO_ROOT / "scripts" / "de_test_sentences.txt"
JS_RUNNER = REPO_ROOT / "scripts" / "_run_js_g2p.mjs"


@pytest.fixture(scope="module")
def inputs() -> list[str]:
    for f in (WORDLIST, SENTENCES):
        if not f.exists():
            pytest.skip(f"missing {f}")
    lines = WORDLIST.read_text(encoding="utf-8").splitlines() + SENTENCES.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


@pytest.fixture(scope="module")
def js_results(node_bin: str, inputs: list[str]) -> dict[str, str]:
    if not JS_RUNNER.exists():
        pytest.skip(f"missing {JS_RUNNER}")
    proc = subprocess.run(
        [node_bin, str(JS_RUNNER)],
        input=json.dumps(inputs),
        text=True,
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    return json.loads(proc.stdout)


@pytest.mark.node
def test_de_g2p_python_matches_js(inputs: list[str], js_results: dict[str, str]):
    """Every input's Python and JS phoneme strings must match exactly."""
    mismatches = [(s, gk.phonemize(s), js_results.get(s)) for s in inputs if gk.phonemize(s) != js_results.get(s)]
    if mismatches:
        msg_lines = [f"{len(mismatches)}/{len(inputs)} inputs mismatch:"]
        for s, py, js in mismatches[:10]:
            msg_lines.append(f"  {s!r}\n    py: {py}\n    js: {js}")
        pytest.fail("\n".join(msg_lines))


def _long_texts() -> list[str]:
    sents = SENTENCES.read_text(encoding="utf-8").splitlines() if SENTENCES.exists() else []
    clause = "Als der Zug endlich ankam, stiegen alle Reisenden hastig ein, "
    return [
        " ".join(s.strip() for s in sents if s.strip()),
        clause * 12 + "und dann fuhr er los.",
        "ein Wort " * 120,
    ]


@pytest.mark.node
def test_de_chunks_python_matches_js(node_bin: str):
    """Run boundaries decide where playback can resume; both sides must cut alike."""
    texts = _long_texts()
    proc = subprocess.run(
        [node_bin, str(JS_RUNNER), "chunks"],
        input=json.dumps(texts),
        text=True,
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    js = json.loads(proc.stdout)
    for t in texts:
        assert gk.chunks(t) == js[t], t[:60]
