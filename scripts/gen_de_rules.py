"""Emit packages/tts-de/src/g2p_de_rules.json from the Python German G2P.

The JS port (packages/tts-de/src/g2p_de.js) reads its word tables from this
JSON so they cannot drift from the Python source of truth
(src/dittli_tts/text/german_kitten.py, plus the shared abbreviation table).
Re-run after every edit to those files.

The package shim keeps torch out of this build step.
"""

from __future__ import annotations

import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def _install_pkg_shim(name: str, dir_path: str) -> None:
    """Register `name` as a package whose __init__ body is a no-op."""
    if name in sys.modules:
        return
    pkg = types.ModuleType(name)
    pkg.__path__ = [dir_path]
    sys.modules[name] = pkg


_install_pkg_shim("dittli_tts", os.path.join(ROOT, "src", "dittli_tts"))

from dittli_tts.text import german_kitten as g  # noqa: E402
from dittli_tts.text.german_utils.abbreviations import _ABBREVIATIONS  # noqa: E402


def main(out_path: str) -> None:
    payload = {
        "lexicon": g.LEXICON,
        "unstressed_prefixes": list(g.UNSTRESSED_PREFIXES),
        "unstressed_prefix_phones": g.UNSTRESSED_PREFIX_PHONES,
        "stressed_prefixes": list(g.STRESSED_PREFIXES),
        "not_prefixed": g.NOT_PREFIXED,
        "stressed_suffixes": list(g.STRESSED_SUFFIXES),
        "long_ch": list(g.LONG_CH),
        "short_single": list(g.SHORT_SINGLE),
        "heads": list(g.HEADS),
        "suffixes": g.SUFFIXES,
        "suffix_order": list(g.SUFFIX_ORDER),
        "number_parts": g.NUMBER_PARTS,
        "number_order": list(g.NUMBER_ORDER),
        "weak_tail": g.WEAK_TAIL,
        "diminutive": g.DIMINUTIVE,
        "accents": g.ACCENTS,
        "spell_caps": list(g.SPELL_CAPS),
        "read_caps": list(g.READ_CAPS),
        "onsets": list(g.ONSETS),
        "codas": list(g.CODAS),
        "abbreviations": [[p, e] for p, e in _ABBREVIATIONS],
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"Wrote {out_path}: {len(payload['lexicon'])} lexicon entries, {len(payload['heads'])} compound heads.")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "packages", "tts-de", "src", "g2p_de_rules.json")
    main(out)
