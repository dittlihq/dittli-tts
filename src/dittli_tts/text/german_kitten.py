"""Rule-based German G2P for the Kitten TTS 2 Pico German model.

Pico's German voices were trained on espeak-ng output (GPL, not usable
here). This module writes the same phoneme alphabet from our own rules:
vowel length, schwa reduction, stress marks before the stressed vowel,
r-allophones (r / ɾ / ɐ / ɜ), final devoicing, prefix / compound / suffix
splitting, plus a hand-written lexicon of function words and loanwords.

The JS port (packages/tts-de/src/g2p_de.js) mirrors this file; the tables
below are emitted to packages/tts-de/src/g2p_de_rules.json by
scripts/gen_de_rules.py. tests/parity/test_g2p_de_parity.py checks both
sides produce identical output.
"""

from __future__ import annotations

import re

from .german_utils.abbreviations import expand_abbreviations
from .german_utils.number_norm import normalize_numbers
from .initialisms import expand_initialisms

PRIMARY, SECONDARY = "ˈ", "ˌ"
MAX_PHON = 350

# Function words (weak forms) and words the rules get wrong.
LEXICON: dict[str, str] = dict(
    entry.split()
    for entry in """
der dɛɾ|die diː|das das|dem deːm|den deːn|des dɛs
ein In|eine ˌInə|einen ˌInən|einem ˌInəm|einer ˌInɜ|eines ˌInəs
kein kIn|keine kˌInə|keinen kˌInən|keinem kˌInəm|keiner kˌInɜ
mein mIn|meine mˌInə|meinen mˌInən|meinem mˌInəm|meiner mˌInɜ|meines mˌInəs
dein dIn|deine dˌInə|deinen dˌInən|deinem dˌInəm|deiner dˌInɜ
sein zIn|seine zˌInə|seinen zˌInən|seinem zˌInəm|seiner zˌInɜ|seines zˌInəs
ihr iːɾ|ihre ˌiːrə|ihren ˌiːrən|ihrem ˌiːrəm|ihrer ˌiːrɜ
unser ˌʊnzɜ|unsere ˌʊnzrə|unseren ˌʊnzrən|unserem ˌʊnzrəm|unserer ˌʊnzrɜ
euer ˌɔøɜ|eure ˌɔørə|euren ˌɔørən
ich ɪç|du duː|er ɛɾ|sie ziː|es ɛs|wir viːɾ|man man
mich mɪç|dich dɪç|sich zɪç|mir miːɾ|dir diːɾ|ihm iːm|ihn iːn|uns ʊns|euch ɔøç|ihnen ˌiːnən
und ʊnt|oder ˌoːdɜ|aber ˌɑːbɜ|denn dɛn|doch dɔx|als als|wie viː|wenn vˌɛn|dass das|ob ɔp|weil vIl
in ɪn|im ɪm|ins ɪns|an an|am am|ans ans|auf Wf|aus Ws|bei bI|beim bIm|mit mɪt|nach nɑːx|von fɔn|vom fɔm
zu ʦuː|zum ʦʊm|zur ʦuːɾ|für fyːɾ|um ʊm|bis bɪs|durch dʊɐç|gegen ɡˌeːɡən|ohne ˌoːnə|über ˌyːbɜ|unter ˌʊntɜ
vor fˌoːɾ|hinter hˌɪntɜ|neben nˌeːbən|zwischen ʦvˌɪʃən|seit zIt|ab ap|vorbei foːɾbˈI
ist ɪst|bin bɪn|bist bɪst|sind zɪnt|seid zIt|war vɑːɾ|waren vˌɑːrən|wird vɪɾt|werden vˌɛɾdən
wurde vˌʊɐdə|wurden vˌʊɐdən
hat hat|hast hast|habe hɑːbə|haben hˌɑːbən|hatte hˌatə|hatten hˌatən|habt hɑːpt
kann kan|kannst kˌanst|können kˌœnən|soll zˌɔl|sollen zˌɔlən|sollte zˌɔltə|sollten zˌɔltən
muss mʊs|müssen mˌʏsən|will vɪl|wollen vˌɔlən|darf daɾf|mag mɑːk|möchte mˌœçtə
nicht nɪçt|noch nɔx|schon ʃˌoːn|auch Wx|nur nuːɾ|so zoː|sehr zˈeːɾ|ja jˈɑː|nein nˈIn|mal mɑːl
hier hˈiːɾ|da dɑː|dort dˈɔɾt|jetzt jˌɛʦt|dann dan|wo vˌoː|was vas|wer vˈeːɾ|wann van|warum vɑːrˈʊm|wieso viːzˈoː
dieser dˌiːzɜ|diese dˌiːzə|dieses dˌiːzəs|diesen dˌiːzən|diesem dˌiːzəm
etwas ˈɛtvas|viel fˈiːl|viele fˈiːlə|vielen fˈiːlən|alle ˈalə|allen ˈalən|alles ˈaləs
heute hˈɔøtə|gestern ɡˈɛstɜn|morgen mˈɔɾɡən|immer ˈɪmɜ|wieder vˈiːdɜ
einmal ˈInmˌɑːl|zweimal ʦvˈImˌɑːl|manchmal mˈançmˌɑːl|normal nɔɾmˈɑːl
herbst hˈɛɾpst|uhr ˈuːɾ|ruhe rˈuːə|leer lˈeːɾ|flur flˈuːɾ|tür tˈyːɾ|tour tˈuːɾ|kurs kˈuːɾs|kurse kˈuːɾzə
computer kɔmpjˈuːtɜ|handy hˈɛndi|baby bˈeːbi|team tˈiːm|hotel hoːtˈɛl|museum muːzˈeːʊm
theater teːˈɑːtɜ|büro byːrˈoː|sofa zˈoːfɑː|firma fˈɪɾmɑː|gitarre ɡiːtˈarə|krimis kɾˈiːmɪs|krimi kɾˈiːmi
ingenieurin ˌɪnʒeːnjˈøːrɪn|ingenieur ˌɪnʒeːnjˈøːɾ|ferien fˈeːriːən|familie famˈiːliːə|picknick pˈɪknɪk
park pˈaɾk|kaffee kˈafeː|tee tˈeː|kilometer kˌiːloːmˈeːtɜ|minute miːnˈuːtə|minuten miːnˈuːtən
medizin meːdiːʦˈiːn|musik muːzˈiːk|polizei poːliːʦˈI|bibliothek bˌiːbliːoːtˈeːk|interessant ˌɪntərɛsˈant
formular fˌɔɾmuːlˈɑːɾ|ungefähr ˈʊnɡəfˌɛːɾ|vielleicht fiːlˈIçt|endlich ˈɛntlɪç|lebendig leːbˈɛndɪç
jahr jˈɑːɾ|jahre jˈɑːrə|bus bʊs|damit dɑːmˈɪt|kaputt kapˈʊt|berlin bɛɾlˈiːn|konzert kɔnʦˈɛɾt
maschine maʃˈiːnə|maschinen maʃˈiːnən|telefon tˌeːleːfˈoːn|restaurant rɛstoːrˈɑ̃|journalist ʒʊɾnalˈɪst
orchester ɔɾkˈɛstɜ|apotheke ˌapoːtˈeːkə|paket pakˈeːt|termin tɛɾmˈiːn|tennis tˈɛnɪs|idee iːdˈeː|datum dˈɑːtʊm
komma kˈɔmɑː|prozent pɾoːʦˈɛnt|euro ˈɔøroː|dollar dˈɔlaɾ
serie zˈeːriːə|serien zˈeːriːən|benjamin bˈɛnjamiːn|fragezeichen fɾˈɑːɡəʦˌIçən|ausrufezeichen ˈWsruːfəʦˌIçən
paw pˈɔː|patrol pɛtɾˈoːl|show ʃˈoː|story stˈɔri|song sˈɔŋ|party pˈɑːɾti|cool kˈuːl|comic kˈɔmɪk|fan fˈɛn
kids kˈɪts|star stˈɑːɾ|live lˈIf|club klˈap|game ɡˈeːm|games ɡˈeːms|online ˈɔnlIn|download dˈWnloːt
update ˈapdeːt|shop ʃˈɔp|shopping ʃˈɔpɪŋ|special spˈɛʃəl|feature fˈiːʧɜ|happy hˈɛpi|weekend vˈiːkˌɛnt
okay oːkˈeː|sorry zˈɔri|the də|super zˈuːpɜ|uno ˈuːnoː|ufo ˈuːfoː|zoo ʦˈoː|tüv tˈʏf|dax dˈaks
""".replace("\n", "|").split("|")
    if entry.strip()
)

UNSTRESSED_PREFIXES = ("miss", "emp", "ent", "ver", "zer", "be", "ge", "er")
UNSTRESSED_PREFIX_PHONES = {"be": "bə", "ge": "ɡə", "ver": "fɛɾ", "zer": "ʦɛɾ", "er": "ɛɾ", "ent": "ɛnt", "emp": "ɛmp"}
STRESSED_PREFIXES = (
    "zurück",
    "super",
    "vorbei",
    "heraus",
    "herum",
    "hinaus",
    "weiter",
    "zusammen",
    "unter",
    "durch",
    "über",
    "wieder",
    "nach",
    "auf",
    "aus",
    "ein",
    "mit",
    "vor",
    "weg",
    "her",
    "hin",
    "los",
    "fort",
    "ab",
    "an",
    "zu",
    "um",
    "un",
    "ur",
)
# Words that start like a prefix but are not prefixed.
NOT_PREFIXED = (
    r"^(geb(e|en|t|st)?$|geh(e|en|t|st)?$|gelb|geld|gelt|gern|gegen|genau|genug|gestern|geist|gen$|genie|geo"
    r"|gest$|gel$|gene|bei|bett|berg|beer|besen|best(e|er|en|ens|es)?$|beten|betet|bel|berlin|beug"
    r"|mitte|erde|erst|ernst|erbse|ernte|erz$|ente|vers$|verb$|anders|ander|angst|zucker|zuck|unter$)"
)
# Suffixes that carry the main stress (loanword morphology).
STRESSED_SUFFIXES = (
    "ier",
    "ieren",
    "ierst",
    "ierte",
    "ierten",
    "iert",
    "iere",
    "ation",
    "ion",
    "ionen",
    "ionär",
    "tät",
    "itäten",
    "ei",
    "eien",
    "ie",
    "ant",
    "anten",
    "anz",
    "ent",
    "enten",
    "enz",
    "ist",
    "isten",
    "ismus",
    "ur",
    "uren",
    "on",
    "eur",
    "eure",
    "euren",
    "ös",
    "ell",
    "al",
    "ik",
)
# All-caps words: spelled although pronounceable, or read although short.
SPELL_CAPS = ("adac", "aok", "eu", "usa", "uk", "ice", "ok", "suv", "hiv", "ard", "orf")
READ_CAPS = ("pin", "tan", "gau")
# German onset / final consonant clusters, used to tell a pronounceable all-caps
# word (NASA, GROSSE) from an initialism (TV, ARD, ISBN).
ONSETS = (
    "bl",
    "br",
    "chr",
    "dr",
    "fl",
    "fr",
    "gl",
    "gn",
    "gr",
    "kl",
    "kn",
    "kr",
    "pf",
    "pfl",
    "pfr",
    "ph",
    "pl",
    "pr",
    "ps",
    "qu",
    "sch",
    "schl",
    "schm",
    "schn",
    "schr",
    "schw",
    "sk",
    "sl",
    "sm",
    "sn",
    "sp",
    "spr",
    "st",
    "str",
    "sw",
    "th",
    "tr",
    "ts",
    "tw",
    "wr",
    "zw",
)
CODAS = (
    "bt",
    "ch",
    "chs",
    "cht",
    "ck",
    "ds",
    "ff",
    "fs",
    "ft",
    "gt",
    "ks",
    "kt",
    "lb",
    "lch",
    "ld",
    "lf",
    "lg",
    "lk",
    "ll",
    "lm",
    "ln",
    "lp",
    "ls",
    "lt",
    "lz",
    "mb",
    "mm",
    "mp",
    "ms",
    "mt",
    "nch",
    "nd",
    "nf",
    "ng",
    "nk",
    "nn",
    "ns",
    "nt",
    "nz",
    "pf",
    "pp",
    "ps",
    "pt",
    "rb",
    "rch",
    "rd",
    "rf",
    "rg",
    "rk",
    "rl",
    "rm",
    "rn",
    "rp",
    "rr",
    "rs",
    "rsch",
    "rt",
    "rz",
    "sch",
    "sk",
    "sp",
    "ss",
    "st",
    "tt",
    "tz",
    "xt",
)

# Stems whose vowel is long before ch (the default before ch is short).
LONG_CH = ("buch", "büch", "kuch", "such", "sprach", "spräch", "fluch", "tuch", "brach", "hoch", "höch", "rach")
# Closed one-syllable morphs with a short vowel (the default is long).
SHORT_SINGLE = (
    "ab",
    "an",
    "am",
    "un",
    "um",
    "bis",
    "das",
    "es",
    "hat",
    "in",
    "im",
    "mit",
    "ob",
    "was",
    "weg",
    "zum",
    "bus",
    "plus",
    "fit",
    "top",
    "job",
    "chef",
    "hit",
    "pop",
    "rock",
    "bin",
    "man",
)
# Common second parts of compounds: the first part keeps the main stress, the
# second gets a secondary stress and its own onset (Fußball|spiel, Ost|see).
HEADS = sorted(
    set(
        """
spiel spiele spielen spieler spielerin stelle stellen stellung straße straßen bahn bahnen bahnhof hof höfe
haus häuser hauses markt märkte platz plätze zeit zeiten tag tage tagen tags kurs kurse karte karten
arbeit arbeiten ende eltern alter aufgang untergang eingang ausgang gang tour suche buch bücher raum räume
zimmer schrank stadt städte land länder wagen fahrt weg wege mann männer frau frauen kind kinder wasser
berg berge see feld felder garten gärten schule schulen schuh schuhe schmerzen schein tür fenster kuchen brot
wein bier geld preis preise zug züge flug hafen park turm kirche dorf insel wald baum bäume blume blumen
licht uhr woche wochen jahr jahre monat abend morgen nacht nächte fest feier mittel macher meister arzt ärztin
telefon nummer wort wörter satz sprache reise pass marke marken lehrer lehrerin wetter regen schirm kraft
kräfte werk zeug mantel jacke hemd hose kleid tasche tisch stuhl bett küche bad keller dach boden meer strand
fluss brücke maschine plan pläne rennen
""".split()
    ),
    key=lambda h: (-len(h), h),
)
# Derivational suffixes with fixed phonemes; the stem is phonemized on its own.
SUFFIXES = {
    "ung": "ʊŋ",
    "ungen": "ʊŋən",
    "heit": "hIt",
    "heiten": "hItən",
    "keit": "kIt",
    "keiten": "kItən",
    "schaft": "ʃaft",
    "schaften": "ʃaftən",
    "lich": "lɪç",
    "liche": "lɪçə",
    "lichen": "lɪçən",
    "licher": "lɪçɜ",
    "liches": "lɪçəs",
    "lichem": "lɪçəm",
    "sam": "zɑːm",
    "same": "zɑːmə",
    "samen": "zɑːmən",
    "samer": "zɑːmɜ",
    "sames": "zɑːməs",
    "bar": "bɑːɾ",
    "bare": "bɑːrə",
    "baren": "bɑːrən",
    "los": "loːs",
    "lose": "loːzə",
    "losen": "loːzən",
    "in": "ɪn",
    "innen": "ɪnən",
}
SUFFIX_ORDER = sorted(SUFFIXES, key=lambda s: (-len(s), s))
# Number words, split as espeak reads them (zwei tausend vier undzwanzig).
NUMBER_PARTS = {
    "ein": "ˈIn",
    "eins": "ˈIns",
    "zwei": "ʦvˈI",
    "drei": "dɾˈI",
    "vier": "fˈiːɾ",
    "fünf": "fˈʏnf",
    "sechs": "zˈɛks",
    "sieben": "zˈiːbən",
    "acht": "ˈaxt",
    "neun": "nˈɔøn",
    "zehn": "ʦˈeːn",
    "elf": "ˈɛlf",
    "zwölf": "ʦvˈœlf",
    "dreizehn": "dɾˈIʦeːn",
    "vierzehn": "fˈɪɾʦeːn",
    "fünfzehn": "fˈʏnfʦeːn",
    "sechzehn": "zˈɛçʦeːn",
    "siebzehn": "zˈiːpʦeːn",
    "achtzehn": "ˈaxʦeːn",
    "neunzehn": "nˈɔønʦeːn",
    "zwanzig": "ʦvˈanʦɪç",
    "dreißig": "dɾˈIsɪç",
    "vierzig": "fˈɪɾʦɪç",
    "fünfzig": "fˈʏnfʦɪç",
    "sechzig": "zˈɛçʦɪç",
    "siebzig": "zˈiːpʦɪç",
    "achtzig": "ˈaxʦɪç",
    "neunzig": "nˈɔønʦɪç",
    "hundert": "hˈʊndɜt",
    "tausend": "tˈWzənt",
    "und": "ʊnt",
    "million": "mɪljˈoːn",
    "millionen": "mɪljˈoːnən",
}
NUMBER_ORDER = sorted(NUMBER_PARTS, key=lambda s: (-len(s), s))

VOWEL_LETTERS = "aeiouäöüy"
VOWEL_PHONES = "aeiouyøœɑɔəɛɜɪʊʏIW"
CONSONANT_UNITS = ("tsch", "dsch", "sch", "chs", "ch", "ck", "ng", "pf", "ph", "qu", "th", "tz", "dt", "ß")
VOWEL_UNITS = ("aa", "ee", "oo", "ie", "ei", "ai", "ey", "ay", "au", "eu", "äu")
DIPHTHONG = {"ei": "I", "ai": "I", "ey": "I", "ay": "I", "au": "W", "eu": "ɔø", "äu": "ɔø"}
LONG = {"a": "ɑː", "e": "eː", "i": "iː", "o": "oː", "u": "uː", "ä": "ɛː", "ö": "øː", "ü": "yː", "y": "yː"}
SHORT = {"a": "a", "e": "ɛ", "i": "ɪ", "o": "ɔ", "u": "ʊ", "ä": "ɛ", "ö": "œ", "ü": "ʏ", "y": "ʏ"}
DEVOICE = {"b": "p", "d": "t", "ɡ": "k", "v": "f", "z": "s"}
SIMPLE_CONSONANTS = {
    "sch": "ʃ",
    "tsch": "ʧ",
    "dsch": "ʤ",
    "chs": "ks",
    "ck": "k",
    "ng": "ŋ",
    "pf": "pf",
    "ph": "f",
    "qu": "kv",
    "th": "t",
    "tz": "ʦ",
    "z": "ʦ",
    "dt": "t",
    "ß": "s",
    "x": "ks",
    "j": "j",
    "w": "v",
    "g": "ɡ",
}
WEAK_TAIL = r"^e(n|m|l|s|t|nd|nds|ns|lt|ls|ln|st|nt)?$"
DIMINUTIVE = r"^(.*[aeiouäöü][^aeiouäöü]*[tdsgk])(chen|chens)$"
ACCENTS = {
    "à": "a",
    "á": "a",
    "â": "a",
    "ç": "c",
    "è": "e",
    "é": "e",
    "ê": "e",
    "ë": "e",
    "í": "i",
    "î": "i",
    "ï": "i",
    "ñ": "n",
    "ó": "o",
    "ô": "o",
    "ú": "u",
    "û": "u",
}

_NOT_PREFIXED = re.compile(NOT_PREFIXED)
_WEAK_TAIL = re.compile(WEAK_TAIL)
_DIMINUTIVE = re.compile(DIMINUTIVE)
_DOUBLE = re.compile(r"^(bb|dd|ff|gg|kk|ll|mm|nn|pp|rr|ss|tt)")
_NUMBER_WORD = re.compile("^(?:" + "|".join(NUMBER_ORDER) + ")+$")


def _has_vowel(s: str) -> bool:
    return any(c in VOWEL_LETTERS for c in s)


def _is_vowel(u: str) -> bool:
    return u[0] in VOWEL_LETTERS


def _units(morph: str) -> list[str]:
    """Split a morph into grapheme units (sch, ie, a doubled consonant, ...)."""
    out: list[str] = []
    i = 0
    while i < len(morph):
        for u in VOWEL_UNITS + CONSONANT_UNITS:
            if morph.startswith(u, i):
                out.append(u)
                i += len(u)
                break
        else:
            c = morph[i]
            if c not in VOWEL_LETTERS and morph[i + 1 : i + 2] == c:
                out.append(c + c)
                i += 2
            else:
                out.append(c)
                i += 1
    return out


def _plausible_prefix(word: str, p: str) -> bool:
    rest = word[len(p) :]
    if _NOT_PREFIXED.match(word) or not _has_vowel(rest) or len(rest) < 3:
        return False
    if _DOUBLE.match(rest) and not (p == "er" and rest.startswith("rr")):
        return False
    if p in ("be", "ge", "er"):
        return rest[0] != "e"
    if p in ("un", "ur"):
        if rest.startswith(("ent", "er", "ver", "be", "ge", "zer")):
            return True
        return rest[0] not in VOWEL_LETTERS and rest[0] not in "dgs" and not word.startswith("unter")
    if p in ("an", "ab", "zu"):
        return rest[0] not in VOWEL_LETTERS
    return True


def _split_morphs(word: str) -> tuple[list[str], int]:
    """Strip prefixes -> (morphs, index of the stressed morph)."""
    morphs: list[str] = []
    stress = None
    rest = word
    while True:
        p = next((p for p in STRESSED_PREFIXES if rest.startswith(p) and _plausible_prefix(rest, p)), None)
        if p is not None:
            if stress is None:
                stress = len(morphs)
        else:
            p = next((p for p in UNSTRESSED_PREFIXES if rest.startswith(p) and _plausible_prefix(rest, p)), None)
            if p is None:
                break
        morphs.append(p)
        rest = rest[len(p) :]
    morphs.append(rest)
    return morphs, (len(morphs) - 1 if stress is None else stress)


def _cons_after(units: list[str], k: int) -> tuple[list[str], bool]:
    """Consonant units after units[k], and whether a vowel follows them."""
    cons: list[str] = []
    for x in units[k + 1 :]:
        if _is_vowel(x):
            return cons, True
        cons.append(x)
    return cons, False


def _vowel_long(units: list[str], k: int, morph: str, stressed: bool, final_syll: bool, post: bool) -> bool:
    u = units[k]
    if u in ("aa", "ee", "oo", "ie"):
        return True
    cons, then_vowel = _cons_after(units, k)
    if not cons or cons[0] in ("h", "ß"):
        return True
    c0 = cons[0]
    if c0 == "ch":
        return any(morph[j:].startswith(LONG_CH) for j in range(3))
    if c0 in ("ck", "tz", "sch", "ng", "pf", "x", "chs", "dt") or (len(c0) == 2 and c0[0] == c0[1]):
        return False
    if len(cons) >= 2 and cons[0] == cons[1]:
        return False
    if not stressed and u in ("i", "u", "ü") and len(cons) == 1 and then_vowel and post:
        return False
    if not stressed and final_syll:
        return u in ("a", "o") and len(cons) == 1 and morph not in SHORT_SINGLE
    if len(cons) == 1:
        return then_vowel or morph not in SHORT_SINGLE
    # inflected forms of long stems: trägt, hebt, lobst
    tail = "".join(cons)
    return c0 in ("b", "g") and (tail in ("bt", "gt") or (not then_vowel and tail in ("bst", "gst")))


def _stress_position(morph: str, units: list[str], vowel_idx: list[int]) -> int:
    for suf in STRESSED_SUFFIXES:
        if morph.endswith(suf) and _has_vowel(morph[: -len(suf)]) and len(vowel_idx) > 1:
            pos, acc = len(morph) - len(suf), 0
            for i, u in enumerate(units):
                if acc >= pos and _is_vowel(u):
                    return i
                acc += len(u)
            break
    return vowel_idx[0]


def _consonant(u: str, units: list[str], i: int, prev_char: str) -> str:
    prev = units[i - 1] if i else ""
    nxt = units[i + 1] if i + 1 < len(units) else ""
    morph_initial = i == 0
    before_vowel = bool(nxt) and _is_vowel(nxt)
    after_vowel = bool(prev) and (_is_vowel(prev) or (prev == "h" and i >= 2 and _is_vowel(units[i - 2])))
    if len(u) == 2 and u[0] == u[1]:
        if u == "ss":
            return "s"
        u = u[0]
    if u == "chs" and nxt == "t":
        return "çs"
    if u == "t" and nxt == "i" and i + 2 < len(units) and units[i + 2] == "o":
        return "ʦ"
    if u in SIMPLE_CONSONANTS:
        return SIMPLE_CONSONANTS[u]
    if u == "ch":
        if morph_initial and not prev_char:
            return "k"
        return "x" if prev in ("a", "o", "u", "au", "aa", "oo") else "ç"
    if u == "c":
        return "ʦ" if nxt[:1] in ("e", "i", "ä") else "k"
    if u == "v":
        return "v" if before_vowel and (after_vowel or nxt == "ie") else "f"
    if u == "n" and nxt == "k":
        return "ŋ"
    if u == "h":
        return "h" if morph_initial or not after_vowel else ""
    if u == "s":
        if nxt in ("t", "p") and morph_initial:
            return "ʃ"
        if before_vowel and (morph_initial or after_vowel or prev in ("l", "n", "r", "m", "ng")):
            return "z"
        return "s"
    if u == "r":
        if morph_initial or (before_vowel and (after_vowel or prev in ("f", "sch"))):
            return "r"
        if before_vowel:
            return "ɾ"
        return "ɐ" if prev == "u" else "ɾ"
    return u


def _morph_phonemes(morph: str, stressed: bool, prev_char: str) -> str:
    if not stressed and morph in UNSTRESSED_PREFIX_PHONES:
        return UNSTRESSED_PREFIX_PHONES[morph]
    units = _units(morph)
    vowel_idx = [i for i, u in enumerate(units) if _is_vowel(u)]
    stress_at = _stress_position(morph, units, vowel_idx) if stressed and vowel_idx else -1
    first_vowel = vowel_idx[0] if vowel_idx else -1
    out: list[str] = []
    n = len(units)
    i = 0
    while i < n:
        u = units[i]
        if not _is_vowel(u):
            out.append(_consonant(u, units, i, prev_char))
            prev_char = u[-1]
            i += 1
            continue
        mark = PRIMARY if i == stress_at else ""
        final_syll = not any(_is_vowel(x) for x in units[i + 1 :])
        rest = "".join(units[i:])
        cons, then_vowel = _cons_after(units, i)
        post = (stress_at >= 0 and i > stress_at) or (stress_at < 0 and i > 0)
        weak = i not in (stress_at, first_vowel)
        if u == "i" and i + 1 < n and units[i + 1] == "o" and i > 0 and not _is_vowel(units[i - 1]):
            out.append("j")
            if stress_at == i:
                stress_at = i + 1
        elif u == "ie" and i == n - 2 and units[-1] == "n" and i > 0 and not _is_vowel(units[i - 1]) and i != stress_at:
            out.append("ɪən")
            i += 1
        elif u in DIPHTHONG:
            out.append(mark + DIPHTHONG[u])
        elif u in ("aa", "ee", "oo", "ie"):
            out.append(mark + LONG[u[0]])
        elif u == "e" and weak and post and cons[:1] == ["r"] and (len(cons) > 1 or not then_vowel):
            out.append("ɜ")
            prev_char = "r"
            i += 2
            continue
        elif (
            u == "e"
            and weak
            and (
                (final_syll and _WEAK_TAIL.match(rest))
                or (
                    post
                    and (
                        (len(cons) == 1 and cons[0] in ("n", "l", "m") and not then_vowel)
                        or (len(cons) >= 2 and cons[0] in ("n", "l"))
                        or (len(cons) == 1 and cons[0] in ("n", "l", "r", "m") and then_vowel)
                        or (
                            len(cons) == 1
                            and cons[0] != "h"
                            and then_vowel
                            and units[i + 2] == "e"
                            and not any(_is_vowel(x) for x in units[i + 3 :])
                        )
                    )
                )
            )
        ):
            out.append("ə")
        elif u == "i" and final_syll and weak and rest in ("ig", "igs", "igt", "igst"):
            out.append("ɪç" + rest[2:])
            break
        else:
            long_ = _vowel_long(units, i, morph, i == stress_at, final_syll, post)
            out.append(mark + (LONG if long_ else SHORT)[u])
        prev_char = u[-1]
        i += 1
    return "".join(out)


def _devoice(ps: str) -> str:
    ps = re.sub(r"[bdɡvz](?=(s|t|st|ts)?$)", lambda m: DEVOICE[m.group(0)], ps)
    return re.sub(r"[bdɡ](?=[ʦstkfp])", lambda m: DEVOICE[m.group(0)], ps)


def _stem_has_vowel(left: str) -> bool:
    return _has_vowel(_split_morphs(left)[0][-1])


def _split_head(w: str) -> tuple[str, str] | None:
    for h in HEADS:
        if w.endswith(h) and w != h:
            left = w[: -len(h)]
            if h[0] in VOWEL_LETTERS and not left.endswith(("en", "er", "el", "s", "t")):
                continue
            if len(left) >= 3 and _stem_has_vowel(left):
                return left, h
    return None


def _split_suffix(w: str) -> tuple[str, str] | None:
    for suf in SUFFIX_ORDER:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if suf in ("in", "innen") and not stem.endswith("er"):
                continue
            if len(stem) >= 2 and _stem_has_vowel(stem):
                return stem, suf
    return None


def _join(a: str, b: str) -> str:
    """Join two phonemized word parts across a morph boundary."""
    if a.endswith("s") and b[:1] == "z":
        b = "s" + b[1:]
    if b and a[-1:] == b[0] and b[0] not in VOWEL_PHONES:
        b = b[1:]
    first = b.lstrip(PRIMARY + SECONDARY)[:1]
    starts_vowel = first != "" and first in VOWEL_PHONES
    if a.endswith("ɾ") and starts_vowel:
        a = a[:-1] + "r"
    if a.endswith("ɜ") and starts_vowel:
        a = a[:-1] + "ər"
    return a + b


def _number_word(w: str) -> str | None:
    """zweitausendvierundzwanzig -> ʦvˈI tˈWzənt fˈiːɾ ʊntʦvˈanʦɪç"""
    parts: list[str] = []
    i = 0
    while i < len(w):
        p = next((p for p in NUMBER_ORDER if w.startswith(p, i)), None)
        if p is None:
            return None
        parts.append(p)
        i += len(p)
    out: list[str] = []
    for k, p in enumerate(parts):
        ph = NUMBER_PARTS[p]
        if k and parts[k - 1] == "und":
            out[-1] += ph
        else:
            out.append(ph)
    return " ".join(out)


def word_phonemes(word: str) -> str:
    """Phonemes of one lowercase word (letters and hyphens only)."""
    w = word.lower()
    if w in LEXICON:
        return LEXICON[w]
    if "-" in w:
        return " ".join(word_phonemes(p) for p in w.split("-") if p)
    if _NUMBER_WORD.match(w):
        num = _number_word(w)
        if num is not None:
            return num
    head = _split_head(w)
    if head:
        return _join(word_phonemes(head[0]), word_phonemes(head[1]).replace(PRIMARY, SECONDARY))
    suf = _split_suffix(w)
    if suf:
        return _join(word_phonemes(suf[0]), SUFFIXES[suf[1]])
    dim = _DIMINUTIVE.match(w)
    if dim and not dim.group(1).endswith("sc"):
        return _devoice(word_phonemes(dim.group(1))) + "çən" + ("s" if dim.group(2) == "chens" else "")
    morphs, stress_idx = _split_morphs(w)
    parts: list[str] = []
    prev_char = ""
    for k, m in enumerate(morphs):
        p = _morph_phonemes(m, k == stress_idx, prev_char)
        if k < len(morphs) - 1:
            p = re.sub(r"[bdɡ]$", lambda x: DEVOICE[x.group(0)], p)
        parts.append(p)
        prev_char = m[-1]
    ps = _devoice("".join(parts)).replace("uːɐ", "uːɾ")
    if PRIMARY not in ps and SECONDARY not in ps:
        ps = re.sub(f"([{VOWEL_PHONES.replace('ə', '').replace('ɜ', '')}])", PRIMARY + r"\1", ps, count=1)
    return ps


def _digits(m: re.Match) -> str:
    names = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
    return f"{m.group(1)} Komma " + " ".join(names[int(d)] for d in m.group(2))


_CAPS_WORD = re.compile(r"(?<![A-Za-zÄÖÜäöüß])[A-ZÄÖÜ][A-ZÄÖÜß]+(?![A-Za-zÄÖÜäöüß])")
_ANY_WORD = re.compile(r"(?<![A-Za-zÄÖÜäöüß])[A-Za-zÄÖÜäöüß]{2,}(?![A-Za-zÄÖÜäöüß])")
_CLUSTERS = re.compile(r"[aeiouäöüy]+|[^aeiouäöüy]+")


def pronounceable(word: str) -> bool:
    """Whether a lowercase letter string can be read as one German word."""
    runs = _CLUSTERS.findall(word)
    if not any(r[0] in VOWEL_LETTERS for r in runs):
        return False
    if runs[0][0] not in VOWEL_LETTERS and len(runs[0]) > 1 and runs[0] not in ONSETS:
        return False
    if runs[-1][0] not in VOWEL_LETTERS and len(runs[-1]) > 1 and runs[-1] not in CODAS:
        return False
    inner = [r for r in runs[1:-1] if r[0] not in VOWEL_LETTERS]
    return all(len(r) <= 4 for r in inner) and all(len(r) <= 3 for r in runs if r[0] in VOWEL_LETTERS)


def _caps(text: str) -> str:
    """Lowercase all-caps words that should be read as words; the rest stay
    capitalised and are spelled out by expand_initialisms."""
    words = _ANY_WORD.findall(text)
    caps = [w for w in words if w.upper() == w]
    shouting = len(caps) >= 2 and len(caps) * 5 >= len(words) * 3

    def read(m: re.Match) -> str:
        w = m.group(0)
        low = w.lower()
        if low in SPELL_CAPS:
            return w
        if low in LEXICON or low in READ_CAPS:
            return low
        if pronounceable(low) and (len(low) >= 4 or shouting):
            return low
        return w

    return _CAPS_WORD.sub(read, text)


def normalize(text: str) -> str:
    """Shared German normalization plus titles, all-caps words, decimals and unit symbols."""
    text = re.sub(r"\b([Dd])rei \?\?\?", r"\1rei Fragezeichen", text)
    text = re.sub(r"\b([Dd])rei !!!", r"\1rei Ausrufezeichen", text)
    text = re.sub(r"\s+[-–—]+\s+", ", ", text)
    text = _caps(text)
    text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)
    text = re.sub(r"(\d),(\d+)", _digits, text)
    text = re.sub(r"\s*%", " Prozent", text)
    text = re.sub(r"\s*€", " Euro", text)
    text = re.sub(r"\s*\$", " Dollar", text)
    text = text.replace("&", " und ")
    return normalize_numbers(expand_abbreviations(expand_initialisms(text)))


_TOKEN = re.compile(r"[a-zäöüß]+(?:['’-][a-zäöüß]+)*|[.,!?;:…“”\"()]")
_TRAILING = set('.,!?;:…“”")')
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def phonemize(text: str, normalise: bool = True) -> str:
    """German text -> one Pico phoneme string."""
    if normalise:
        text = normalize(text)
    text = "".join(ACCENTS.get(c, c) for c in text.lower())
    out: list[str] = []
    pending = ""
    for tok in _TOKEN.findall(text):
        if len(tok) == 1 and not tok.isalpha():
            if tok in _TRAILING and out and tok != "(":
                out[-1] += tok
            elif tok == "(":
                pending += tok
            continue
        out.append(pending + word_phonemes(tok.replace("'", "").replace("’", "")))
        pending = ""
    return " ".join(out)


def _cut(ps: str) -> int:
    """Where to split an overlong sentence: after the last clause mark that leaves at least a
    third of a run on the left (prosody resets naturally there), else at the last word gap."""
    for i in range(MAX_PHON - 1, MAX_PHON // 3, -1):
        if ps[i] in ",;:" and ps[i + 1] == " ":
            return i + 1
    cut = ps.rfind(" ", 0, MAX_PHON)
    return cut if cut > 0 else MAX_PHON


def _wrap(ps: str) -> list[str]:
    out = []
    while len(ps) > MAX_PHON:
        cut = _cut(ps)
        out.append(ps[:cut])
        ps = ps[cut:].strip()
    if ps:
        out.append(ps)
    return out


def chunks(text: str) -> list[str]:
    """Phoneme runs of at most MAX_PHON symbols, cut at sentence ends."""
    whole = phonemize(text)
    if len(whole) <= MAX_PHON:
        return [whole] if whole else []
    out: list[str] = []
    cur = ""
    for sent in SENTENCE_END.split(normalize(text)):
        if not sent.strip():
            continue
        for ps in _wrap(phonemize(sent, normalise=False)):
            if cur and len(cur) + 1 + len(ps) > MAX_PHON:
                out.append(cur)
                cur = ps
            else:
                cur = f"{cur} {ps}".strip()
    if cur:
        out.append(cur)
    return out
