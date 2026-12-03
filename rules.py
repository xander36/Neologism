"""R — the Rules that define the space of acceptable words (Wiggins, 2006).

A candidate is acceptable only if it is novel (not an existing English word)
and meets the constraints on a free morpheme (Yule, The Study of Language;
Haspelmath, Understanding Morphology):

  1. Indivisibility        no prefix, suffix, compound or blend analysis
  2. Syntactic independence can stand alone as a word; not itself a bound form
  3. Phonotactic well-formedness
                           legal English onsets, nuclei and codas
                           (phonotactics.py), and English-like spelling by the
                           letter-trigram model (pronounceability.py)
  4. Open-class status     assigned a noun / verb / adjective / adverb role
                           (by --pos, or by the LLM judge)
  5. Productivity          its inflected forms for that part of speech are
                           well-formed and do not collide with existing words
"""
import re
from dataclasses import dataclass, field

import pronounceability as P
from phonotactics import syllabify
from wordfreq import top_n_list, zipf_frequency

# Default spelling-likelihood threshold: about the 5th percentile of the
# scores of common English words (length >= 3), so a candidate must be at
# least as English-like as ~95% of real words.
DEFAULT_MIN_PRON = -3.0
PRON_FLOOR, PRON_CEIL = -3.6, -2.0  # range mapped to a 0–1 score

COMMON = {w for w in top_n_list("en", 40000) if w.isalpha() and len(w) >= 3}
VERY_COMMON = {w for w in top_n_list("en", 5000) if w.isalpha() and len(w) >= 3}
EXISTS_ZIPF = 1.0  # wordfreq frequency at which a string counts as an existing word

PREFIXES = ("anti", "inter", "trans", "super", "under", "over", "multi", "semi",
            "micro", "mega", "non", "pre", "dis", "mis", "sub", "un", "re")
SUFFIXES = ("ness", "ment", "tion", "sion", "able", "ible", "less", "ship", "hood",
            "ward", "wise", "like", "some", "ology", "ing", "est", "ful", "ish",
            "ize", "ise", "ism", "ist", "ous", "ity", "ify", "dom", "ly", "ed", "er")
BOUND_FORMS = set(PREFIXES) | set(SUFFIXES) | {"ology", "phobe", "phile", "esque", "ette"}
OPEN_CLASSES = ("noun", "verb", "adjective", "adverb")
VOWEL_RE = re.compile("[aeiouy]")


@dataclass
class RuleResult:
    word: str
    pron_raw: float
    pron: float  # 0–1
    pos: str
    checks: dict = field(default_factory=dict)  # constraint -> passed
    reasons: list = field(default_factory=list)
    forms: dict = field(default_factory=dict)  # inflected forms

    @property
    def valid(self):
        return all(self.checks.values())


def pron_score(word):
    raw = P.likelihood(word)
    return raw, min(1.0, max(0.0, (raw - PRON_FLOOR) / (PRON_CEIL - PRON_FLOOR)))


def is_existing_word(word):
    return word in P.WORDS or word in COMMON or zipf_frequency(word, "en") >= EXISTS_ZIPF


# ---- 1. Indivisibility -------------------------------------------------------

def divisibility(word):
    reasons = []
    n = len(word)
    for p in PREFIXES:
        if word.startswith(p) and n - len(p) >= 3:
            reasons.append(f"prefix {p}- + stem")
            break
    for s in SUFFIXES:
        if word.endswith(s) and n - len(s) >= 3:
            reasons.append(f"stem + suffix -{s}")
            break
    if n >= 4 and word.endswith("s") and (word[-2] not in "aeiousy" or word.endswith("es")):
        reasons.append("reads as plural -s/-es")
    if word.endswith("y") and word[:-1] in COMMON:
        reasons.append(f"{word[:-1]} + -y")
    for i in range(3, n - 2):
        if word[:i] in COMMON and word[i:] in COMMON:
            reasons.append(f"compound {word[:i]}+{word[i:]}")
            break
    for k in range(n - 1, 3, -1):  # embedded common word of 4+ letters -> blend
        hit = next((word[i:i + k] for i in range(n - k + 1) if word[i:i + k] in VERY_COMMON), None)
        if hit:
            reasons.append(f"blend: contains the word '{hit}'")
            break
    return reasons


# ---- 2. Syntactic independence ----------------------------------------------

def independence(word):
    reasons = []
    if not 3 <= len(word) <= 10:
        reasons.append(f"length {len(word)} outside 3–10")
    if word in BOUND_FORMS:
        reasons.append("is itself a bound affix")
    return reasons


# ---- 3. Phonotactic well-formedness -----------------------------------------

def phonotactics(word, min_pron):
    reasons = []
    if not VOWEL_RE.search(word):
        reasons.append("no vowel letter")
    _, problems = syllabify(word)
    reasons += problems
    raw = P.likelihood(word)
    if raw < min_pron:
        reasons.append(f"spelling likelihood {raw:.2f} < {min_pron}")
    return reasons


# ---- 5. Productivity -----------------------------------------------------------

def _cvc_double(word):
    """Double the final consonant before a vowel suffix (glop -> glopping)?"""
    return (len(word) >= 3 and word[-1] not in "aeiouwxy" and word[-2] in "aeiou"
            and word[-3] not in "aeiou" and len(VOWEL_RE.findall(word)) == 1)


def add_suffix(word, suf):
    if suf == "s":
        if word.endswith(("s", "x", "z", "ch", "sh")):
            return word + "es"
        if word.endswith("y") and word[-2] not in "aeiou":
            return word[:-1] + "ies"
        return word + "s"
    if suf == "ly":
        if word.endswith("y") and word[-2] not in "aeiou":
            return word[:-1] + "ily"
        if word.endswith("le") and word[-3] not in "aeiou":
            return word[:-1] + "y"
        return word + "ly"
    # Vowel-initial suffixes: -ed, -ing, -er, -est
    if word.endswith("e") and not word.endswith("ee"):
        return word[:-1] + suf if suf == "ing" else word + suf[1:]
    if word.endswith("y") and word[-2] not in "aeiou" and suf != "ing":
        return word[:-1] + "i" + suf
    if _cvc_double(word):
        return word + word[-1] + suf
    return word + suf


PARADIGMS = {
    "noun": {"plural": "s"},
    "verb": {"3sg": "s", "past": "ed", "progressive": "ing"},
    "adjective": {"comparative": "er", "superlative": "est", "adverb": "ly"},
    "adverb": {},  # English adverbs barely inflect; nothing to test
    "any": {"-s": "s", "-ed": "ed", "-ing": "ing"},
}


def productivity(word, pos, min_pron):
    reasons, forms = [], {}
    for label, suf in PARADIGMS[pos].items():
        form = add_suffix(word, suf)
        forms[label] = form
        if is_existing_word(form):
            reasons.append(f"{label} '{form}' is an existing word")
        elif P.likelihood(form) < min_pron - 0.2:
            reasons.append(f"{label} '{form}' is not English-like")
        elif syllabify(form)[1]:
            reasons.append(f"{label} '{form}' breaks phonotactics")
    return reasons, forms


# ---- All rules ---------------------------------------------------------------

def check(word, pos="any", min_pron=DEFAULT_MIN_PRON):
    word = word.lower()
    raw, norm = pron_score(word)
    novelty = [] if (P.eligible(word) and not is_existing_word(word)) else ["existing English word"]
    div = divisibility(word)
    ind = independence(word)
    pho = phonotactics(word, min_pron)
    prod, forms = productivity(word, pos, min_pron)
    checks = {
        "novel": not novelty,
        "indivisible": not div,
        "independent": not ind,
        "phonotactic": not pho,
        "open_class": pos in OPEN_CLASSES + ("any",),  # "any": the LLM judge assigns one
        "productive": not prod,
    }
    return RuleResult(word, raw, norm, pos, checks, novelty + div + ind + pho + prod, forms)


if __name__ == "__main__":
    import sys
    for w in sys.argv[1:] or ["glorp", "blick", "unglorp", "glorping", "doghouse", "xqzt",
                              "flimbo", "glorps", "tlick", "flimble", "ness"]:
        r = check(w)
        print(f"{w:10s} valid={r.valid!s:5s} pron={r.pron_raw:.2f} forms={list(r.forms.values())} "
              f"{'; '.join(r.reasons)}")
